# Reducing trajectory jitter in RL-trained arm policies

The trajectory-tracking policy currently exhibits visible jitter at play
time. This is a well-known failure mode of RL-trained continuous controllers
— policies learn to exploit high-frequency components of the control signal
to bump the task reward, which manifests as oscillation, chattering, motor
heating, and (most painfully) sim-to-real degradation. This doc surveys
what other groups do about it, then maps each technique back to where it
would slot into our cfg (`ee_pose_tracking_env_cfg.py`).

## Why RL policies jitter

Two compounding causes appear consistently in the literature:

1. **Reward exploitation of high-frequency control.** Stochastic gradient
   methods latch onto any control authority that nudges return upward,
   including aggressive joint commands that average out at the task level
   but destroy hardware (Mysore et al., 2020).
2. **Unbounded policy Lipschitz constant.** A neural-net policy is free to
   change its output arbitrarily fast w.r.t. its input — small observation
   noise then drives large action changes, producing visible chatter
   (Chen et al., 2024; the spectral-normalisation follow-up, 2025).

Most fixes fall into one of three buckets: **reward shaping**,
**policy-level regularisation**, and **action-space post-processing**.

---

## What's already in our cfg

For reference, `RewardsCfg` (`ee_pose_tracking_env_cfg.py:157-202`) already
includes the two most common reward-shaping terms:

| Term         | Func              | Initial weight | Curriculum target |
| ------------ | ----------------- | -------------- | ----------------- |
| `action_rate`| `action_rate_l2`  | `-1e-4`        | `-5e-3` by step 4500 |
| `joint_vel`  | `joint_vel_l2`    | `-1e-4`        | `-1e-3` by step 4500 |

These are the standard Isaac Lab reach defaults. The literature suggests
several stronger options on top of these.

---

## Techniques surveyed

### 1. CAPS — Conditioning for Action Policy Smoothness

Adds **two** auxiliary losses to the policy objective (Mysore et al., 2020):

```
J_π^CAPS = J_π  −  λ_T · L_T  −  λ_S · L_S
L_T = ‖π(s_t) − π(s_{t+1})‖₂          # temporal smoothness
L_S = ‖π(s)   − π(s̄)‖₂,  s̄ ∼ N(s, σ) # spatial smoothness
```

`L_T` discourages successive actions from differing — similar in spirit to
our existing `action_rate_l2` reward, but as an explicit policy-side loss
rather than an environment reward, so the gradient is computed on the
*current* policy output rather than carried through the value function.
`L_S` is the Lipschitz piece: nearby observations should yield nearby
actions, which prevents observation noise from exploding into action
chatter. `σ` is "expected measurement noise / tolerance"; the original
paper applied it on a quadrotor for an ~80 % reduction in motor power
draw and dramatic reduction in audible chattering. The paper itself does
not publish a canonical (`λ_T`, `λ_S`); the reference implementation at
http://ai.bu.edu/caps uses both losses with equal weight at order
`1e-2`–`1e-1`.

**Caveat:** CAPS can over-smooth — a policy that minimises action
*differences* can lose the ability to make sharp commanded changes
(Lin et al., 2024).

### 2. Grad-CAPS — temporal smoothness on action *acceleration*

Fixes the over-smoothing failure of CAPS by penalising the second
derivative of the action trace instead of the first (Lin et al., 2024):

```
L_temp = ‖Δa_t − Δa_{t+1}‖₂ · tanh(1 / (‖δ_t‖₂ + ε))
       where Δa_t = a_t − a_{t−1},  δ_t = a_{t+1} − a_{t−1}
```

The `tanh(1/‖δ‖)` factor is a displacement normaliser that lets the policy
make large *coherent* moves cheap while penalising zigzag patterns. On
DeepMind Control Suite (SAC), Grad-CAPS matches or beats CAPS on reward
while cutting action fluctuation (e.g. CarRacing: 0.08 vs CAPS 0.15).

### 3. Lipschitz-Constrained Policies (LCP)

Replaces the auxiliary losses with a **gradient penalty** that bounds
‖∂π/∂s‖ — i.e. enforces the Lipschitz property directly (Chen et al., 2024):

```
J = J(π) − λ_gp · E[ ‖∇_s log π(a|s)‖² ]
```

Authors report `λ_gp = 0.002` as the sweet spot for humanoid locomotion;
`0.001` still chatters and `0.01` makes the policy "sluggish" (the
task-completion / smoothness tradeoff curve is narrow). Implementation is
"a few lines of code" because the gradient is already differentiable. They
also report that applying the penalty to the **full observation history**
(not just the current frame) outperforms the per-frame variant.

### 4. Spectral Normalization (SN)

Same Lipschitz goal as LCP, but enforced **architecturally** by rescaling
each linear-layer weight matrix by its largest singular value at every
forward pass (the SN-policy paper, 2025). This bounds the per-layer
Lipschitz constant without ever computing `∇_s` at training time, so the
GPU-memory cost is much lower than LCP. Reported to match LCP on
walking-policy smoothness while using less memory.

Practical hook: in PyTorch this is just
`torch.nn.utils.parametrizations.spectral_norm(...)` applied to each
`nn.Linear` in the policy MLP — no loss changes, no hyperparameters
beyond the choice of layers to wrap.

### 5. Reward shaping at the joint level

The Isaac Lab reach baseline (and our own cfg) penalises `action_rate_l2`
and `joint_vel_l2`. Two common additions:

- **Joint acceleration penalty** (`joint_acc_l2`): targets jerk explicitly.
  Many sim2real legged-robot papers stack `action_rate + joint_vel +
  joint_acc` rather than picking one.
- **Action *second*-difference penalty**: `‖a_t − 2·a_{t−1} + a_{t−2}‖²`.
  Same idea as Grad-CAPS but as an env reward; cheaper to wire than CAPS
  because no extra policy-side forward pass.

These are non-differentiable from the policy's perspective (they enter
through the value function), so they typically need to be **larger** in
magnitude than CAPS-style auxiliary losses to have the same effect, and
require manual tuning to balance against task return (acknowledged
weakness in the sim2real RL literature).

### 6. Actuator tuning — physics, not RL

A recurring root cause on the Isaac Lab side (per the maintainer-thread
discussion on Isaac-Reach-UR10-v0): **underdamped joint drives**. The
recommended tuning recipe is:

1. Set joint damping to zero.
2. Increase stiffness incrementally until the joint converges to its
   commanded position without overshoot.
3. Reduce that stiffness by ~10×.
4. Add damping at ~10× lower than the new stiffness.
5. Fine-tune to balance response speed against stability.

Also flagged in the same thread: prefer **implicit actuators** (which
solve compliance inside the physics solver) over direct effort commands;
make sure joint friction isn't accidentally non-zero; disable observation
noise at eval time. None of these are RL changes — they are about
ensuring the simulator itself isn't generating ringing modes that the
policy then has to fight.

### 7. Action-space post-processing

Three forms, in order of typical impact:

- **EMA / first-order low-pass on the action**: `a_t ← α · a_t + (1−α) · a_{t−1}`,
  applied **between policy and actuator**. Trivial to add, but α has to
  be tuned: the legged-robot sim2real literature notes that filters
  applied *only at deploy time* dampen exploration when used at train
  time, so the train-time policy should already see them in the loop.
- **Jerk-bounded post-optimisation on chunks**: LiPo (Lin et al., 2025)
  wraps a learned chunked policy with a jerk-minimising QP inside a
  bounded perturbation region. Heavyweight; mostly relevant for chunked
  VLA-style policies, not single-step PPO.
- **Replacing joint-position actions with joint-velocity or torque
  actions**: each step is a *delta* relative to the previous joint state,
  so the policy's natural failure mode flips from "commanded position
  oscillates" to "commanded delta is small" — often results in visibly
  smoother trajectories at the cost of a harder learning problem.

### 8. Exploration-side knobs

PPO's Gaussian action noise (`init_noise_std`) and entropy coefficient
keep producing high-frequency actions long after the mean policy has
converged. Two commonly tried tweaks:

- **Anneal `init_noise_std`** over training (or decay `entropy_coef` to
  near zero in the final third).
- **Decay the PPO clip range** as training progresses (Farsang et al.,
  2021) — gives stronger restrictions on policy updates late in training,
  which empirically correlates with smoother final policies.

These don't reduce jitter on their own (the *mean* policy can still
jitter), but they remove the lower bound that exploration noise puts on
how smooth the deployed trajectory can be.

---

## What I'd try first on this repo

In rough order of effort-vs-payoff:

1. **Bump the existing reward weights.** `action_rate` and `joint_vel`
   already exist in `RewardsCfg`; the curriculum currently ramps them to
   `-5e-3` and `-1e-3` by step 4500. Try increasing those terminal weights
   2–5× and watch the play env. This is one number change and reuses
   wiring that's already there.

2. **Add a `joint_acc_l2` reward term** (Isaac Lab has it built in via
   `isaaclab.envs.mdp.joint_acc_l2`). Weight around `-1e-7`–`-1e-6` —
   joint acceleration values dominate joint velocity values, so the
   weight scales accordingly.

3. **Anneal `init_noise_std`** on the PPO runner. The Franka cfg ships
   with `init_noise_std=1.0` (`rsl_rl_ppo_cfg.py:21`); decay it to ~0.3
   late in training by adding the schedule in the algorithm cfg.

4. **Confirm the Franka actuator gains are not underdamped** (eval at
   stage 5 with zero policy output to see whether the arm sits still).
   If it rings, retune stiffness/damping per §6 *before* doing anything
   on the RL side — RL can't fix a wobbly actuator.

5. **Only if the above isn't enough**, add a CAPS or LCP auxiliary loss
   on the PPO actor. This is the heaviest lift in this list because it
   requires patching the rsl_rl PPO update step (which is upstream code),
   so save it for after the cheaper knobs are exhausted.

---

## Sources

- [CAPS: Regularizing Action Policies for Smooth Control with Reinforcement Learning (Mysore et al., 2020)](https://arxiv.org/abs/2012.06644) — original temporal/spatial smoothness losses; ~80 % motor-power reduction on quadrotor.
- [CAPS project page](http://ai.bu.edu/caps/) — implementation details + extracted loss formulas.
- [Grad-CAPS: Gradient-based Regularization for Action Smoothness (Lin et al., 2024)](https://arxiv.org/abs/2407.04315) — addresses CAPS over-smoothing by penalising second-derivative differences.
- [Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies (Chen et al., 2024)](https://arxiv.org/html/2410.11825v1) — `λ_gp = 0.002` gradient-penalty recipe; full-history observation outperforms per-frame.
- [Spectral Normalization for Lipschitz-Constrained Policies on Learning Humanoid Locomotion (2025)](https://arxiv.org/abs/2504.08246) — architectural Lipschitz constraint, comparable smoothness to LCP at lower GPU cost.
- [Isaac-Reach-UR10-v0 shaking discussion (Isaac Lab GitHub)](https://github.com/isaac-sim/IsaacLab/discussions/2832) — actuator-gain tuning recipe and Isaac-Lab–specific levers.
- [LiPo: Lightweight Post-optimisation for Smoothing Action Chunks (2025)](https://arxiv.org/abs/2506.05165) — jerk-bounded QP post-processing on policy outputs.
- [Decaying Clipping Range in PPO (Farsang et al., 2021)](https://arxiv.org/pdf/2102.10456) — clip-range schedule for smoother late-stage policies.
