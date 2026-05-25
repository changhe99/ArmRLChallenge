# Improving End-Effector Pose Tracking with RL

A literature survey of how others approach end-effector (EE) pose tracking with
RL, and concrete proposals — tied to the files in this repo — to improve
**correctness** (final tracking accuracy) and **smoothness** (low jerk, low
high-frequency content in actions).

The baseline this doc improves on is:

- `src/arm_rl/tasks/ee_pose_tracking_env_cfg.py` — manager-based env with a
  moving pose command and a 4-stage curriculum.
- `src/arm_rl/tasks/mdp/rewards.py` — position L2, position tanh, orientation
  quat-error, and "settling" variants (final-2 s gating).
- `src/arm_rl/tasks/mdp/commands.py` — `UniformPoseWithVelocityCommand`.
- `src/arm_rl/tasks/mdp/curriculums.py` — `pose_tracking_stage`.
- `src/arm_rl/tasks/config/franka/joint_pos_env_cfg.py` — Franka + joint-PD.

---

## 1. What others do

### 1.1 Reward design

| Pattern | Where seen | Notes |
|---|---|---|
| Negative L2 distance | Isaac Lab `reach` task; nearly every paper | Always-on; cheap; can encourage "rush to target then jitter" |
| Tanh / exponential shaping `1 - tanh(d/σ)` or `exp(-d²/σ²)` | Isaac Lab `reach`, Portela et al. 2024 | Bounded, monotone, smooth gradients near target |
| Quaternion geodesic error `2·acos(\|q_rel.w\|)` | Most manipulation papers | Pair with `make_quat_unique=True` to kill the double cover |
| **Keypoint position error** | Portela et al. 2024 (whole-body EE tracking) | Uses N corner points of a cube on the EE; penalizes both pose components simultaneously |
| **Delayed / settling reward** | Portela et al. 2024 explicitly: "delayed reward focusing on the final 2 seconds of each 4-second command cycle" | Grades end state, not transient — already implemented in this repo |
| Progress reward (Δ best distance) | Portela et al. 2024, Reward Training Wheels (2025) | Early-training signal; decays as the policy approaches the goal |
| Action rate / acceleration / torque penalties | Isaac Lab locomotion templates, most sim-to-real work | Always present; weights ramped via curriculum |
| Joint-limit L1 penalty | Whole-body EE tracking | Keeps trajectories in safe joint space |

### 1.2 Smoothness regularization

The "jerky DRL controller" problem is well-studied — see CAPS
([Mysore et al. 2021](https://sidmysore.github.io/publication/2020-12-11-CAPS-1))
and its successor Grad-CAPS
([Chiu et al. 2024](https://arxiv.org/abs/2407.04315)). The recurring tools:

- **Temporal smoothness**: `L_temp = ‖aₜ − aₜ₋₁‖²` (CAPS). This is exactly
  Isaac Lab's `action_rate_l2`, which we already use.
- **Spatial smoothness**: `L_spat = ‖π(sₜ) − π(s′ₜ)‖²` for a state `s′ₜ`
  sampled near `sₜ` (CAPS). Discourages high-curvature policies.
- **Gradient-of-action smoothness**: `L_temp = ‖Δaₜ − Δaₜ₊₁‖²` (Grad-CAPS).
  Penalizes zig-zag while still allowing large monotone motions. CAPS over-
  smooths on high-DoF tasks (HalfCheetah, Humanoid); Grad-CAPS recovers
  performance while keeping action variance low.
- **Action filtering**: low-pass / EMA filter applied to policy output before
  it reaches the controller (commonly α ≈ 0.2–0.5). Strong sim-to-real signal
  in flight-control work; on hardware, CAPS gave Mysore et al. ~80% lower
  power draw on a real quadrotor.
- **Action history in the observation**: feed last K actions into the policy;
  the policy can then learn to anticipate its own filter and avoid fighting
  it. Common in IsaacLab locomotion configs; we currently feed only `last_action`.

### 1.3 Architecture and training

- **Asymmetric actor-critic** ([Pinto et al. 2017](https://arxiv.org/abs/1710.06542),
  recent [Informed AAC, 2025](https://arxiv.org/abs/2509.26000)): the critic
  sees a richer observation than the actor (e.g. target velocity vector,
  joint torques, EE Jacobian, full robot state). Unbiased and consistently
  faster to converge in partially-observed settings.
- **Domain randomization**: mass, friction, link inertia, PD gains, control
  delay, action noise, observation noise. Standard sim-to-real recipe; Isaac
  Lab supports it natively via event terms.
- **Curriculum on task difficulty**: terrain levels (locomotion), workspace
  radius (manipulation), target velocity (this repo). Portela et al.
  promote/demote level when error crosses 20 cm / 80 cm thresholds — a more
  responsive scheme than fixed step boundaries.
- **Lie-group action heads** for orientation ([2409.11935](https://arxiv.org/pdf/2409.11935),
  [2510.11103](https://arxiv.org/pdf/2510.11103)): avoid double-cover and
  singularities. Mostly relevant if you predict orientation directly.

---

## 2. Proposals for **correctness** (tracking accuracy)

Ordered by expected leverage on this codebase. Each item names the file(s) to
touch.

### C1. Switch to an exponential shaping reward (and keep settling)

`mdp/rewards.py`. The current `position_command_error_tanh` saturates fast
(at d≈3σ ≈ 0.3 m the reward is already ≈1.0 and contributes no gradient).
Replace or add `position_command_error_exp`:

```python
def position_command_error_exp(env, std, command_name, asset_cfg):
    d = _position_error_world(env, command_name, asset_cfg)   # existing helper
    return torch.exp(-(d ** 2) / (std ** 2))
```

Pair with a *small* σ (e.g. 0.02 m) for a fine-grained gradient right next to
the target — this is what gives sub-cm tracking accuracy in practice. Keep
the wider tanh term too; the two act on different distance regimes.

### C2. Keypoint position error

`mdp/rewards.py`, `ee_pose_tracking_env_cfg.py`. Following
[Portela et al. 2024](https://arxiv.org/html/2409.16048v2): attach 3–8 virtual
keypoints to the EE (cube corners centered at `panda_hand`), and penalize the
sum/mean of per-keypoint L2 errors. The trick is that a pure rotation error at
the EE produces *position* error at the keypoints — so position-only shaping
already pulls orientation into alignment, and gradients are well-behaved even
when the orientation reward is curriculum-disabled (stage 1, stage 3).

```python
def keypoint_position_error_exp(env, command_name, asset_cfg, std, keypoints_b):
    # keypoints_b: (K, 3) offsets in the EE body frame
    # rotate by current ee quat and target ee quat to get world keypoints,
    # then sum exp(-‖diff‖²/σ²) over the K points
    ...
```

This is the single biggest change I would make for accuracy.

### C3. Make the quaternion command unique

`ee_pose_tracking_env_cfg.py`. `UniformPoseCommandCfg.make_quat_unique`
defaults to `False`, so the command quaternion's sign is random. This
silently halves the orientation reward's effective gradient near the
identity. Set `make_quat_unique=True` on `ee_pose`.

### C4. Progress reward for early training

`mdp/rewards.py`. Maintains a per-env "best distance so far in the current
command interval" and rewards new minima:

```python
class ProgressReward(ManagerTermBase):
    # init: per-env best-distance buffer = +inf
    # on resample (hook on command counter change): reset best
    # __call__: r = max(0, best - d_curr); best = min(best, d_curr)
```

Pair with a positive weight only in stages 1 and 3 (curriculum can decay it to
zero in stage 4). Avoids the "rush in then jitter" failure mode that pure
distance rewards encourage.

### C5. Asymmetric actor-critic — privileged critic obs

`ee_pose_tracking_env_cfg.py`, `ObservationsCfg`. Add a `critic` ObsGroup that
includes information the actor cannot see at deploy time:

- target linear velocity (we sample it — expose it),
- EE world pose (currently the actor only sees the *base-frame* command),
- joint torques (from articulation),
- EE Jacobian condition number (low-cost proxy for near-singularity).

RSL-RL's runner supports `critic` obs groups out of the box. Asymmetric
critics typically cut training time 1.5–3× and stabilize the late-training
phase where the actor is fine-tuning at the final centimeter.

### C6. Observation: add the command's velocity

`ObservationsCfg.policy`. The policy currently sees the 7-D pose command but
not its 3-D velocity. With a moving target, "infer velocity from finite
differences of the last 2 pose observations" is solvable but wasteful — just
provide it:

```python
target_vel = ObsTerm(func=mdp.command_velocity, params={"command_name": "ee_pose"})
```

Implementation reads `env.command_manager.get_term("ee_pose").vel_command_b`.

### C7. Domain randomization at reset

`EventCfg`. Today only joint positions are randomized at reset. Add:

- link mass scale `(0.8, 1.2)`,
- friction `(0.7, 1.3)` on contact pairs (less relevant for Franka but
  useful as you scale to other arms),
- PD gain scale `(0.9, 1.1)` on `JointPositionActionCfg`.

Use Isaac Lab's existing event terms (`randomize_rigid_body_mass`,
`randomize_actuator_gains`). The Isaac Lab docs explicitly recommend
ramping randomization in *after* the policy learns the nominal task — add
it as a curriculum gated on stage ≥ 2.

### C8. Tighter terminations on the final segment

`TerminationsCfg`. Today the only termination is `time_out`. Optionally add a
"success" termination: if the position+orientation error is below a tight
threshold for ≥ N steps within the settling window, mark the episode
successful and reset early. This is a cheap throughput multiplier and gives
RSL-RL a cleaner episode-return signal.

---

## 3. Proposals for **smoothness** (motion quality)

The current setup already includes one CAPS-equivalent (`action_rate_l2`)
and a `joint_vel_l2` penalty. Extensions, in increasing order of complexity:

### S1. Add joint acceleration and joint torque penalties

`RewardsCfg`. Isaac Lab provides `joint_acc_l2` and `joint_torques_l2` out of
the box. From Portela et al.: `ω_τ = −3e⁻⁵`, `ω_q̈ = −3e⁻⁶`. These hit the
*physical* sources of jerk, not just the *action* timeline, and they're cheap
to add.

### S2. Action history in the observation

`ObservationsCfg.policy`. Replace the single `last_action` term with a
length-K history (K=4–8). The policy gains an explicit view of its own
short-term trajectory; combined with an EMA filter (S3) it lets the policy
learn to *cancel* the filter rather than fight it.

### S3. Action low-pass filter (EMA) wrapper

`mdp/actions.py` (new). Wrap `JointPositionActionCfg` with an EMA filter
applied to the policy's output before it's passed to the underlying action
term:

```python
@configclass
class FilteredJointPositionActionCfg(JointPositionActionCfg):
    alpha: float = 0.3   # 0 = no smoothing, 1 = constant
```

Strong, well-attested sim-to-real win — and at α≈0.3 it is essentially free
to compute. On a real quadrotor, CAPS + filtering cut power consumption by
~80%; on a manipulator the analogue is reduced torque ripple and bearing
wear. Add the filter time-constant to randomization (`alpha ~ U(0.2, 0.5)`)
so the policy doesn't overfit.

### S4. Grad-CAPS second-order action penalty

`mdp/rewards.py`. Add `action_rate2_l2` — `‖(aₜ − aₜ₋₁) − (aₜ₋₁ − aₜ₋₂)‖²`,
i.e. the discrete jerk of the action signal:

```python
def action_rate2_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    a = env.action_manager.action
    a_prev = env.action_manager.prev_action
    a_prev2 = env.action_manager._prev_prev_action   # add a buffer
    return torch.sum((a - 2 * a_prev + a_prev2) ** 2, dim=-1)
```

The Grad-CAPS paper shows this term lets the policy keep large *monotone*
motions (which `action_rate_l2` alone over-penalizes) while still killing
zig-zag. On HalfCheetah/Humanoid the gap was substantial (Grad-CAPS
recovered 30%+ task reward over plain CAPS while keeping action variance
similarly low).

### S5. CAPS spatial smoothness term

Custom loss hook in `RslRlPpoActorCriticCfg` (RSL-RL exposes a `loss_fn`
override): for each minibatch state `sₜ`, sample a noisy `s′ₜ ∼ 𝒩(sₜ, 0.05²)`
and add `λ·‖π(sₜ) − π(s′ₜ)‖²` to the loss. Costs one extra actor forward
pass per minibatch. Typical λ ≈ 1.0.

This is the *only* item in this list that needs modifying the trainer rather
than the env. Defer until S1–S4 plateau.

### S6. Joint-limit L1 penalty

`RewardsCfg`. `joint_pos_limits` term in Isaac Lab. Without this the policy
will happily live on the limits of `panda_joint*`, which produces visible
jitter and harms sim-to-real torque tracking. ω ≈ −1e⁻² is a reasonable
starting point.

### S7. Reduce action scale, increase decimation

`FrankaEEPoseTrackingEnvCfg`. The current `JointPositionActionCfg(scale=0.5)`
with `decimation=2` (so a control step = `2 × 1/60 s ≈ 33 ms`) gives the
policy 33 ms × 0.5 ≈ ±17 ms-worth of joint-space delta per step at full
saturation, which is plenty of room for jitter. Try `scale=0.25`, or
`decimation=4` (= 67 ms control period) and re-tune `action_rate_l2`'s
final weight. Coarser decimation also lets `joint_vel_l2`, `joint_acc_l2`
average over more sim steps and become a better proxy.

---

## 4. Suggested sequencing

If you only have time for a small subset, in priority order:

1. **C3** (`make_quat_unique=True`) — one line, free, fixes a latent bug.
2. **C6** (expose target velocity to the policy) — one obs term, removes a
   solvable-but-wasted inference burden.
3. **S6** (joint-limit penalty) — single reward term, very cheap, kills a
   common source of jitter.
4. **S1** (`joint_acc_l2` + `joint_torques_l2`) — two reward terms; clean
   improvement to motion quality.
5. **C4** (progress reward, curriculum-gated) — best return-on-effort for
   early-training convergence.
6. **S3** (EMA action filter) — moderate code (new action term wrapper),
   but the single biggest sim-to-real win in the literature.
7. **C2** (keypoint reward) — the biggest accuracy lever; defer until the
   simpler items are confirmed working.
8. **C5** (asymmetric critic) — requires adding a `critic` ObsGroup and a
   handful of new obs terms; pays off most in the late-training phase.
9. **S4** (Grad-CAPS) and **C7** (domain randomization) — go together once
   the policy is reliably solving the task.

Each item is independently testable: add it behind a default-off flag,
flip it on, retrain, and compare against a baseline curriculum stage 4
(`Isaac-EE-Pose-Tracking-Franka-Play-v0`). The existing
`pose_tracking_stage` curriculum return value (`{"stage": float}`) is
already logged to RSL-RL extras — extend that with per-reward-term
contributions to see which signals are doing the work.

---

## Sources

- [Whole-Body End-Effector Pose Tracking — Portela et al. 2024 (arXiv 2409.16048)](https://arxiv.org/html/2409.16048v2) — origin of the delayed-2 s settling reward, keypoint position error, terrain-error curriculum.
- [Gradient-based Regularization for Action Smoothness (Grad-CAPS) — Chiu et al. 2024 (arXiv 2407.04315)](https://arxiv.org/abs/2407.04315) — second-order action penalty, displacement normalization.
- [Regularizing Action Policies for Smooth Control (CAPS) — Mysore et al. 2021](https://sidmysore.github.io/publication/2020-12-11-CAPS-1) — temporal + spatial smoothness; ~80% power saving on real quadrotor.
- [Asymmetric Actor Critic for Image-Based Robot Learning — Pinto et al. 2017 (arXiv 1710.06542)](https://arxiv.org/abs/1710.06542) — original asymmetric AC formulation.
- [Informed Asymmetric Actor-Critic — Kallinteris et al. 2025 (arXiv 2509.26000)](https://arxiv.org/abs/2509.26000) — proves unbiasedness with arbitrary privileged signals.
- [Bridging the Sim-to-Real Gap with Isaac Lab — NVIDIA, 2025](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/) — distance + motion penalty reward template; randomization ramp.
- [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning — 2025 (arXiv 2511.04831)](https://arxiv.org/html/2511.04831v1) — official framework overview.
- [Reward Training Wheels — Wang et al. 2025 (arXiv 2503.15724)](https://arxiv.org/html/2503.15724v1) — adaptive auxiliary rewards for robotics RL.
- [Reinforcement Learning with Lie Group Orientations — Schöller et al. 2024 (arXiv 2409.11935)](https://arxiv.org/pdf/2409.11935) — orientation action heads on SO(3).
- [A Primer on SO(3) Action Representations in Deep RL — 2025 (arXiv 2510.11103)](https://arxiv.org/pdf/2510.11103) — comparison of orientation parameterizations.
- [Boosting RL in Continuous Robotic Reaching Tasks with Adaptive Potential Functions — Yang et al. 2024 (arXiv 2402.04581)](https://arxiv.org/pdf/2402.04581) — potential-based reward shaping for reaching.
- [Improving Action Smoothness for a Cascaded Online Learning Flight Control System — 2025 (arXiv 2507.04346)](https://arxiv.org/pdf/2507.04346) — temporal smoothness + low-pass filter hybrid.
- [Isaac Lab Domain Randomization — IsaacGymEnvs docs](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/docs/domain_randomization.md) — best-practice guidance on ramping randomization.
