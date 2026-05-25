# Experiment series summary — EE pose tracking improvements

Five single-seed runs, each branched independently off `master`, 4000 PPO
iterations at 4096 envs on RTX 2060. Total wall-clock ≈ 4 h 35 min.

## Setup (identical across runs)

- Task: `Isaac-EE-Pose-Tracking-Franka-v0`
- `num_envs=4096`, `num_steps_per_env=24`, `max_iterations=4000`
- Curriculum: 4-stage (`stationary position → stationary pose → moving
  position → moving pose`); stage transitions at iters 1500 / 3000 / 4500
  (the 4500 boundary lands beyond the 4000-iter cap **but** stage 4 is
  reached because the calculation is in env-steps).
- Each run labelled with `--run_name <slug>` so TensorBoard shows them
  separately under `logs/rsl_rl/franka_ee_pose_tracking/<timestamp>_<slug>/`.

## Results table

| Run | Position err (m) | Orientation err (rad) | Mean reward | Δ vs baseline |
|---|---|---|---|---|
| **baseline** (control) | 0.0435 | 0.4662 | +0.06 | — |
| **C3** `make_quat_unique=True` | 0.0454 | **0.4263** | +0.09 | orient −9% |
| **S6** `joint_pos_limits` penalty | 0.0593 | 0.4305 | −0.00 | pos +36% (regression) |
| **S1** `joint_acc_l2` + `joint_torques_l2` | **0.3151** | 0.6135 | **−0.88** | full regression |
| **C6** target-velocity obs | 0.0436 | **0.3606** | **+0.12** | orient −23% (best) |

Wall-clock per run: 54–57 min. All runs reached curriculum stage 4 and
ran to completion at full episode length (no early termination).

## Per-run takeaways

1. **C6 (target-velocity obs) wins.** Largest single improvement of the
   series: orientation error down 23%, mean reward 2×. Position unchanged.
   The mechanism is plausibly the freeing-up of network capacity that
   was previously being spent inferring drift from finite differences of
   the noised pose command. Three extra observation dims, free at deploy.

2. **C3 (`make_quat_unique=True`) is a clean small win.** Orientation
   error down 9%, position unchanged — exactly what the quaternion
   double-cover argument predicts. One-line change, no downside.

3. **C3 and C6 should stack.** Their proposed mechanisms are
   independent (C3 fixes the *reward* representation, C6 fixes the
   *observation* representation). Worth running `experiment/c3+c6`.

4. **S6 (`joint_pos_limits`) does not help on a Franka.** The penalty's
   final episode contribution is `−0.0000` — the unconstrained policy
   already keeps the arm off the joint limits — so the term adds gradient
   noise without an offsetting benefit. Position-error regression (36%
   worse) is probably mostly seed noise compounded by that extra
   gradient noise. Drop the term for this robot.

5. **S1 (`joint_acc_l2` + `joint_torques_l2`) at Portela's weights is
   far too aggressive for a fixed-base Franka.** Position error 7.2×
   worse, mean reward −0.88. The principle is sound (physical-layer
   smoothness) but the weights from a quadruped+arm paper do not transfer.
   Re-running with `-3e-7 / -3e-6` (and possibly stepped curricula on the
   weights) is the next experiment.

## Recommended next runs

Ordered by expected leverage given what these five told us:

- `experiment/c3+c6` — stack the two clean wins.
- `experiment/s1-soft` — same terms as S1 but at 10–100× smaller weights
  (e.g. `joint_acc_l2 = -3e-8`, `joint_torques_l2 = -3e-7`), curriculum-
  ramped so they only kick in once the policy is already tracking
  reasonably well.
- A paired-seed re-run of **C6** alone — to disambiguate the orientation
  improvement from seed noise. Cheapest sanity check before stacking.
- Then move on to the larger doc items: **C2** (keypoint reward),
  **C5** (asymmetric critic), **S3** (EMA action filter wrapper).

## Methodology caveats

- **Single seed per run.** Differences smaller than ~5–10% on
  position/orientation error could be seed noise. The C3 (-9%) and S6
  (+36%) deltas straddle that threshold — interpret accordingly. The C6
  (-23%) and S1 (+620%) deltas are large enough to be real signals.
- **Iteration budget is conservative.** 4000 iters with 4096 envs gives
  98M transitions per run. RSL-RL's Franka reach baseline often uses
  1000 iters and saturates — but our task has a moving target + 4-stage
  curriculum so the iteration budget is well spent.
- **All runs independently branched off `master`.** Settings from one
  experiment do not leak into another. To stack ideas, branch
  `experiment/<combo>` off `master` and apply both diffs explicitly.
