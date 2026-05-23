## HumanoidRLChallenge

Repository for the HumanoidRLChallenge, tracking the end-effector position over
time for a standardized robotic arm. The training stack runs on
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) on top of Isaac Sim 5.

### Layout

```
HumanoidRLChallenge/
├── requirements.txt        # runtime + dev deps (excluding editable IsaacLab)
├── pyproject.toml          # installs the local arm_rl package from src/
├── src/arm_rl/             # task code (env configs, agents, runners)
└── tests/                  # pytest installation smoke tests
```

`../IsaacLab` is expected to be a checkout of NVIDIA's IsaacLab repo (the
sibling symlink at `../IsaacLab` already points at one in this workspace).

### Setup

```bash
# from the repo root
python3.11 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip

# pulls Isaac Sim, torch+cu128, gymnasium, rsl-rl, pytest, etc.
pip install -r requirements.txt

# install Isaac Lab in editable mode from the sibling checkout
pip install -e ../IsaacLab/source/isaaclab \
            -e ../IsaacLab/source/isaaclab_assets \
            -e ../IsaacLab/source/isaaclab_rl \
            -e ../IsaacLab/source/isaaclab_tasks

# install this repo's arm_rl package
pip install -e .
```

### Verifying the installation

```bash
.venv/bin/python -m pytest
```

The tests under `tests/test_installation.py` confirm that Isaac Sim, Isaac
Lab, torch (with CUDA), gymnasium, rsl-rl, and the in-repo `arm_rl` package
are all importable. They deliberately do not launch `SimulationApp`, so they
are safe to run inside CI / headless workers.

#### Manual: end-to-end Isaac Sim launch

`tests/test_simulation_app.py` boots `SimulationApp` (via Isaac Lab's
`AppLauncher` with `rendering_mode="performance"` for the lightest RTX
preset) and verifies that `pxr` and the `isaaclab` modules come up. It is
gated behind the `simulation` pytest marker and **not** run by default
(slow, GPU-bound, single-process). Run it explicitly when you want to
confirm the simulator itself is healthy on a given machine:

```bash
.venv/bin/python -m pytest -m simulation -s
```
