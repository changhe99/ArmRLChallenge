# Robotic Arm RL Tracking Challenge

Last updated: 2026-05-25

Repository for the Robotic Arm RL Tracking Challenge, tracking the end-effector position over
time for a standardized robotic arm. This repository wraps over the isaac lab repo
and provides a robotic arm reinforcement learning training setup for trajectory tracking.
In addition, unreachable commands are included in the later part of the training curriculum and testing scenarios. Results shows good overall tracking performance.

## State, Action, and Reward Design

The state is the current joint positions and velocities of the robotic arm, as well as the target position and the last commanded action. The action is a set of joint position commands to apply to the arm. The reward is a combination of tracking error and high action and joint rate penalties to regularize the policy.

## Trajectory

The trajectory is represented as a sequence of command poses and a linear forward velocity, integrated over time to produce the current command pose.

## Performance

The performance is evaluated using the tracking error metric, which is the Euclidean distance between the current arm position and the target position.

## Results

![Position Tracking Demo](media/position_tracking_demo_compressed.gif)

## Installation

### Setup

This project uses [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab) to run RL training. Ensure you have met the requirements listed by the offical repo.

Create a workspace and within clone this repo and the IsaacLab repo:

```
workspace/
├── ArmRLChallenge/         # this repo
└── IsaacLab/               # expected checkout of NVIDIA's IsaacLab repo
```

### Environment Setup

```bash
# from the repo root
python3.11 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip

# pulls Isaac Sim, torch+cu128, gymnasium, rsl-rl, pytest, etc.
pip install -r requirements.txt

# install this repo's arm_rl package
pip install -e .
```

Follow the [isaaclab installation instructions](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html).
