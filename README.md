# Self-Driving Car

A top-down racing simulator where a car teaches itself to drive. It sees the track only through a LiDAR, like a real robot car, and learns by trial and error with reinforcement learning (SAC). The physics are those of a real 1:10 RC car (tyres that slide, a motor with a real torque curve, a handbrake), so a trained driver can later move to real hardware.

![The built-in racer driving](docs/media/demo.gif)

## Try it

You need [uv](https://docs.astral.sh/uv/) (`pip install uv`) and Python 3.10 to 3.13.

```bash
uv sync
uv run sdc demo        # watch the built-in racer
uv run sdc drive       # drive yourself: arrows to steer and drive, Space for the handbrake
uv run sdc view        # the full app: watch, drive, teach a new driver, build tracks
```

## What it can do

- **Watch** trained drivers, or replay any evaluation from a run's training history.
- **Drive** yourself, alone or against trained drivers, and record your laps as demonstrations.
- **Teach** a new driver from a goal: race, drive smoothly, or drift. One model can learn all three and switch between them.
- **Build tracks** by drawing them with the mouse; drawn tracks join the training set.
- **Train fast on a GPU**: the simulator and the learner are also written in JAX, so thousands of cars train at once. `sdc cloud --kaggle` trains on Kaggle's free GPUs in one command.
- **Stay safe**: obstacles, walking pedestrians, and a safety brake that steps in before a crash.
- **Cope with surprises**: random changes to grip, mass, power, sensor noise and delays, plus mid-drive faults (a steering pull, brake failure).

## How good is it

Laps in 60 seconds on four test tracks the drivers never trained on:

| Driver | Laps |
|---|---|
| Double DQN | 3.6 |
| SAC, drift reward | 4.7 |
| SAC on the GPU, race reward | 7.9 |
| **Built-in racer** (SAC, 20M transitions on Kaggle) | **8.40** |
| Following the centre line at full grip, every corner at its limit | ~8.2 |

Scores are each run's best evaluation. The racer beats the centre-line estimate, so it cuts corners on a racing line rather than following the middle of the road.

## How it works

Each car sees 32 LiDAR beams across 270 degrees, its own speed and yaw rate, and where it is on the road. The policy outputs steering, throttle and handbrake. The reward pays for progress along the track and speed, and charges for crashes, time, and (for smooth driving) jerk and g-force. The goal is part of the policy's input, so one network learns every style.

[docs/DESIGN.md](docs/DESIGN.md) has the full design; [docs/HANDOFF.md](docs/HANDOFF.md) has the latest results and lessons.

## Development

```bash
uv sync --extra jax     # JAX too, for GPU training
uv run pytest -q        # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run sdc train NAME --settings experiments/jax/race_gpu.json
```

```
src/sdc/sim       the simulator: track, car physics, LiDAR, collisions, rewards
src/sdc/agents    DDQN and SAC
src/sdc/training  the trainer, the run library, demonstrations
src/sdc/jax       the simulator, SAC and trainer in JAX, for the GPU
src/sdc/ui        the app
experiments/      settings files and notes for each experiment
```

The original 2022 version lives on the [`legacy-main`](../../tree/legacy-main) branch.

## Licence

See [LICENSE](LICENSE). Free for non-commercial use.
