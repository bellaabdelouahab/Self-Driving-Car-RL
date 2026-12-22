<div align="center">

# Self-Driving Car

**Cars that teach themselves to race, with nothing but a LiDAR and trial and error.**

[![CI](https://github.com/bellaabdelouahab/Self-Driving-Car-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/bellaabdelouahab/Self-Driving-Car-RL/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bellaabdelouahab/Self-Driving-Car-RL)](https://github.com/bellaabdelouahab/Self-Driving-Car-RL/releases)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![The built-in racer driving](docs/media/demo.gif)

</div>

A top-down racing simulator where a reinforcement-learning agent learns to drive from scratch. It never sees the track map: like a real robot car, it only gets distances from 32 LiDAR beams, its own speed and how it sits on the road. The physics are those of a 0.9 m RC car, with tyres that slide, a real motor curve and a handbrake, so what it learns is meant to carry over to real hardware.

The trained driver that ships with the project finishes **8.4 laps in a 2-minute test on tracks it has never seen**, faster than a car that follows the centre line at the limit of grip.

## Try it in one minute

```bash
git clone https://github.com/bellaabdelouahab/Self-Driving-Car-RL.git
cd Self-Driving-Car-RL
pip install uv          # once, if you don't have it
uv sync                 # Python 3.10-3.13, all dependencies
uv run sdc demo         # watch the built-in racer
```

Then open the full app with `uv run sdc view`, or drive yourself with `uv run sdc drive` (arrows to steer and drive, Space for the handbrake). Tested on Linux and Windows; it needs a display.

## What you can do

<table>
<tr>
<td width="50%"><img src="docs/media/welcome.jpg" alt="Welcome screen"></td>
<td width="50%"><img src="docs/media/watch.jpg" alt="Watching a trained driver"></td>
</tr>
<tr>
<td><b>Start in one click.</b> Watch a trained driver, drive yourself, teach a new driver or build a track.</td>
<td><b>Watch.</b> Follow the car, ride behind it, speed time up, or replay any test it drove during training.</td>
</tr>
<tr>
<td><img src="docs/media/teach.jpg" alt="Teaching a new driver"></td>
<td><img src="docs/media/follow.jpg" alt="Close-up of the car and its LiDAR beams"></td>
</tr>
<tr>
<td><b>Teach.</b> Pick a goal (race, drive smoothly, or drift) and watch a new driver learn it live.</td>
<td><b>See what it sees.</b> The blue lines are the LiDAR beams, the only view of the world the driver gets.</td>
</tr>
</table>

**Four track looks**, drawn procedurally: Circuit, Street, Rally and Night.

![Circuit, Street, Rally and Night themes](docs/media/themes.jpg)

**Obstacles and pedestrians** to steer around: cones, tyre stacks, oil drums, straw bales, parked cars and people walking across the road. A safety brake steps in before a crash.

![Every obstacle prop](docs/media/props.png)

<img src="docs/media/obstacles.jpg" alt="Obstacles on the Street theme" width="70%">

**Draw your own tracks** with the mouse. The pen steers like a car, so every track is drivable, and drawn tracks join the training set.

## How it learns

```mermaid
flowchart LR
    T[Track] --> L[LiDAR<br/>32 beams, 270°]
    C[Car state<br/>speed, yaw rate, steering] --> O
    L --> O[Observation]
    G[Goal<br/>race / smooth / drift] --> P
    O --> P[Policy network<br/>SAC, 2 x 256]
    P --> A[Steer, throttle, handbrake]
    A --> S[Physics<br/>200 Hz, Pacejka tyres]
    S --> R[Reward<br/>progress, speed,<br/>crashes, comfort]
    R -. learns from .-> P
    S --> T
```

- **The policy** is trained with Soft Actor-Critic. It outputs continuous steering, throttle and handbrake 20 times a second.
- **The reward** pays for progress along the track and for speed, and charges for crashes and time; for smooth driving it also charges for jerk and g-force. The weights are an input to the network, so **one model learns every style** and switches when you change the goal.
- **Robust by design**: during training each car gets random grip, mass, power, sensor noise and delays, and faults such as a steering pull or a brake failure can hit mid-drive.
- **Tested fairly**: drivers are scored on four tracks they never train on.

## Training on a GPU

The simulator, the learner and the training loop also exist in [JAX](https://github.com/jax-ml/jax), so thousands of cars drive and learn at once on a GPU, in a single compiled program.

```mermaid
xychart-beta
    title "Training speed (transitions per second)"
    x-axis ["CPU, 4 cores", "Kaggle T4 GPU (JAX)"]
    y-axis "transitions / s" 0 --> 7000
    bar [280, 6000]
```

Kaggle gives free GPUs, and one command trains there and brings the run back:

```bash
uv sync --extra jax
uv run sdc cloud experiments/jax/race_gpu.json --kaggle --wait
```

A model trained on the GPU is exported to the same format and scored by the same simulator as a local one.

## Results

Best test score per approach, in laps per 2-minute test on four unseen tracks:

```mermaid
xychart-beta
    title "Laps in a 2-minute test on unseen tracks"
    x-axis ["Drift reward", "Race reward", "Race + comfort", "Built-in racer"]
    y-axis "laps" 6 --> 9
    bar [7.0, 7.86, 8.21, 8.40]
```

Following the centre line with every corner at the limit of grip gives about 8.2 laps; the racer beats it by cutting corners on a racing line. The full story, including what didn't work, is in [docs/HANDOFF.md](docs/HANDOFF.md).

**Three built-in drivers.** The racer is the fastest, but it only knows the car it trained on. The all-rounder trained with random tyre grip and faults that strike mid-drive (a steering pull, failing brakes, touchy pedals), so it copes when you change the car in the Car panel:

| Laps per minute (crashes per car per minute) | Racer | All-rounder |
|---|---|---|
| The car it knows | **4.15** (0) | 3.87 (0) |
| Steering pulls right | 3.61 (3.4) | **3.88** (0.1) |
| Tyre grip 70% | 2.30 (18) | **3.34** (2.3) |

The third, steady, has a memory and works out its tyre grip from how the car responds. It gives up speed (about 2.8 laps a minute) to stay on the road: 2 crashes in 768 car-minutes at 100%, 70% and 60% grip. At 50% it still crashes often.

Watch them side by side: `uv run sdc view racer`, `uv run sdc view all-rounder`, `uv run sdc view steady`.

## Commands

| Command | What it does |
|---|---|
| `sdc demo` | Watch the built-in racer |
| `sdc view [run] [--theme night]` | The full app; with a run name, watch that driver |
| `sdc drive [run]` | Drive yourself, optionally against a trained driver |
| `sdc train NAME --settings FILE.json` | Train headless |
| `sdc runs` / `sdc replay NAME` | List trained drivers / replay their tests |
| `sdc import PATH` | Bring a run folder or zip into the library |
| `sdc cloud FILE.json --kaggle` | Train on Kaggle's GPUs |
| `sdc bench` | Measure simulator speed |

Runs, tracks and recordings live in your user data folder; set `SDC_DATA_DIR` to put them elsewhere.

## Project layout

```
src/sdc/sim        simulator: tracks, car physics, LiDAR, collisions, obstacles, rewards
src/sdc/agents     Double DQN and SAC, one file each
src/sdc/training   trainer, run library, demonstrations, evaluation
src/sdc/jax        the simulator, SAC and trainer in JAX, for the GPU
src/sdc/ui         the app: menu, HUD, themes, track editor
experiments/       settings files and notes for each experiment
docs/              DESIGN.md (the spec), HANDOFF.md (results and lessons)
```

## Development

```bash
uv sync --extra jax
uv run pytest -q                                   # ~300 tests
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

CI runs the tests on Linux (Python 3.10 to 3.13) and Windows for every pull request.

## Roadmap

- 360° sensing with a denser front, for reversing and traffic from behind (in progress)
- Memory (a recurrent policy) to adapt to a car whose grip or steering changes mid-drive
- A ROS 2 bridge, then a real RC car

## History

The first version (2022) used pyglet and a Double DQN; it lives on the [`legacy-main`](../../tree/legacy-main) branch. Version 2 is a full rewrite: see the [changelog](CHANGELOG.md).

## License

[MIT](LICENSE)
