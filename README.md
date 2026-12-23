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

Read the bar at the bottom from left to right: pick a **driver**, a **car** and a **track**, then **watch**, **drive** or **train**. Pause, speed and view are always at the right end.

<table>
<tr>
<td width="50%"><img src="docs/media/driver.jpg" alt="The list of drivers"></td>
<td width="50%"><img src="docs/media/car.jpg" alt="The car menu"></td>
</tr>
<tr>
<td><b>Pick a driver.</b> One click puts it at the wheel. Drivers you train join the list.</td>
<td><b>Change the car while it drives.</b> Less grip, weak brakes, steering that pulls. The driver isn't told.</td>
</tr>
<tr>
<td><img src="docs/media/train.jpg" alt="Training a new driver"></td>
<td><img src="docs/media/follow.jpg" alt="Close-up of the car and its LiDAR beams"></td>
</tr>
<tr>
<td><b>Train a new one.</b> Choose race, smooth or drift and watch it learn. It takes the wheel when it's done.</td>
<td><b>See what it sees.</b> The blue lines are the LiDAR beams, its only view of the road.</td>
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
uv run sdc cloud experiments/race.json --kaggle --wait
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

Following the centre line with every corner at the limit of grip gives about 8.2 laps; the racer beats it by cutting corners on a racing line. How it got there, including what didn't work, is in [the story](docs/STORY.md).

**Six built-in drivers**, each with its own character:

- **racer** is the fastest, but it only knows the car it trained on.
- **quick** drives any track, sharp corners included, keeps some room to the walls and feels its tyre grip.
- **drifter** slides through corners and drives straight in between.
- **all-rounder** trained with random grip and faults that strike mid-drive, so it copes with a changed car.
- **adaptive** has a memory. It feels how the car responds, works out its own tyre grip and slows down when it drops.
- **steady** is slow (about 2.8 laps a minute) and hardly ever crashes on smooth tracks: twice in 768 car-minutes at 100%, 70% and 60% grip. Sharp corners are too much for it.

| Laps per minute (crashes per car per minute) | racer | all-rounder | adaptive |
|---|---|---|---|
| The car as built | **4.16** (0) | 3.87 (0) | 3.77 (0) |
| Steering pulls right | 3.65 (3.0) | **3.89** (0.02) | 3.74 (**0**) |
| Tyre grip 70% | 2.32 (19) | **3.35** (2.3) | 3.27 (**0.02**) |

Try it: pick adaptive in the Driver menu, lower the tyre grip in the Car menu, and watch the grip it feels follow. With its memory frozen it crashes about 8 times a minute at 70% grip. Below 70% it still crashes: every other minute at 60%, more at 50%.

On sharp corners, the kind you get by drawing a square or a triangle, at normal grip:

| Drawn sharp tracks | racer | all-rounder | adaptive | quick | drifter |
|---|---|---|---|---|---|
| Speed, m/s | **4.46** | 4.32 | 3.97 | 4.30 | 3.64 |
| Crashes per minute | 0.83 | 1.21 | 2.07 | **0** | **0** |

![The drifter on three sharp tracks, orange where it slides](docs/media/drifter.gif)

On slippery roads quick slows down. At 70% grip it crashes about once an hour, at 50% about once every five minutes.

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
src/sdc/simulator  the world: tracks, car physics, LiDAR, obstacles, points
src/sdc/drivers    the brains: Double DQN, SAC, and the memory
src/sdc/training   practice, exams, the library of trained drivers
src/sdc/app        the window and its menus
src/sdc/gpu        the simulator and training again, for graphics cards
experiments/       training recipes
docs/              how it works, and the story
```

New to the code? [How it works](docs/HOW_IT_WORKS.md) explains it with no machine learning needed.

## Development

```bash
uv sync --extra jax
uv run pytest -q                                   # ~300 tests
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

CI runs the tests on Linux (Python 3.10 to 3.13) and Windows for every pull request.

## Roadmap

- 360° sensing with a denser front, for reversing and traffic from behind (in progress)
- A driver as fast as the racer and as safe as steady, down to very low grip
- Driving around obstacles without crashing
- A ROS 2 bridge, then a real RC car

## History

It started in 2022 with three sensors and a Double DQN. [The story](docs/STORY.md) tells what happened since, the [changelog](CHANGELOG.md) lists it, and the first version is on the [`legacy-main`](../../tree/legacy-main) branch.

## License

[MIT](LICENSE)
