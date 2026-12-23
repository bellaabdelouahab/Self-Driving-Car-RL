# How it works

A tour of the code for someone who knows basic Python and nothing about machine learning.

## The idea

Nobody tells the car how to drive. It tries things, gets points for what went well and loses
points for crashing, and slowly prefers what earned more. That is reinforcement learning.

Twenty times a second:

1. The car looks around: how far away is the edge of the road in 32 directions, how fast am I going?
2. The **driver** (a small neural network) turns those numbers into steering, throttle and handbrake.
3. The **simulator** moves the car and gives points: more for going far and fast, a big minus for a crash.
4. While training, the driver **remembers** what happened and **learns** from it.

In code, this is the whole loop (shortened from `training/trainer.py`):

```python
action = driver.choose_action(what_it_sees)
result = env.step(driver.to_controls(action))
driver.remember(...)   # what it saw, what it did, the points, what it saw next
driver.learn()
```

## The five folders

Everything is in `src/sdc`. Read them in this order; each one only needs the ones above it.

| Folder | What it is | Start with |
|---|---|---|
| `simulator/` | The world: tracks, the car, what it senses, points | `env.py` |
| `drivers/` | The brains that learn to drive | `ddqn.py`, then `sac.py` |
| `training/` | Practice, exams, saving the best driver | `trainer.py` |
| `app/` | The window and its menus | `window.py` |
| `gpu/` | A second copy of the simulator and training that runs on a graphics card | skip it at first |

`__main__.py` reads the `sdc` commands and calls the right folder.

### simulator

- `env.py`: moves many cars at once. `reset` puts them on the track, `step` moves them.
- `physics.py`: how the car moves. A simple version that can't slide, and a full one that can.
- `senses.py`: the LiDAR beams and motion readings, with their noise and delays.
- `car_condition.py`: what is different or broken: worn tyres, weak brakes, steering that pulls.
- `rewards.py`: the points.
- `random_tracks.py`, `track.py`: making tracks and measuring how far along a car is.
- `obstacles.py`, `safety_brake.py`: things in the way, and an emergency brake.

### drivers

Every driver has the same few methods: `choose_action`, `remember`, `learn`, `save`, `load`.

- `ddqn.py`: the first idea. It picks one of 30 fixed actions, whichever it expects to earn the most.
- `sac.py`: the one that races. It sets steering and throttle smoothly, like turning a wheel instead of pressing keys.
- `memory.py`: an add-on that feels how the car responds and guesses its tyre grip.
- `replay.py`: the notebook where a driver remembers what happened.

### training

- `trainer.py`: the loop above, with exams.
- `evaluate.py`: the exam: drive tracks it never practised on, count laps and crashes.
- `settings.py`: every number you can change.
- `library.py`: finds, imports and replays trained drivers.
- `kaggle.py`: trains on Kaggle's free graphics cards.

### app

- `window.py`: the window; what happens on every frame and click.
- `panels/`: one file per menu: driver, car, track, watch, drive, train, settings.
- `world_view.py`: draws the track and cars.
- `widgets.py`, `layout.py`: buttons and sliders, and what holds them.

### gpu

The same rules as `simulator/` and `training/`, written with JAX so that a thousand cars practise
at once. Tests check that both copies agree. A driver trained here is saved in the same format.

## Try changing something

**Points.** Copy `experiments/race.json`, change `crash` or `speed` under `rewards`,
set `jax` to `null` (that part needs a graphics card), and train:

```bash
uv run sdc train my-driver --settings my-race.json
uv run sdc view my-driver
```

An ordinary computer needs hours for a good driver; Kaggle needs less than one.

**The car.** Open the app, let a driver drive, and change its grip or brakes in the Car menu.

**A new driver type.** Copy `drivers/ddqn.py`, keep the method names, and add it to `make_agent`
in `training/trainer.py`.

## Words you will meet

| Word | Meaning |
|---|---|
| observation (`obs`) | the numbers the driver sees |
| action | what it decides to do |
| reward | the points for one step |
| transition | one memory: saw, did, earned, saw next |
| episode | one drive, from start to crash or time-up |
| policy, actor | the network that drives |
| critic, Q | the network that predicts future points |
| replay | the store of memories it learns from |

## Checking a change

```bash
uv run pytest -q
uv run ruff check . && uv run mypy
```
