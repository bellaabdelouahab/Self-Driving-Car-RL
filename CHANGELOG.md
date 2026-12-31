# Changelog

## Unreleased

- The goal can change while a driver trains: pick another one, or move the sliders. What it remembers is judged by the new goal too, and its best driver is picked by that goal from then on.
- Pick how often a training is tested, before it starts or while it runs.
- The training card shows how many of the last tries got round this track, and says when it is solved. Change track can wait until you click.
- Train has buttons to move to a new track and to test the driver now, and Practise on lists the tracks you drew. The card says when practice moves to another track.
- Stop training ends with a last test you can watch, then saves. Click again to skip it.
- Four new looks for the tracks: a race circuit with gravel traps and a start grid, a city, a gravel road through a forest, and neon at night.
- You see the driver's test drives while it trains, where the picture used to freeze, and a bar for each test so far. A new training is tested every 20,000 steps.
- When a training stops you can give the driver a name.
- The terminal shows a line per test instead of TensorFlow's notes.
- The Track panel shows small pictures of your tracks: click one to drive it.
- Drawing a track stays smooth however long it gets. A loop closes by itself when you come back to the start, and Close the loop finds a way back from much further off.
- Smoother all round: slanted edges aren't jagged any more, text uses your system's own font, lists glide when you scroll and the road follows the pen without steps.
- Track pictures and drivers are lists you scroll, with a bar you can drag. So are panels too tall for the window.
- Pause, speed and view are always in the bar at the bottom, instead of inside different panels.
- The Driver panel says what each driver is good at, with ratings for speed, sharp corners and slippery roads.
- Move the pen back over the road you just drew to erase it, then carry on from there.
- A finished drawing shows right away; the detailed picture of it is painted in the background.
- A car you watch is no longer sent back to the start after a minute.
- Two more built-in drivers. Quick handles sharp corners: no crashes in about 3 hours of driving on drawn tracks such as squares and triangles, where the racer crashes about 0.8 times a minute. It copes with slippery roads too: about one crash an hour at 70% grip. The drifter slides through corners and drives straight in between.
- Training: tracks with sharp corners, points for keeping room to the walls, sliding that only pays in corners, and exams that no longer make the graphics card wait. A driver now trains in about 15 minutes.
- A fourth built-in driver, adaptive: its memory feels the tyre grip and it slows down when grip drops. At 70% grip it crashes about 0.02 times a minute, the all-rounder 2.3 times.
- The bottom bar reads as one path: pick a driver, a car and a track, then watch, drive or train.
- One click in the Driver menu puts a driver at the wheel. A driver that finishes training joins the list and takes it.
- The code is sorted into five folders: simulator, drivers, training, app, gpu.
- A guide to the code (`docs/HOW_IT_WORKS.md`) and the story of the project (`docs/STORY.md`).
- Fixed: training on the graphics card started some drives beside the road, already in a wall (about 7% of them in a test on 32 roads).
- Training recipes moved to `experiments/*.json`; the old experiment scripts are gone.

## 2.1.0 (2026-12-22)

- A third built-in driver, steady, with a memory (an LSTM beside the driver network). Slower, but it hardly ever crashes down to 60% grip. (Tested later: its memory doesn't tell grip apart; it is safe because it is slow.)
- Obstacles always leave the car a way through.
- Training: drivers with memory, random tyre grip and obstacles on the GPU; the safest policy is saved beside the fastest.

- A second built-in driver, the all-rounder: it copes when the car changes under it.
- A Car panel changes tyre grip, brakes, motor power, steering pull and drifting while the car drives.
- Cars glide at the screen's frame rate instead of jumping 20 times a second.
- One car by default; extra cars are faded copies of the same driver, the watched one ringed.
- Teach is now Train; drawn icons; plainer, shorter text.
- Drawing a track keeps its tools open, docked out of the way; obstacles and people from the Tracks panel.

## 2.0.0 (2026-12-22)

A rewrite of the 2022 project: a new simulator, new learners and a new app.

**Try it**
- `sdc demo` watches the built-in racer: 8.40 laps in a 2-minute test drive on tracks it never trained on.
- A welcome screen and plain-language modes: Watch, Drive, Teach, Tracks.
- Track themes (Circuit, Street, Rally, Night) and realistic obstacles.

**Simulator**
- Real units and RC-car physics: a kinematic grip model and a dynamic bicycle with Pacejka tyres, load transfer, a motor curve, wheelspin, a locking handbrake.
- Sphere-traced LiDAR, an IMU and wheel-speed hardware profile, sensor noise and delays.
- Random tracks, tracks drawn with the mouse, low-grip patches, obstacles and walking pedestrians, a safety brake.
- Domain randomisation and mid-drive faults (steering pull, brake failure).

**Learning**
- Double DQN and SAC, one file each; evaluation on held-out tracks, checkpoints and resume.
- One model for many goals: the reward weights are an input, so it races, drives smoothly or drifts on request.
- The simulator, SAC and trainer also in JAX: thousands of cars on a GPU, about 20-40x faster than the CPU path.
- `sdc cloud --kaggle` trains on Kaggle's free GPUs and imports the run.

**App**
- Watch, drive and train from one window; a chase camera; demonstrations; an episode library that replays any evaluation from training.

## 1.0 (2022-2024)

The original pyglet + Double DQN version, on the `legacy-main` branch and the `v1-legacy` tag.
