# The story of this project

How a red rectangle on a black screen became a car that races, and what went wrong on the way.

## 1. March 2022: three sensors and a black screen

![The first version](media/2022.png)

The first version was eight Python files. A car drove between two hand-drawn lines and measured
the distance to the walls in three directions. It could do three things: left, right, brake. It
got +1 for passing a gate and -1 for touching a wall.

The driver was a **Double DQN**, a network of three small layers that guesses how many points each
action will bring and picks the best. It is still in the project, in `drivers/ddqn.py`, next to
its successors. The original lives on the `legacy-main` branch.

I came back to it now and then until 2024, but it stayed what it was: a car in pixels.

## 2. December 2026: a real car in a real world

So I started again. The new car is a 0.9 m RC car measured in metres and kilograms, with tyres
that slide, a motor that runs out of breath and a handbrake. Three sensors became a 32-beam LiDAR.
Tracks are made at random, and every driver takes its exam on four tracks it has never seen.

The old Double DQN moved in and drove **3.6 laps a minute**. Then it forgot. One exam 3.61 laps,
the next 1.65, then 3.25.

**What I learned:** it had 30 actions to choose from, many nearly the same. A tiny change in its
guesses flips the choice, and at speed one wrong choice is a crash. It was playing piano on a
steering wheel.

## 3. Turning the wheel instead of pressing keys

The answer was **Soft Actor-Critic (SAC)**, which sets steering and throttle to any value. It was
smoother and faster, and it stopped improving at about 4.5 laps.

The driver was not the problem, the exam was: a drive lasted 60 seconds, and at that speed 4.5 laps
is all that fits. In ten-minute drives the same driver did 45 laps.

**What I learned:** when a score stops moving, check the ruler first.

## 4. The drifter that wouldn't drift

I wanted a drifter, so I paid for sliding. The first one took the money and never slid more than
10 degrees. I paid more: it slid, and crashed in 60 to 80% of drives. I made crashes expensive: it
became timid.

**What I learned:** a driver does what you pay for, not what you mean. The rewards became an
input, so one driver can be asked to race, drive smoothly or drift. A drifter that slides for a
whole exam without crashing is still open.

## 5. From hours to minutes

On an ordinary processor the car managed 150 to 280 steps of practice a second, so one idea could
cost a night. I wrote the
simulator and the learner a second time for graphics cards, and used Kaggle's free ones.

| | Steps of practice per second |
|---|---|
| 4-core computer | 150 to 280 |
| Kaggle graphics card | 4,500 to 7,000 |

Now a first answer took ten minutes. The **racer** that came out of it drove **8.4 laps in two minutes**
on tracks it had never seen. Following the middle of the road at the limit of grip gives about
8.2. It wins by cutting corners, which nobody taught it.

It was not a straight line up:

```mermaid
xychart-beta
    title "The racer's exams while it trained"
    x-axis "millions of steps" [2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20]
    y-axis "laps in 2 minutes" 5 --> 9
    line [8.14, 7.58, 8.40, 7.82, 7.21, 7.89, 6.82, 6.24]
```

The best driver was a third of the way in. **What I learned:** keep the best one, not the last one.

## 6. The racer meets a worn tyre

Then I changed the car while it drove. With 70% of its tyre grip the racer crashed 19 times a
minute. It had learned one car by heart.

The **all-rounder** practised on cars that break: random grip, steering that pulls, failing
brakes. It is slightly slower on a good car and crashes far less on a bad one.

| Laps a minute (crashes a minute) | Racer | All-rounder |
|---|---|---|
| The car as built | **4.16** (0) | 3.87 (0) |
| Steering pulls right | 3.65 (3.0) | **3.89** (0.02) |
| 70% tyre grip | 2.32 (19) | **3.35** (2.3) |

## 7. Feeling the road

Telling a driver its exact grip helps, but no real car knows that number. A person feels it: brake,
and notice what the car does. That needs a memory.

The first memory learned from the driver's points, together with the driver. Out of it came
**steady**, which crashed only twice in 768 minutes of driving at 100, 70 and 60% grip. It looked
like a success. Then I tested the memory by itself: it guessed the same grip on a good road and on
a slippery one. Steady is safe because it is slow, about 2.8 laps a minute, not because it feels
anything.

**What I learned:** a good result can have the wrong reason. Test the part, not only the whole.

So I gave the memory its own lesson. The simulator knows the true grip, so during training the
memory guesses it and is corrected. The driver sees only the guess. That made **adaptive**, and this
time I tested the part:

| Real grip | What it feels | Crashes a minute | The same driver, memory frozen |
|---|---|---|---|
| 100% | 102% | 0 | 0 |
| 70% | 74% | 0 | 8.1 |
| 60% | 65% | 1.2 | 12.0 |

Nobody tells it the grip. It feels the tyres let go, and slows down.

## 8. Sharp corners

Then I drew a square, and every driver hit the wall. They had practised on smooth random tracks and
had never seen a tight corner. So most of the practice tracks got sharp corners, and hitting a wall was
no longer the only thing that cost points: driving right beside one did too.

The first try learned to crash on purpose. I had made time so expensive that ending the drive early
was the cheapest way out. The version saved before that happened never crashed, but it was slow:
driving faster earned it nothing.

With the points fixed, **quick** came out: 4.35 m/s on sharp tracks, close to the 4.4 I work out as
the limit, and no crashes in about three hours of driving. Its memory passes the same test as
adaptive's:

| Real grip | What it feels | Crashes a minute | The same driver, memory frozen |
|---|---|---|---|
| 100% | 100% | 0 | 0 |
| 70% | 73% | 0.2 | 1.8 |
| 50% | 63% | 0.9 | 9.7 |

The same recipe, with points for sliding in corners, made the **drifter**.

**What I learned:** before training, check that driving well pays more than giving up.

## 9. Slippery roads

Quick still crashed when the road got slippery. I thought it misjudged its grip, so I told it the true
grip, and it crashed about as often. Telling it the road was worse than it was made it slower, and it
crashed more. In most crashes the car was already sliding, and it had hardly practised that. So I gave
it more practice on slippery roads and changed nothing else.

| Crashes a minute, random tracks / sharp tracks | The first quick | Quick now |
|---|---|---|
| Normal grip | 0.01 / 0 | 0 / 0 |
| 70% grip | 0.14 / 0.17 | 0.01 / 0.02 |
| 50% grip | 1.83 / 0.90 | 0.24 / 0.13 |

It costs 1 to 4% of its speed on normal roads. It also feels its grip better: at 50% it feels 53%, where
the first one felt 63%. With its memory frozen it crashes 7 times a minute there.

**What I learned:** test the obvious explanation before training for it. Mine was wrong.

## 10. Where it is now

- Six drivers to watch, each with its own character: racer, quick, drifter, all-rounder, adaptive, steady.
- One command to install, one to run, and a window where you pick a driver, a car and a track, then watch, drive or train.
- Code in five folders, explained in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

**Not solved yet**

- **Never crashing.** In a longer test adaptive crashed once in 256 minutes at full grip and twice at 70%. At 60% it crashes about every other minute, and at 50% several times a minute.
- **Obstacles.** A driver that never saw one crashes nearly every time. Training with them helped, but it still crashes in about half its drives.
- **A real car.** The simulator was built with one in mind. That is the last chapter.
