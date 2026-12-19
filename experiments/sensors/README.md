# Sensors all around

Does the car drive better seeing all around it? Today's layout is 32 beams over 270° from the
front centre, blind behind. `experiments/jax/race_around.json` keeps 32 beams but covers 360°:
19 packed into the front ±60° (6.7° apart, against 8.7° today), 13 round the sides and rear,
the backward ones from a second sensor at the rear. Nothing else differs from `race_gpu.json`.

![today's layout and the 360° one](../../docs/sensors/front_vs_around.gif)

Three seeds each, 2.5M transitions on Kaggle. `best.keras` of every run, scored by `compare.py`
on 12 new tracks, 96 drives of 120 s per run:

| layout | seed | laps | crashed | speed (m/s) | jerk |
|---|---|---|---|---|---|
| 270° | 0 | 7.91 | 0% | 5.71 | 1.07 |
| 270° | 1 | 7.39 | 1.0% | 5.37 | 1.30 |
| 270° | 2 | 7.39 | 4.2% | 5.47 | 1.15 |
| **270° mean** | | **7.56** | **1.7%** | **5.52** | **1.17** |
| 360° | 0 | 7.85 | 0% | 5.67 | 1.32 |
| 360° | 1 | 7.94 | 0% | 5.74 | 1.62 |
| 360° | 2 | 7.52 | 0% | 5.43 | 1.58 |
| **360° mean** | | **7.77** | **0%** | **5.61** | **1.51** |

- **Racing: no clear winner.** 360° is 0.2 laps up on average, but by seed the difference is
  -0.06, +0.55 and +0.13, and seeds of one layout differ by up to 0.5. The 5 crashes in 288
  drives come from two of the 270° runs.
- **It steers and brakes less smoothly:** about 30% more jerk, on every seed.
- **Not steadier in training:** seed 1 had one evaluation where every drive failed (2.26M),
  and seed 2 kept crashing on 10-30% of its drives after 0.75M.
- **Reversing: no difference.** On the 16 `reverse` families of the `scenarios` branch (3 of
  each, 12 drives a family) 87% of drives ended early with either layout. These policies only
  ever raced forwards, so this shows that seeing behind isn't enough without training on it,
  not that it is useless.
- Being approached from behind wasn't tested: the simulator has no other cars.

270° seeds 1 and 2 are earlier runs of the same recipe (`comfort_seed1`, `comfort_seed2`); the
seed 0 run made for this comparison repeated its earlier twin number for number. The A/B
changes coverage and front density together, so it can't say which of them does what.

**Decision:** 270° stays the default. Use the 360° layout for runs that must reverse or deal
with things behind, and settle the default with an A/B trained on the scenarios.
