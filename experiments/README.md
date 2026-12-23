# Training recipes

Each file holds every setting of one training run.

| Recipe | What it teaches |
|---|---|
| `race.json` | Drive fast and smoothly. |
| `drift.json` | Slide through corners. |
| `all_rounder.json` | Cope with slippery roads and faults. It is told its grip. |
| `feel_the_grip.json` | The same, but it has to feel the grip with its memory. This made the built-in driver adaptive. |
| `any_track.json` | Drive any track, sharp corners included, and keep some room to the walls. About 15 minutes on Kaggle. This made the first quick. |
| `slippery.json` | The same with more practice on slippery roads. This made the built-in driver quick. |
| `drifter.json` | Slide through corners and only there. This made the built-in driver drifter. |
| `obstacles.json` | Drive around obstacles. Not solved yet. |

Train one on Kaggle's free GPUs:

```bash
uv run sdc cloud experiments/race.json --kaggle --wait
```
