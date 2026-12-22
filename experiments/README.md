# Training recipes

Each file holds every setting of one training run.

| Recipe | What it teaches |
|---|---|
| `race.json` | Drive fast and smoothly. |
| `drift.json` | Slide through corners. |
| `all_rounder.json` | Cope with slippery roads and faults. It is told its grip. |
| `feel_the_grip.json` | The same, but it has to feel the grip with its memory. This made the built-in driver adaptive. |
| `obstacles.json` | Drive around obstacles. Not solved yet. |

Train one on Kaggle's free GPUs:

```bash
uv run sdc cloud experiments/race.json --kaggle --wait
```
