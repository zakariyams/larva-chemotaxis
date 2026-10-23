# Dashboard

Run `python -m dashboard` after installing `requirements-dashboard.txt`.
No frontend build is required.

## Behavior

The UI keeps the earlier dashboard's agent sidebar and arena, with essential
playback controls and readouts. Episodes are recorded with the current `FruitEnv`
and agent APIs. Playback speed and scrubbing only change the displayed frame.

The viewer can see positions; agents receive their normal observations.
The original dashboard's colored odor fields are illustrative, not receptor heatmaps.
Odor readings sum the actual receptor inputs at each antenna. Baselines use
odor-pair seed 100; New episode advances the held-out episode index.
Episode seeds come from `rl.evaluation.evaluation_seed`. Checkpoints retain their
saved arena and training seed. The API does not start training or delete runs.

## API

| GET endpoint                                  | Response                            |
| --------------------------------------------- | ----------------------------------- |
| `/api/catalog`                                | Agents and completed checkpoints    |
| `/api/replay?agent=random&seed=100&episode=0` | Episode frames and configuration    |
| `/api/runs/ID`                                | Saved evaluation and training curve |
| `/api/results`                                | Committed study results             |
| `/docs`                                       | API documentation                   |

Seeds: 0–999999. Episode indices: 0–999. Replay requests are serialized and
NumPy/Torch RNG states are restored after each computation. Up to 64 replays are
cached per process; restart after replacing a checkpoint in place.

## Checks and screenshots

```sh
python -m pytest
python -m pip install playwright==1.64.1
python -m playwright install chromium
# With the dashboard running:
python tests/dashboard_smoke.py --screenshots
```

Use `--url` for another host and `--browser-path` for an existing Chromium binary.

## Hosting

Run `python -m dashboard --host 0.0.0.0 --port 8000` on a Python host behind HTTPS,
or build the included Dockerfile:

```sh
docker build -t fruitfly .
docker run --rm -p 8000:8000 fruitfly
```

Mount trusted checkpoints at `/app/data/runs:ro` if needed. Configure request and
resource limits at the hosting layer. Static-only hosting cannot run the Python
simulation.
