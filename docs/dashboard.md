# Dashboard development and hosting

The dashboard is a separate presentation layer. `environment/`, `agents/`,
`connectome/`, and `rl/` remain the source of simulation and learning behavior.

## How playback works

`dashboard/server.py` creates the existing `FruitEnv` and agent, then records one
held-out episode using their public `reset`, `act`, `step`, and `world_state`
methods. The observation returned by each step is recorded directly: taking an
extra observation could consume a noise draw and change the episode.

The browser renders those frames, so pausing, scrubbing, playback speed, and odor
field visibility cannot affect the agent. The odor halos are illustrative;
receptor readings are the real observations. Bar heights use a logarithmic scale
for visibility, and hover labels show raw concentrations. Antenna totals sum the
raw channels. The informed rule's knowledge of the odor profiles is identified
explicitly in the interface.

Episodes use `rl.evaluation.evaluation_seed(training_seed, episode_index)`.
Baseline arenas use the selected seed for both the environment and odor profiles.
Checkpoints use their saved arena and training seed. Sampled versus most-likely
actions map directly to `TrainedAgent`'s existing `deterministic` option. DQN's
sampled mode retains its saved epsilon-greedy behavior.

Complete replays are serialized and NumPy/Torch global random states are restored
after each computation. This prevents concurrent visitors from interleaving the
random draws of a sampled policy. Up to 64 replay responses are cached in memory
per server process. Restart the service after replacing a checkpoint in place.

## API

The frontend and API share an origin; no CORS configuration is needed.

| GET endpoint                                                        | Response                                                                |
| ------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `/api/catalog`                                                      | Available agents, completed checkpoints, defaults, receptor labels      |
| `/api/replay?agent=informed_rule&seed=100&episode=0`                | Recorded states, observations, actions, rewards, outcome, configuration |
| `/api/replay?agent=ppo_bio&run_id=ID&episode=0&deterministic=false` | The selected model on a held-out episode of its saved training seed     |
| `/api/results`                                                      | The committed final study's `summary.json`                              |
| `/figures/heldout.png`                                              | Original published figure (other report files use the same prefix)      |
| `/docs`                                                             | Generated API documentation                                             |

Seeds must be integers in `[0, 999999]`; episode indices are in `[0, 999]`.
Invalid inputs return 422 and missing completed checkpoints return 404. Only
bundled static assets and committed report files are exposed as file routes.
The dashboard cannot start training, delete runs, or upload/load arbitrary files.

## Checks and screenshots

Install `requirements-dashboard.txt`, then run `python -m pytest`. Dashboard tests
compare recorded trajectories, rewards, and noisy observations with the existing
evaluation protocol, including saved models for all four learned architectures.
When the optional web dependencies are absent, dashboard tests are skipped.

For the browser smoke test, start the dashboard in a separate terminal:

```sh
python -m pip install playwright==1.64.1
python -m playwright install chromium
python tests/dashboard_smoke.py
# Refresh the README images from the actual running interface:
python tests/dashboard_smoke.py --screenshots
```

The smoke test covers playback, scrubbing, seed validation, switching baselines,
episode changes, result filters, errors, and mobile layout. Use `--url` for another
host, or `--browser-path` to use an existing Chromium binary.

## Hosting

Run `python -m dashboard --host 0.0.0.0 --port 8000` on a Python host, or:

```sh
docker build -t fruitfly .
docker run --rm -p 8000:8000 fruitfly
# With locally restored, trusted checkpoints:
docker run --rm -p 8000:8000 -v /absolute/path/to/runs:/app/data/runs:ro fruitfly
```

The container runs as an unprivileged user. Model files are trusted operator
inputs; never accept visitor-supplied checkpoints. No models are bundled in the
image, so a fresh instance provides the baselines and committed study results.
For a public service, configure HTTPS, resource limits, and request limits at the
hosting layer. Each cache miss computes one bounded episode on the CPU. There
is no external CDN or browser-side dependency download.
