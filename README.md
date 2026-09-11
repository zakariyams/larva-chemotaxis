# Drosophila Connectome RL Environment

This repository compares conventional policies with future biological and randomized
Drosophila connectome topologies. It includes the navigation environment, a random
preview agent, and a trainable PPO/MLP baseline with a dashboard, persisted runs and
held-out evaluation. Connectome processing is not implemented yet.

See [TRAINING.md](TRAINING.md) for the dashboard workflow, exact PPO configuration,
evaluation protocol, artifact descriptions, API and known limitations.

## Setup

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Run the interactive random-agent demo (Pygame window):

```powershell
python -m experiments.run_random_agent
```

The live research dashboard shows the odor field, fly trajectory, bilateral sensors,
heading, target range, and episode progress. While it is open, use `H` to toggle the
odor heatmap, `S` to toggle sensor markers, `G` to toggle the arena grid, and `Esc`
to close the visualization. Dashboard telemetry is human-only and never enters the
agent observation.

Run without a window, which is useful on CI or remote machines:

```powershell
python -m experiments.run_random_agent --no-render
```

Run the automated tests:

```powershell
python -m pytest
```

## Browser dashboard

The React/TypeScript control deck edits environment difficulty and drives the
authoritative Python `FruitEnv` through a local REST API. It provides:

- live arena, odor field, trajectory, sensor, reward, and episode telemetry
- editable arena width/height, episode budget, target radius, stride, and turn angle
- editable odor decay, measurement noise, sensor spacing, rewards, observation mode, and seed
- baseline through severe challenge presets with a comparative difficulty estimate
- run, pause, single-step, reset, and manual forward/left/right controls
- responsive desktop and mobile layouts
- PPO training with progress, cooperative stop, saved run history and artifact downloads
- separate held-out PPO/random evaluation on paired episode seeds
- an agent picker that replays any saved PPO run in the arena (sampled or most-likely actions)

Install and build it once:

```powershell
cd dashboard
pnpm install
pnpm run build
cd ..
```

Then start the integrated dashboard and Python API:

```powershell
.\start_dashboard.ps1
```

Open `http://127.0.0.1:8000`. Browser sessions are intentionally local and
in-memory; restarting the server clears them.

## Architecture

- `environment/` owns world dynamics, odor sensing, observation construction, and rendering.
- `agents/` defines the interchangeable agent contract and the validation-only random agent.
- `rl/` owns the interaction loop between an environment and an agent.
- `connectome/` contains intentionally unimplemented extension points.
- `experiments/` contains executable research/validation scripts.
- `dashboard/` is the React/TypeScript environment designer and live monitor.
- `dashboard_api.py` exposes controlled environment sessions to that dashboard.
- `config.py` centralizes all environment defaults.

`FruitEnv` stores full world state internally. Position observations expose a normalized
debug view, while odor observations contain only the two sensor readings. Target
coordinates and distance are also excluded from the Gymnasium `info` dictionary to
reduce the chance that a future odor-guided agent consumes privileged information.

`PPOAgent` adapts saved policies to `BaseAgent`; training runs through Stable-Baselines3
in an isolated worker. `rl/ppo_training.py:build_model` accepts the policy architecture.
Biological and randomized connectome graphs will later supply custom policies.
