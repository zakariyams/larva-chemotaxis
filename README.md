# Fruitfly · Navigation Lab

**Does the wiring of a real fly brain help an agent learn to follow a smell?**
A fruit fly navigates a 2D arena using 21 odor receptors on each antenna. We
compare a biological connectome, shuffled wiring, conventional neural networks,
and hand-coded baselines on the same fruit-finding, poison-avoidance task.

![Interactive simulation with the arena, agent controls, and receptor readings](docs/images/dashboard-simulation.png)

## Run the dashboard

Use **Python 3.13**. From the repository root:

```sh
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m dashboard
```

Open **http://127.0.0.1:8000**. No Node.js or frontend build is needed.

- **Simulation:** choose an agent, odor-pair seed, and episode; play, pause,
  advance one step, scrub the timeline, or compare another agent in the same world.
- **Observations:** inspect the actual receptor readings, actions, and rewards.
  Positions are shown to the viewer; agents receive only their normal observations.
- **Results:** compare the published outcomes, default and tuned configurations,
  sampled and most-likely actions, and the original study figures.

The three baselines work immediately. Learned policies need completed checkpoints
under `data/runs/`, which are intentionally excluded from Git. Restore a snapshot
or train a model with the existing CLI, then reload the dashboard:

```sh
python -m experiments.train --agent ppo_bio --seed 100 --experiment demo
```

Checkpoint playback uses that run's saved arena and odor-pair seed. The dashboard
calls the current Python environment and agents; the browser animates their
recorded states. It exposes no training or deletion endpoints.

## Results

![Dashboard results comparing held-out fruit, poison, and timeout rates](docs/images/dashboard-results.png)

The reference PPO-MLP found fruit in **97%** of held-out episodes with sampled
actions. The default biological and shuffled connectomes achieved **85%** and
**87%** respectively. These are means across five seeds, each evaluated on 100
fresh episodes after one million training steps. See the dashboard for variation
across seeds and the tuned conditions; these results do not establish a benefit
from biological wiring.

[Full results and statistics](data/results/final_r2+tune_connectome_confirm+tune_ppo_mlp_confirm+tune_dqn_mlp_confirm/summary.md)
· [Reproduce the experiments](docs/reproducing.md)

## Project map

| Directory      | Purpose                                                            |
| -------------- | ------------------------------------------------------------------ |
| `environment/` | Gymnasium arena, odor model, receptor profiles, rewards            |
| `connectome/`  | Berck 2016 connectivity, graph shuffle, trainable PPO actor        |
| `agents/`      | Common interface, random and rule baselines, trained models        |
| `rl/`          | Model construction, training, held-out evaluation, tuning, storage |
| `experiments/` | Command-line training, tuning, results, and figures                |
| `dashboard/`   | Read-only FastAPI adapter and responsive browser interface         |
| `tests/`       | Core tests and dashboard/evaluation parity checks                  |

## Verify and host

```sh
python -m pytest
# Bind to your host's network interface:
python -m dashboard --host 0.0.0.0 --port 8000
```

Host this as a **Python web service**, with HTTPS handled by your hosting provider
or reverse proxy. A static-only host cannot run the simulation. The included
`Dockerfile` serves the same app on port 8000; optionally mount trusted saved runs
at `/app/data/runs` read-only. [Dashboard API, browser checks, and hosting notes](docs/dashboard.md).

## Credits

Reinforcement Learning Final Project · **Student group YZM**

Mohammad Abbas · Yoseph Naoom · Zakariya Mohamed Shafe

The included [Berck et al. (2016) connectivity tables](https://doi.org/10.7554/eLife.14859)
are licensed **CC BY 4.0**. Odor receptor profiles are synthetic, not measured data.
The `experiments-final` tag identifies the code used to train the study runs.
