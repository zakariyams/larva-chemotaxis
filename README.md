# Fruit-fly odor navigation

Reinforcement-learning agents navigate by smell to find fruit and avoid poison.
The study compares PPO with biological wiring, shuffled wiring, and an MLP;
DQN; and three baselines.

![Dashboard](docs/images/dashboard-simulation.png)

## Run

Python 3.13, from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.venv\Scripts\python.exe -m dashboard
```

Open **http://127.0.0.1:8000**. On macOS/Linux, use `.venv/bin/python`.

Select an agent and saved run, then run, pause, step, or scrub an episode.
The right panel shows held-out scores and receptor inputs. **Results** opens
the study table; **Environment** shows the current settings.

Baselines work immediately. Learned agents need completed checkpoints in
`data/runs/` (not included in Git). Restore a snapshot or train one, then reload:

```powershell
.venv\Scripts\python.exe -m experiments.train --agent ppo_bio --seed 100 --experiment demo
```

The dashboard uses the current Python simulation and agents.
[Study results](data/results/final_r2+tune_connectome_confirm+tune_ppo_mlp_confirm+tune_dqn_mlp_confirm/summary.md)
· [Reproduction commands](docs/reproducing.md)
· [API and hosting](docs/dashboard.md)

![Results table](docs/images/dashboard-results.png)

## Code

`environment/`: arena and odors · `connectome/`: biological graph and policy ·
`agents/`: agent interface · `rl/`: training and evaluation ·
`experiments/`: CLI scripts · `dashboard/`: web UI.

Run checks with `.venv\Scripts\python.exe -m pytest`.

Student group YZM: Mohammad Abbas, Yoseph Naoom, Zakariya Mohamed Shafe.
Connectivity tables: [Berck et al. (2016)](https://doi.org/10.7554/eLife.14859),
CC BY 4.0. Odor profiles are synthetic.
