# Fruit-fly odor navigation

Can fruit-fly brain wiring help an agent learn to find food? This project compares
PPO with biological wiring, shuffled wiring, and a standard neural network (MLP),
plus DQN and three simple baselines.

![Live simulation dashboard](docs/images/dashboard-simulation.png)

## How it works

- A fly searches a 10 x 10 arena containing fruit and poison.
- Two antennae each read 21 smell channels. The agent cannot see positions.
- Each step moves forward or turns left or right. Rewards: fruit **+1**, poison
  **-5**, otherwise **-0.01**. Episodes end at either source or after 200 steps.
- Learned agents improve through reward. The biological network uses the larval
  smell circuit; the shuffled network changes its connections for comparison.
- Baselines choose randomly, follow the strongest smell, or follow fruit using
  known odor profiles (the informed rule).

## Run

Python 3.13, from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.venv\Scripts\python.exe -m dashboard
```

Open **http://127.0.0.1:8000**. Choose an agent, press **Run**, or step through
an episode. **New episode** changes the starting layout; the slider replays it.
On macOS/Linux, use `.venv/bin/python`.

Baselines work immediately. Learned agents need checkpoints in `data/runs/`
(not included). Train one, then reload the dashboard:

```powershell
.venv\Scripts\python.exe -m experiments.train --agent ppo_bio --seed 100 --experiment demo
```

## Simulations

![Baseline paths on the same starting layout](docs/images/simulation-comparison.png)

Across 30 matched episodes per agent (seed 100), fruit was reached **4/30** times
by Random, **23/30** by Odor rule, and **30/30** by Informed rule.
The picture shows episode 0. These are baseline demos, not retrained study results.
With the server running, reproduce them with
`.venv\Scripts\python.exe -m experiments.readme_demo`.

The full study found **97%** average fruit success for default PPO-MLP;
biological wiring showed no clear advantage over shuffled wiring.
[Results](data/results/final_r2+tune_connectome_confirm+tune_ppo_mlp_confirm+tune_dqn_mlp_confirm/summary.md)
| [Reproduce training](docs/reproducing.md) | [Dashboard/API](docs/dashboard.md)

Code: `environment/` simulates smells and movement; `connectome/` builds the
biological network; `agents/` chooses actions; `rl/` and `experiments/` train and
evaluate; `dashboard/` displays episodes. Tests: `.venv\Scripts\python.exe -m pytest`.

Student group YZM: Mohammad Abbas, Yoseph Naoom, Zakariya Mohamed Shafe.
Connectivity: [Berck et al. (2016)](https://doi.org/10.7554/eLife.14859), CC BY 4.0.
Odor profiles are synthetic.
