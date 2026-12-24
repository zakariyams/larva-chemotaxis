# Fruit-fly odor navigation

Can the smell circuit of a fruit-fly larva help an agent learn to find food? This project compares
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

## The larval connectome

The biological network is the antennal lobe of the fruit-fly larva, the first smell
centre of its brain, mapped synapse by synapse with electron microscopy by
[Berck et al. (2016)](https://doi.org/10.7554/eLife.14859). This project builds on
their wiring diagram.

<img src="docs/images/winding2023-fig1a.jpg" width="420"
     alt="All neurons of the fruit-fly larva's brain, reconstructed from electron microscopy">

The whole larval brain: 3,016 neurons and about 548,000 synapses, mapped by
[Winding et al. (2023)](https://doi.org/10.1126/science.add9330). The smell circuit
this project uses is a small part of it.
*Image: Fig. 1A of the paper's preprint, Winding et al. (2022),
[bioRxiv 2022.11.28.516756](https://doi.org/10.1101/2022.11.28.516756),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (cropped).*

![Synapse counts between the 160 neurons of both larval antennal lobes](docs/images/larva-connectome-matrix.png)

The agent keeps the 140 core neurons and their 3,124 connections. Each receptor
channel drives the smell-receptor neuron with that receptor, and a learned readout
of the projection neurons picks the move:

![The larval smell circuit as the policy network, from receptor channels to the three moves](docs/images/larva-connectome-circuit.png)

Both pictures are drawn from the published tables in `data/raw/berck2016/`
(`python -m experiments.connectome_figures`). The paper's
[figures](https://elifesciences.org/articles/14859/figures) show the
electron-microscopy reconstruction itself.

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

## Data and attribution

The connectivity tables in [`data/raw/berck2016/`](data/raw/berck2016/README.md) are
supplementary files 1 and 2 of Berck ME, Khandelwal A, et al. (2016), *The wiring
diagram of a glomerular olfactory system*, eLife 5:e14859,
<https://doi.org/10.7554/eLife.14859>. © 2016 Berck et al., licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are included
unmodified; [their README](data/raw/berck2016/README.md) describes how they are
processed when loaded. The original authors do not endorse this project. The fruit
and poison odor profiles are synthetic.

The whole-brain picture `docs/images/winding2023-fig1a.jpg` is Fig. 1A of Winding M, Pedigo BD, et al.
(2022), *The connectome of an insect brain*, bioRxiv 2022.11.28.516756,
<https://doi.org/10.1101/2022.11.28.516756>, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); it is cropped to panel A.
The authors do not endorse this project.

## Citing

If you use this code, please cite it with the "Cite this repository" button
([CITATION.cff](CITATION.cff)), and cite Berck et al. (2016) for the connectome data.

## Authors

- Yoseph ([@Yoosseph](https://github.com/Yoosseph))
- Zakariya ([@zakariyams](https://github.com/zakariyams))
- Mohammad ([@mowaab](https://github.com/mowaab))

Built as the final project of a reinforcement learning course (student group YZM).

## License

The code and documentation are released under the [MIT License](LICENSE). The
connectome data in `data/raw/berck2016/` keep their original CC BY 4.0 license.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
