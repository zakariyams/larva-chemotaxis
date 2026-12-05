# fruit_fly: does a real fly brain help an RL agent?

A simulated fly has to find a piece of fruit by smell, using only two odor sensors
and no memory. We train it with reinforcement learning (PPO) and compare three
"brains" for its policy:

| Agent | Policy network |
| --- | --- |
| **MLP** | A conventional 64×64 neural network (the baseline) |
| **Bio connectome** | The real wiring of the *Drosophila* larva's smell circuit: 140 identified neurons and 3,124 connections from electron microscopy ([Berck et al. 2016](https://doi.org/10.7554/eLife.14859)) |
| **Random connectome** | The same neurons, connection counts and signs, randomly rewired (the control) |

![A textbook network next to the larval smell circuit](networks_explained.png)

The repository contains the Gymnasium environment, the three PPO agents, a random
baseline, held-out evaluation, and a local browser dashboard for designing the arena,
training agents and replaying them.

**Status:** research prototype, last updated September 2026. The full write-up with
methods, numbers and caveats is in [explanation.md](explanation.md); the training and
evaluation protocol is in [TRAINING.md](TRAINING.md).

## Results so far

All numbers are on held-out episodes (layouts never seen in training) unless noted.

- **The task is learnable without memory once odor is read on a log scale.** With a
  fixed `log(odor)` input stage, the MLP reaches 100% success with sampled actions
  (75–88% with most-likely actions) on 3 of 3 seeds within 100k steps. A random agent
  succeeds in 4–9% of the same episodes. With raw odor input the same network was
  unreliable (one seed stayed at random level, two reached 80–90% sampled success)
  and took about twice as long to learn.
- **At the same 100k-step budget, neither connectome agent learned to steer**
  (seed 0: 4% most-likely / 15–20% sampled). Both settled on a blind spiral: the
  left/right signal at their projection neurons was about 20× weaker than in the
  MLP's hidden layer.
- **With much more training, the fly circuit does learn.** In one long Bio run
  (seed 0, planned for 10M steps, stopped at 9M; training-time numbers) it started
  steering around 1.3M steps and plateaued at 72–76% success, reaching 80% roughly
  25–40× later than the MLP.
- **Bio vs Random is still open.** The random control has not been trained at long
  budgets yet, and the shuffle loses the real circuit's left/right separation
  (90% of sensor-to-output connections stay on the same side; about 51% after
  shuffling), which a fair comparison has to account for.

An extended version of this project, made for the course (a fruit-and-poison task with
21 receptor channels per side, a DQN baseline, hyperparameter search and 5-seed
held-out comparisons), is in [zakariyams/rl_project](https://github.com/zakariyams/rl_project).

## Quick start

**Requirements:** Python 3.11–3.14 and, only for the browser dashboard, Node.js 20 or
newer with pnpm (npm also works). Training runs on the CPU; no GPU is needed.

### Install

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux, the default PyTorch package pulls in several GB of CUDA libraries. To get
the much smaller CPU-only build, run this before installing the requirements:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On Python 3.14, `pygame-ce` (a drop-in replacement with the same `import pygame`) is
installed instead of `pygame`, which has no Python 3.14 build yet.
`requirements-lock.txt` lists the exact package versions of the original Windows /
Python 3.12 validation environment.

### Check that everything works

```bash
python -m pytest -q                        # 47 tests, including short real PPO training runs
python -m experiments.inspect_berck2016    # checks the connectome data against the paper
```

### Watch a random fly

```bash
python -m experiments.run_random_agent              # Pygame window
python -m experiments.run_random_agent --no-render  # headless
```

In the window, `H` toggles the odor heatmap, `S` the sensor markers, `G` the grid and
`Esc` closes it. These visual aids never enter the agent's observation.

![The arena renderer](artifacts/renderer_preview.png)

### Train from the command line

```bash
python -m experiments.train_ppo --agent ppo_mlp --seed 0 --steps 100000
python -m experiments.train_ppo --agent ppo_bio --seed 0 --steps 100000
python -m experiments.train_ppo --agent ppo_random_graph --seed 0 --steps 100000
python -m experiments.compare_sensory --seeds 0 1 2    # raw vs log odor input, MLP
```

Each run is saved under `data/runs/<id>/` (configuration, training log, checkpoints,
held-out evaluation). That folder is git-ignored.

### Browser dashboard

Build the dashboard once, then start the local server:

```bash
cd dashboard
pnpm install
pnpm run build
cd ..
python dashboard_api.py
```

On Windows you can also run `.\start_dashboard.ps1`, which warns when the build is
older than the source. Open <http://127.0.0.1:8000>. The dashboard lets you:

- edit the arena (size, episode length, odor decay and noise, sensor spacing, rewards)
  and compare difficulty presets
- run, pause or step the random agent or any trained run, with sampled or
  most-likely actions
- train one or several seeds in a background worker, follow a live learning curve
  against the random baseline, stop, resume and download runs

The server only listens on 127.0.0.1 and keeps arena sessions in memory.

## How it works

- **Environment** (`environment/`, `config.py`): a 10 × 10 arena. Odor falls off as
  `exp(-0.5 · distance)`. The fly observes exactly `[odor_left, odor_right]` from two
  sensors beside its head; no position, heading or distance. Actions: forward,
  turn left 15°, turn right 15°. Reward +1 at the fruit, −0.01 per step, at most 200
  steps.
- **Sensory stage** (`rl/sensory.py`): every agent receives `log(clip(odor, 1e-6, 1))`,
  a fixed, parameter-free transform, roughly like olfactory receptor neurons.
- **Training** (`rl/ppo_training.py`): Stable-Baselines3 PPO with identical settings
  for all agents; only the actor network differs. The critic is the same small MLP
  for every agent.
- **Connectome agents** (`connectome/`): weights exist only on real connections and
  start at each connection's share of its target's input. Known excitatory/inhibitory
  signs cannot flip (Dale's law). Activity settles for 4 steps through the circuit and
  resets every environment step, so these agents have no memory either. The 70
  projection neurons feed the action layer. The random control uses degree-preserving
  edge swaps (Maslov & Sneppen 2002); each training seed gives a different shuffle.

![From the published spreadsheet to the trainable network](connectome_pipeline.png)

## Repository layout

| Path | Contents |
| --- | --- |
| `environment/`, `config.py` | Gymnasium environment, odor model, Pygame renderer, all defaults |
| `agents/` | Agent interface, random agent, trained-PPO wrapper, agent catalog |
| `rl/` | Episode runner, PPO training and evaluation, sensory stage, grading, run storage |
| `connectome/` | Berck 2016 loader, connectome graph, random rewiring, connectome policy |
| `experiments/` | Command-line scripts (training, comparisons, data check, random demo) |
| `dashboard/`, `dashboard_api.py`, `training_api.py` | React/TypeScript dashboard and its local FastAPI server |
| `data/raw/berck2016/` | The connectome data (see below) |
| `tests/` | pytest suite |

## Data and attribution

The connectome data in [`data/raw/berck2016/`](data/raw/berck2016/README.md) are
supplementary files 1 and 2 of Berck ME, Khandelwal A, et al. (2016), *The wiring
diagram of a glomerular olfactory system*, eLife 5:e14859,
<https://doi.org/10.7554/eLife.14859>. © 2016 Berck et al., licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are included
unmodified; the processing applied when loading them (merging compartments, joining
both lobes, selecting 140 core neurons, adding signs, scaling weights) is described in
[explanation.md](explanation.md). The original authors do not endorse this project.

## Citing

If you use this code, please cite it with the "Cite this repository" button
([CITATION.cff](CITATION.cff)), and cite Berck et al. (2016) for the connectome data.

## Authors

- Yoseph ([@Yoosseph](https://github.com/Yoosseph))
- Zakariya ([@zakariyams](https://github.com/zakariyams))
- Mohammad

Built as a reinforcement learning course project.

## License

The code and documentation are released under the [MIT License](LICENSE). The
connectome data in `data/raw/berck2016/` keep their original CC BY 4.0 license.
