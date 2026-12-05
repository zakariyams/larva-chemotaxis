<<<<<<< HEAD
# fruit_fly: does a real fly brain help an RL agent?

A simulated fly has to find a piece of fruit by smell, using only two odor sensors
and no memory. We train it with reinforcement learning (PPO) and compare three
"brains" for its policy:

| Agent | Policy network |
| --- | --- |
| **MLP** | A conventional 64×64 neural network (the baseline) |
| **Bio connectome** | The real wiring of the *Drosophila* larva's smell circuit: 140 identified neurons and 3,124 connections from electron microscopy ([Berck et al. 2016](https://doi.org/10.7554/eLife.14859)) |
| **Random connectome** | The same neurons, connection counts and signs, randomly rewired (the control) |
=======
## Reinforcement Learning Final Project

Student group YZM

Group members:
- Mohammad Abbas
- Yoseph Naoom
- Zakariya Mohamed Shafe

# Fruit-fly odor navigation with a connectome-constrained RL agent

Does the wiring of a real fly brain help a reinforcement-learning agent? A
memoryless fly in a 2D arena must find a fruit and avoid a poison using only
smell: 21 receptor channels on each side of its head. We compare a PPO agent
whose actor is the larval *Drosophila* antennal-lobe circuit (Berck et al. 2016)
with the same circuit randomly rewired, a conventional MLP, and DQN, plus a random
agent and two hand-coded rules as baselines.

| Agent | Algorithm | Policy network |
|---|---|---|
| PPO-MLP (reference) | PPO | 64x64 MLP |
| PPO-Bio | PPO | connectome actor, biological wiring |
| PPO-Random | PPO | connectome actor, degree-preserving shuffled wiring |
| DQN-MLP | DQN | 64x64 MLP |
| Random agent, odor rule, informed rule | none | hand-coded baselines |

The final results are in
[`data/results/final_r2+tune_connectome_confirm+tune_ppo_mlp_confirm+tune_dqn_mlp_confirm/summary.md`](data/results/final_r2+tune_connectome_confirm+tune_ppo_mlp_confirm+tune_dqn_mlp_confirm/summary.md),
with figures next to it and in [`data/results/figures/`](data/results/figures/).

## Code structure

```
environment/   the POMDP (report section 3)
  config.py        FruitEnvConfig: arena, actions, odor model, rewards (defaults = the task in the report)
  fruit_env.py     FruitEnv (Gymnasium): hidden state, reset, step dynamics, rewards, termination
  odor.py          odor concentration and the 2 x 21 receptor-channel observation
  receptors.py     synthetic receptor response profiles of the fruit and the poison odor
connectome/    the biological network (report section 4.3)
  berck2016.py     reads the published larval antennal-lobe connectivity tables
  graph.py         the 140-neuron graph used as actor; ORN inputs and projection-neuron readout
  randomize.py     degree-preserving shuffle of that graph (the random-wiring control)
  policy.py        ConnectomeNet / ConnectomePolicy: the circuit as a trainable PPO actor
agents/        every agent behind one interface (BaseAgent: reset, act)
  random_agent.py, rule_agents.py (odor rule, informed rule), trained_agent.py (a trained model)
rl/            learning
  config.py        TrainingConfig (all hyperparameters) and the agent IDs
  models.py        builds and loads the PPO / DQN model of each agent
  sensory.py       fixed log-odor input stage shared by all networks (+ sensory_torch.py)
  training.py      train_run: training, checkpoints, logging, then held-out evaluation
  evaluation.py    the held-out test protocol, identical for every agent
  tuning.py        random-search spaces, sampler seeds and ranking (report section 5.4)
  storage.py       run directories under data/runs/ and their files
experiments/   command-line scripts
  train.py         train agents
  tune.py          hyperparameter search: plan, run, select, confirm
  results.py       report tables, learning curves and held-out figure
  figures.py       trajectory figure and tuning figure
  runs.py          list saved runs; zip experiments as a snapshot
tests/         pytest suite
data/raw/berck2016/   connectivity tables (eLife 14859 supplementary files 1 and 2, CC BY 4.0)
data/results/         tables, rankings and figures of the report
```

Where the problem formulation lives in the code:

| Report | Code |
|---|---|
| State, initial-state distribution | `EnvironmentState`, `FruitEnv.reset` in `environment/fruit_env.py` |
| Observation (eq. 3-5) | `OdorField.read` in `environment/odor.py`, `odor_profiles` in `environment/receptors.py` |
| Actions and dynamics (eq. 6-7) | `FruitEnv.step` |
| Reward (eq. 8) | `FruitEnv.step`; values in `FruitEnvConfig` |
| Log-odor input stage | `rl/sensory.py` |
| Hyperparameters (defaults) | `TrainingConfig` in `rl/config.py` |
| Tuning search spaces | `SEARCHES` in `rl/tuning.py` |
| Evaluation protocol | `rl/evaluation.py` |
>>>>>>> 3b5d78364169291ffb520dd16b020dd1963d8864

![A textbook network next to the larval smell circuit](networks_explained.png)

<<<<<<< HEAD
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
=======
Python 3.13 on Windows was used for every run (`requirements-lock.txt` lists the
exact versions; `requirements.txt` the direct dependencies).
>>>>>>> 3b5d78364169291ffb520dd16b020dd1963d8864

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest                     # about 20 seconds; includes checks of the connectome tables
```

<<<<<<< HEAD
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
=======
The connectivity tables are included in `data/raw/berck2016/`. They are
supplementary files 1 and 2 of Berck, Khandelwal et al., "The wiring diagram of
a glomerular olfactory system", eLife 5:e14859 (2016),
https://doi.org/10.7554/eLife.14859, licensed CC BY 4.0.

## Reproducing the results

Every command below is run from the repository root. Each training run gets a
directory under `data/runs/<id>/` (config, training log, model, evaluation; see
`rl/storage.py`). Runs are single-threaded on the CPU, so several commands can
run in parallel in separate terminals.

**1. Final runs** (Table 2, default hyperparameters): 4 agents x 5 test seeds,
1,000,000 steps each, evaluated on 100 held-out episodes per seed.

```powershell
python -m experiments.train --agent ppo_mlp          --seed 100 101 102 103 104 --experiment final_r2
python -m experiments.train --agent ppo_bio          --seed 100 101 102 103 104 --experiment final_r2
python -m experiments.train --agent ppo_random_graph --seed 100 101 102 103 104 --experiment final_r2
python -m experiments.train --agent dqn_mlp          --seed 100 101 102 103 104 --experiment final_r2
```

**2. Hyperparameter tuning** (Table 4): random search on the validation seeds,
then the winning configuration retrained on the test seeds. The trials are drawn
from fixed sampler seeds in `rl/tuning.py`; `plan` prints them.

```powershell
python -m experiments.tune plan ppo_mlp
python -m experiments.tune run ppo_mlp --workers 4       # train all trials
python -m experiments.tune select ppo_mlp                # rank -> data/results/tune_ppo_mlp/
python -m experiments.tune confirm ppo_mlp --workers 4   # winner on test seeds -> tune_ppo_mlp_confirm
```

The same four commands with `dqn_mlp` and `connectome` (Bio and Random tuned
together) complete the search. `run` and `confirm` reuse runs that already exist,
so an interrupted search is continued by running the command again.

**3. Tables and figures** (Tables 2-3 and Figures 1-3; nothing is trained):

```powershell
python -m experiments.results final_r2 tune_connectome_confirm tune_ppo_mlp_confirm tune_dqn_mlp_confirm
python -m experiments.figures tuning
python -m experiments.figures trajectories --experiment final_r2 --seed 100
```

The trained runs are not stored in git (64 MB without the DQN replay buffers;
26 MB zipped). This packs all of them, tuning runs included, into a zip in
`data/snapshots/`. Unzip its `runs/` folder into `data/runs/` to restore them:

```powershell
python -m experiments.runs snapshot final_r2 tune_ppo_mlp tune_dqn_mlp tune_connectome tune_ppo_mlp_confirm tune_dqn_mlp_confirm tune_connectome_confirm
```

### Seeds and reproducibility

- Test seeds 100-104 are used for the final and confirmation runs, and
  validation seeds 0-2 for tuning (0-1 for the connectome search).
- The training seed fixes the network initialization, the action sampling, the
  training arena's episode sequence, the fruit/poison odor pair and, for
  PPO-Random, the shuffled graph.
- Held-out episode `i` of training seed `s` is reset with seed
  `1_000_000_000 + 1000 * s + i`, a range that training never uses. All agents of
  a seed, including the random agent and the rules, play exactly these episodes.
- With the same library versions on the same machine, rerunning a configuration
  gives bitwise-identical training logs and evaluations. Other platforms or
  library versions may give slightly different numbers.
- The git tag `experiments-final` marks the code exactly as it was when the runs
  were trained. The code has been reorganized since then without changing how
  agents are trained or evaluated.
>>>>>>> 3b5d78364169291ffb520dd16b020dd1963d8864
