# PPO baseline: training and evaluation

This milestone tests whether the existing navigation task is learnable with a
conventional policy. It does not implement or download a biological connectome.
The dashboard keeps training separate from the random-agent arena preview.

## Start from the dashboard

1. Install dependencies: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
   `requirements-lock.txt` records the exact Windows/Python 3.12 validation environment.
2. Build the dashboard: `cd dashboard`, `npm run build` (or `pnpm run build`), `cd ..`.
   `start_dashboard.ps1` warns when the build is older than `dashboard/src`.
3. Run `start_dashboard.ps1` and open `http://127.0.0.1:8000`.

The dashboard is one screen:

- **Left: agent and runs.** Choose Random or PPO · MLP (Bio and Random connectome are
  listed as planned). Each run shows its seed, odor input and a color-coded grade.
  Click a run to load it into the arena and show its details. Hover a run to
  delete it; **Clear all runs** deletes every run and checkpoint.
- **Center: the arena.** Run, step, new episode, speed, and for trained agents
  **Sampled / Most-likely** action selection. Manual left/forward/right buttons sit
  at the right of the telemetry strip. The arena never trains.
- **Right: training and run details.** Enter one or more seeds (`0, 1, 2`) and the
  odor input (**Log odor**, **Raw odor** pre-fix ablation, or **Both** to compare).
  Runs train one after another in one background worker; **Stop all** cancels the
  batch. Training steps and test episodes are under **Advanced**. The selected run
  shows its grade, a learning curve (rolling 50-episode training success against
  the random baseline), held-out results, and under **More** its downloads,
  **Train again** and **Delete**.
- **Environment** (top right) opens the arena settings. Apply & reset rebuilds the
  arena; a loaded run keeps driving it, with a notice when the arena differs from
  its training settings.

Each saved run's settings download is its authoritative immutable configuration.
Closing the tab does not stop training.

### Grades

`rl/grading.py` scores each evaluated run by the share of the reward gap between
the random agent and a perfect instant find that the policy closes:

`skill = (policy mean reward - random mean reward) / (target reward - random mean reward)`

The better of the sampled and most-likely evaluations is used. Mean reward includes
the step penalty, so slow wandering scores lower than direct odor following. The
random baseline depends only on the arena, so it is pooled over every evaluated run
with the same environment settings (seed excluded) and converges as more runs are
evaluated. **Really good** ≥ 0.75, **Good** ≥ 0.30, **Bad** otherwise. A hand-written
odor-following rule scores about 0.87 on the default arena. Fewer than 30 test
episodes is flagged as low confidence.

## Command line

Run a fresh baseline using the default arena:

```powershell
.venv\Scripts\python.exe -m experiments.train_ppo --steps 100000 --seed 42 --evaluation-episodes 50
```

Give related runs an experiment label with `--experiment NAME` (default `scratch`;
dashboard runs are labelled `dashboard`). `experiments.runs` lists runs grouped by
label with their held-out results, relabels runs (`label NAME ID...`) and moves
unwanted runs to `data/archive/` without deleting them (`archive ID...`).

`--set NAME=VALUE` overrides a training setting and `--env NAME=VALUE` an arena
setting (both repeatable). For example, noisy antennas make the task harder than
the noise-free default, which a hand-coded rule already solves:

```powershell
.venv\Scripts\python.exe -m experiments.train_ppo --seed 0 1 2 --experiment mlp_noise002 --env odor_noise_std=0.02
```

The command prints a new artifact directory. `--run-dir` is the internal worker
entry point for an already prepared directory; do not use it on completed runs
because it would overwrite files. To continue an interrupted or stopped run from its
last checkpoint, use the dashboard's **Resume** button or
`.venv\Scripts\python.exe -m experiments.train_ppo --resume --run-dir data\runs\<id>`. Do not run CLI training concurrently with
dashboard training; the dashboard's single-worker guard controls API jobs only.

For inference, instantiate `agents.ppo_agent.PPOAgent`, call `load()` on the saved
`model.zip`, and pass it to `EpisodeRunner` with the saved environment configuration.
Its `observe()` does not update weights. PPO optimization is owned by the training worker.

## Model and learning protocol

- Stable-Baselines3 2.7.1 PPO, CPU, one Torch thread and one environment.
- `MlpPolicy`: separate actor and critic, each with two 64-unit Tanh hidden layers.
- Observation: exactly `[odor_left, odor_right]`. No coordinates, target distance,
  heading, renderer state or dashboard telemetry enters the policy.
- Actions: 0 forward, 1 turn left, 2 turn right. Existing rewards are unchanged.
- Position-debug training is rejected. Odor-disabled runs are allowed and labeled
  as zero-input ablations.
- Sensory stage: the policy applies a fixed, parameter-free `log(clip(odor, floor, 1))`.
  The floor is set once per run from the arena: the larger of the weakest real reading
  (odor at the farthest possible fruit distance, ~1.2e-3 on 10x10) and `odor_noise_std`,
  so noise clipped to zero never becomes an out-of-range spike (`rl.sensory.odor_floor`).
  It is applied to both readings before any layer (`rl/sensory.py`, `rl/sensory_torch.py`).
  The raw left/right difference shrinks exponentially with distance (max 0.012 at
  5 units, 0.001 at 10); in log space it depends only on bearing. The transform
  lives inside the saved policy, so checkpoints, evaluation and `PPOAgent` need
  nothing extra. `sensory_transform="linear"` (CLI `--sensory-transform linear`)
  reproduces the pre-fix raw input as a labelled ablation. Runs created before this
  change have no `sensory_transform` key and used raw input.
- No recurrent memory, running observation normalization, reward normalization,
  shaping, curriculum or pretrained weights.
- Rollout 1,024 steps; batch 64; 10 epochs; learning rate 0.0003; gamma 0.99;
  GAE lambda 0.95; clipping 0.2; entropy coefficient 0.01.
- SB3 defaults additionally include value coefficient 0.5, gradient norm limit
  0.5 and advantage normalization. SB3 handles timeout bootstrapping through the
  Gymnasium terminated/truncated contract and its vector-environment adapter.
- Budgets round up to complete rollouts. A requested 100,000 steps becomes
  100,352 collected steps. The UI displays the effective budget.

`build_model(env, config, policy=..., policy_kwargs=...)` in `rl/ppo_training.py`
is the architecture boundary. A future graph policy can be supplied without
rewriting PPO or changing `FruitEnv`. Recurrent architectures will require explicit
state handling and a compatible algorithm; they cannot silently replace this MLP.

The training seed controls initialization, action sampling and the training
environment RNG. The environment continues its RNG stream across episodes.
The designer seed is retained in the environment snapshot but the separate
training seed takes precedence during training.

## DQN algorithm baseline

PPO trains every architecture, so architecture differences are not confounded
by the algorithm. Agent `dqn_mlp` is the algorithm-level baseline: a value-based,
off-policy method (replay buffer, target network, epsilon-greedy exploration)
against PPO's on-policy stochastic actor-critic. Everything else is shared: the
environment, `[odor_left, odor_right]` observation, log-odor sensory stage,
rewards, training budget, seed protocol and held-out evaluation. The Q-network
has the PPO actor's shape (64x64 Tanh, 3 outputs). All DQN logic is in
`rl/dqn.py` (tests: `tests/test_dqn.py`); its hyperparameters are the `dqn_*`
fields of `TrainingConfig`, so each run manifest stays one flat record.

```powershell
.venv\Scripts\python.exe -m experiments.train_ppo --agent dqn_mlp --steps 100000 --seed 0 --evaluation-episodes 100
```

- Stable-Baselines3 `DQN`: learning rate 0.0001, batch 64, gamma 0.99, train every
  4 steps (1 gradient step), Huber loss, gradient norm limit 10 (SB3 defaults).
- Scaled from SB3's million-step defaults to the ~100k budget: replay buffer
  100,000 (the whole run), learning starts at 1,000 steps, hard target update
  every 1,000 steps, epsilon decays 1.0 -> 0.05 over the first 20% of training.
- Evaluation keys are shared with PPO: `ppo` is the greedy action, `ppo_stochastic`
  is epsilon-greedy at the final epsilon (0.05). A Q-network has no action
  distribution, so "sampled" means something different than for PPO.
- Prediction: in this partially observable task, facing toward and away from the
  fruit give the same readings, so a deterministic greedy policy can loop
  (e.g. into a wall). DQN's greedy success should therefore resemble PPO's
  most-likely success rather than its sampled success.
- Checkpoints also save `replay_buffer.pkl`, so a resumed DQN run keeps its experience.

## Evaluation and interpretation

After training, save the final policy and evaluate it with no weight updates in
two ways: the most-likely action (`ppo`) and actions sampled from the policy
(`ppo_stochastic`, torch generator reseeded with `evaluation_seed + 2` per episode).
Evaluate a uniformly random agent on the same episode seeds. A memoryless policy
cannot tell facing away from facing toward the fruit (L≈R in both cases); with
most-likely actions it can walk into a wall and repeat the same action forever,
so report both numbers. Sampling matches how the policy was trained.
For episode index `i` starting at zero, use:

`evaluation_seed = 1_000_000_000 + training_seed * 1000 + i`

Training seeds are limited to 0–999999 and evaluation to 1–1000 episodes, giving
an explicit evaluation-seed namespace. These integers are not used as training
reset seeds. Evaluation uses a separate environment. The policy never receives
the seed. Random actions use a separate NumPy generator.

A random agent is only a lower bound. The fair "did learning help?" comparison is
a hand-coded odor follower (`agents/odor_follow_agent.py`: steer toward the
stronger antenna, turn when walking forward lost odor). It needs no training, so
it is scored after the fact on each saved run's exact arena and evaluation seeds:

```powershell
.venv\Scripts\python.exe -m experiments.evaluate_baselines --experiment mlp_log
```

On the default noise-free arena the rule reaches the fruit in every episode, in
about 25 steps. A learned policy is only interesting where it beats this rule.

`experiments.results` turns completed runs into the report's tables and figures.
It pools seeds per condition (agent, odor input, `--set` overrides), adds the
random agent and both rules on the same held-out episodes, computes learning
speed (training steps until the rolling success of the last 50 episodes reaches
80%) and exact permutation tests between conditions, and refuses to mix arenas:

```powershell
.venv\Scripts\python.exe -m experiments.results final_r2 ablation_no_norm ablation_raw_odor
```

Output: `data/results/<labels>/` with `summary.md`, `summary.json`,
`learning_curves.png` and `heldout.png`.

## Hyperparameter tuning

Random search (Bergstra & Bengio 2012). The searches are declared in
`rl/tuning.py`: agents, search space, sampler seed, validation seeds and budgets.
Trial 0 is the default configuration; trials 1..N are drawn from the sampler
seed, so the trials are reproducible from the code (`plan` prints them). Every
trial trains on validation seeds 0-2, never the test seeds 100-104. The score is
the held-out sampled fruit rate averaged over seeds; the two connectome agents
are tuned jointly (one configuration for both, scored by their average) so
wiring stays the only difference between them. The best score wins and ties go
to the default. A winner other than the default is retrained on the test seeds
with the final budget.

| Search | Agents | Space | Trials | Seeds, steps |
|---|---|---|---|---|
| `ppo_mlp` | PPO · MLP | learning rate log-uniform 3e-5..3e-3, entropy log-uniform 1e-4..0.1, rollout 256..4096 | 12 + default | 0-2, 300k |
| `dqn_mlp` | DQN · MLP | learning rate log-uniform 3e-5..3e-3, target update 250..5000, exploration fraction 0.05..0.5, final epsilon 0.01..0.1 | 8 + default | 0-2, 300k |
| `connectome` | Bio + Random, jointly | as `ppo_mlp` | 4 + default | 0-1, 1M |

```powershell
.venv\Scripts\python.exe -m experiments.tune plan ppo_mlp
.venv\Scripts\python.exe -m experiments.tune run ppo_mlp --workers 4
.venv\Scripts\python.exe -m experiments.tune select ppo_mlp
.venv\Scripts\python.exe -m experiments.tune confirm ppo_mlp --workers 4
```

`run` and `confirm` reuse any existing run with the same configuration (also one
started by hand), so an interrupted search is simply started again. Rankings are
written to `data/results/tune_<search>/ranking.md`.

Training metrics describe at most the most recent 100 completed training episodes.
The reward sparkline is auto-scaled and is not a held-out learning curve. Full
training episodes are retained in CSV even though the UI shows only the latest 100.

Held-out results include success rate, mean reward, mean episode length, and mean
steps to fruit among successful episodes only. No successful episodes means a null
steps-to-fruit metric, displayed as **No successes**. Reaching the time limit is
not success. Raw per-episode outcomes and seeds are retained in evaluation JSON.

A short smoke run verifies the pipeline, not task learnability. Sparse rewards
and partial observability may prevent this memoryless MLP from learning. A poor
result is valid evidence, not a reason to silently change the environment or reward.
Use multiple training seeds, adequate budgets and uncertainty estimates before
claiming an advantage. Repeatedly tuning against these evaluation results makes
them validation data; reserve a fresh final test set for a scientific comparison.
The current evaluator is an initial baseline, not the full Bio/Random study protocol.

## Artifacts

Every run has a UUID directory under `data/runs/`, ignored by Git:

| File | Contents |
| --- | --- |
| `config.json` | Environment, PPO hyperparameters, architecture and device |
| `status.json` | Phase, collected steps, progress, recent metrics, final summary |
| `versions.json` | Python/platform, library versions, hashes of core training/environment sources |
| `episodes.csv` | Completed training episodes: reward, steps, success, timestep |
| `model.zip` | SB3 policy, value network, optimizer and algorithm state; refreshed every `checkpoint_every` steps and at the end |
| `model.partial.zip` | Transient file while a checkpoint is being written; renamed over `model.zip` |
| `replay_buffer.pkl` | DQN only: replay buffer saved with each checkpoint, for resuming |
| `evaluation.json` | PPO/random aggregate metrics and all episode seeds/outcomes |
| `worker.log` | Dashboard worker stdout/stderr |
| `error.log` | Exception traceback, when a worker fails |
| `STOP` | Cooperative cancellation request |

JSON files and checkpoints are replaced atomically (with retries while Windows
briefly locks a file), so polling never reads half-written documents and a crash
mid-save keeps the previous checkpoint.

### Checkpoints and resuming

`model.zip` is saved at the first rollout end after every `checkpoint_every` steps
(default 250,000; 0 = only at the end) and when learning finishes or is stopped.
`status.json` records `checkpoint_timesteps`. A run that was interrupted (computer
slept, crashed, restarted), stopped, or failed after saving can be resumed:
training reloads the last checkpoint, drops episode rows logged after it, continues
to the planned budget and then runs the normal held-out evaluation. Resumed runs
record `resumed_from` and `resume_count`. After a resume the training environment
uses a new seed derived from (training seed, checkpoint step), so a resumed run is
not bitwise identical to an uninterrupted one; the evaluation seeds are unchanged.
Interrupted runs with a checkpoint can be replayed in the arena up to that point. Library versions and source
hashes support auditability; exact bitwise reproducibility across machines is not promised.
CLI runs do not create `worker.log` because stdout remains in the terminal.

## Connectome agents

Select **PPO · Bio connectome** or **PPO · Random connectome** on the left, then train
exactly like the MLP. Both need the Berck et al. (2016) tables in `data/raw/berck2016/`
(eLife 14859 supplementary files 1 and 2); `python -m experiments.inspect_berck2016`
checks them against the paper.

Only the actor differs between agents. Environment, observations, log-odor sensory
stage, critic (64x64 Tanh MLP), rewards, PPO settings, budgets and evaluation are
identical.

- **Neurons:** the 140 core antennal-lobe neurons of both sides (42 ORNs, 42 uPNs,
  28 mPNs, 28 LNs) and their 3,124 connections. SEZ, descending and neuromodulatory
  neurons are left out.
- **Input (shared rule):** the left log-odor reading drives all 21 left ORNs and the
  right reading all 21 right ORNs, each with a learned gain and bias. With receptor
  channels, channel r of a side drives that side's ORN expressing receptor r.
- **Weights:** only on real connections, initialised to each connection's share of its
  target's synaptic input. Known signs are fixed (Dale's law: ORN/uPN excitatory;
  Broad, Choosy, Keystone, Picky inhibitory); the 30 neurons without a known sign
  (mPNs, Ventral LN) learn theirs.
- **Dynamics:** softplus rate units, 4 settling iterations per environment step, reset
  every step, so no memory, like the MLP.
- **Readout:** the 70 projection neurons, standardized per step (zero mean, unit
  variance across the 70, no learned parameters), feed SB3's linear action layer
  (3 actions). Without this normalization neither graph learned to steer: the PNs
  carry the left/right signal, but overall odor strength (distance), shared by all
  PNs, was 7-16x larger at initialization; after normalization the two are about
  equal. It plays the role of the antennal lobe's divisive gain control of PN
  output (Olsen, Bhandawat & Wilson 2010), sits after the circuit and is identical
  for both graphs. `--set readout_norm=false` is the pre-fix ablation; checkpoints
  saved before the fix load with it off.
- **Random control:** degree-preserving directed edge swaps. Every neuron keeps its
  in-degree, out-degree, outgoing synapse counts and sign; ORN inputs and PN readout
  are the same neurons. The shuffle seed is the training seed, so several seeds give
  several different random graphs.

Parameter counts (actor): connectome 3,352 plus a 213-weight readout; MLP 4,547.

Known limitation: the real circuit keeps 90% of ORN->PN connections on the same side;
the shuffle drops that to about 51%. A Bio > Random result may partly reflect this
left/right separation. A side-preserving shuffle is the natural next control.

## Before/after comparisons

In the dashboard, train seeds `0, 1, 2` with odor input **Both**. From the command line:

```powershell
.venv\Scripts\python.exe -m experiments.compare_sensory --seeds 0 1 2
```

This trains raw-odor and log-odor runs on the same seeds (about 1.5 minutes each),
prints a comparison and writes `data/runtime/sensory_comparison.json`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/training/runs` | Dependency availability and persisted run summaries |
| `POST /api/training/runs` | Queue runs (`seeds`, `sensory_transform` log/linear/both) in one worker |
| `POST /api/training/runs/{id}/stop` | Request checkpoint and cancellation |
| `POST /api/training/runs/{id}/resume` | Continue an interrupted, stopped or failed run from its checkpoint |
| `GET /api/training/runs/{id}/files/{name}` | Download an allowlisted artifact |
| `DELETE /api/training/runs/{id}` | Delete one inactive run and its files |
| `DELETE /api/training/runs` | Delete all runs (refused while one is active) |
| `GET /api/training/runs/{id}/curve` | Rolling training success/reward, downsampled |
| `GET /api/agents` | Agent catalog, including planned connectome agents |
| `POST /api/sessions/{id}/agent` | Drive the arena with `random` or a saved run (`kind`, `run_id`, `deterministic`) |

Starting another API worker while an active run is observed returns 409, including
runs owned by another server. Use one server to avoid simultaneous-start races.
Invalid settings
return 422; missing dependencies return 503. The server remains local-only.

## Validation

```powershell
.venv\Scripts\python.exe -m pytest -q
cd dashboard
pnpm run build
```

Tests exercise actual PPO updates, checkpoint reload and actions, paired evaluation
seeds, cancellation, rejection of position-debug training, API validation,
artifact access, interrupted-run handling and the one-worker constraint.
Existing environment/dashboard tests remain part of the suite.

## References

- [Stable-Baselines3 PPO 2.7.0 API](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html)
- [Project research context](HANDOFF.md)

The next research milestone is a documented Winding 2023 bilateral ORN/LN/PN
subgraph and input/output mapping, followed by biological and degree-preserving
randomized policies. No connectome files are needed for this baseline.
