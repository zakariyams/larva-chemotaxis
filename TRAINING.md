# PPO baseline: training and evaluation

This milestone tests whether the existing navigation task is learnable with a
conventional policy. It does not implement or download a biological connectome.
The dashboard keeps training separate from the random-agent arena preview.

## Start from the dashboard

1. Install dependencies in the project virtual environment:
   `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
   `requirements-lock.txt` records the exact Windows/Python 3.12 validation environment.
2. Build the dashboard with `cd dashboard` then `pnpm run build`.
3. Return to the project root and run `start_dashboard.ps1`.
4. In the environment designer, choose **Bilateral odor**, inspect the settings,
   and select **Apply & reset**. Draft edits block new training until applied.
5. In **Train & evaluate**, choose training steps, training seed, and evaluation
   episodes. Select **Start training**.
6. Follow **Starting worker → Training PPO → Evaluating saved policy → Completed**.
   Errors appear explicitly and are saved. Closing the tab does not stop training.
7. Use **Saved runs** to revisit a run and download its configuration, metrics,
   episode CSV, checkpoint and evaluation JSON.

The environment shown above the training controls describes the next run.
Each saved run's **Run settings** download is its authoritative immutable configuration.
Editing the designer after starting a run does not change that run.
The arena below still uses a random agent; its Run/Pause controls do not train PPO
or pause a training worker. The initial UI does not replay trained checkpoints.

**Stop run** requests cooperative cancellation. The worker saves its last trained
policy and marks the run Stopped. A partial rollout may have been collected without
being used for a PPO update. Evaluation is not reported as completed on cancellation.
Stopping during an optimizer update or evaluation episode can take a short time.
There is no pause/resume-training workflow in this milestone.

Run one dashboard server per project for normal use. Status/history requests are
strictly read-only: another server or browser tab cannot create a stop request by
observing a run. Workers publish their PID before importing the training libraries.
A live worker remains observable after its owner server restarts. If the process
has exited without writing a terminal state, the API displays Interrupted without
rewriting the saved status or touching STOP. Only the explicit Stop endpoint creates
a stop request. Inspect `worker.log` if a process exits unexpectedly.
Completed artifacts survive server restarts.

## Command line

Run a fresh baseline using the default arena:

```powershell
.venv\Scripts\python.exe -m experiments.train_ppo --steps 100000 --seed 42 --evaluation-episodes 50
```

The command prints a new artifact directory. `--run-dir` is the internal worker
entry point for an already prepared directory; do not use it to resume completed
runs because it would overwrite files. Do not run CLI training concurrently with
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
- No recurrent memory, observation normalization, reward normalization, shaping,
  curriculum or pretrained weights.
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

## Evaluation and interpretation

After training, save the final policy and evaluate deterministic PPO actions with
no weight updates. Evaluate a uniformly random agent on the same episode seeds.
For episode index `i` starting at zero, use:

`evaluation_seed = 1_000_000_000 + training_seed * 1000 + i`

Training seeds are limited to 0–999999 and evaluation to 1–1000 episodes, giving
an explicit evaluation-seed namespace. These integers are not used as training
reset seeds. Evaluation uses a separate environment. The policy never receives
the seed. Random actions use a separate NumPy generator.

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
| `model.zip` | SB3 policy, value network, optimizer and saved algorithm state |
| `evaluation.json` | PPO/random aggregate metrics and all episode seeds/outcomes |
| `worker.log` | Dashboard worker stdout/stderr |
| `error.log` | Exception traceback, when a worker fails |
| `STOP` | Cooperative cancellation request |

JSON files are replaced atomically so polling cannot read half-written documents.
Checkpoint is saved after learning returns, including a cooperative stop; there
are no periodic crash-recovery checkpoints. A hard process kill before saving may
lose the model while preserving completed episode rows. Library versions and source
hashes support auditability; exact bitwise reproducibility across machines is not promised.
CLI runs do not create `worker.log` because stdout remains in the terminal.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/training/runs` | Dependency availability and persisted run summaries |
| `POST /api/training/runs` | Start an isolated worker with an immutable config |
| `POST /api/training/runs/{id}/stop` | Request checkpoint and cancellation |
| `GET /api/training/runs/{id}/files/{name}` | Download an allowlisted artifact |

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
