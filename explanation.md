# Fruit-fly navigation with reinforcement learning — what we did and what we found

*Status as of 12 September 2026. All numbers below come from saved runs in `data/runs/` unless marked otherwise (those run folders stay on the training machine and are not part of the repository).*

---

## 1. The question

**Does the wiring of a real fly brain help an artificial agent learn?**

We train agents with reinforcement learning (RL) to find a piece of fruit by smell, and compare three kinds of "brain":

| Agent | Decision network |
|---|---|
| **MLP** | An ordinary neural network (2 hidden layers of 64 units) — the conventional baseline |
| **Bio connectome** | The real wiring of the fruit-fly larva's smell circuit, taken from electron-microscopy data |
| **Random connectome** | The same neurons and the same number of connections per neuron, but shuffled — the control |

![Textbook network versus the larval smell circuit](networks_explained.png)

*Left: a textbook network — neat layers, every unit connected to every unit in the next layer. Right: the real larval smell circuit we train — each dot is an identified neuron, each line a connection seen under the electron microscope (blue excites, red inhibits, grey sign unknown). Both are trained the same way: reinforcement learning adjusts the strength of the existing connections. In the fly circuit no connection can be added and signs cannot flip.*

If the Bio network learns better or faster than the shuffled one, the *specific* wiring that evolution produced carries useful structure. If not, that is a result too.

---

## 2. The task (environment)

A 2D arena (default 10 × 10 units). Each episode, the fruit and the fly are placed at random.

- **The fly can only smell.** It has two odor sensors, 0.15 units to the left and right of its head. The observation is exactly two numbers: `[odor_left, odor_right]`. No position, no heading, no distance.
- **Odor** falls off with distance: `concentration = exp(−0.5 × distance)`.
- **Actions:** move forward 0.25 units, turn left 15°, or turn right 15°.
- **Reward:** +1 for reaching the fruit (within 0.5 units), −0.01 per step. Episodes end at the fruit or after 200 steps.
- The fly has **no memory**: it decides from the current two readings only.

Everything is seeded and reproducible (two runs with the same seed gave identical results).

---

## 3. Training and evaluation setup

- **Algorithm:** PPO (Proximal Policy Optimization, Stable-Baselines3 2.7.1, CPU). Rollout 1,024 steps, batch 64, 10 epochs, learning rate 3·10⁻⁴, γ = 0.99, GAE λ = 0.95, clip 0.2, entropy 0.01. **Identical for all agents; nothing was tuned per agent.**
- **Budget:** 100,352 steps per run (~500 episodes, about 1–2 minutes on a laptop CPU).
- **Held-out test:** after training, each policy plays 100 fresh episodes whose layouts were never used in training (a separate seed range). A random agent plays the *same* 100 layouts for comparison.
- **Two ways to test a trained policy:**
  - *Most-likely action* — always take the action the network rates highest.
  - *Sampled* — pick actions according to the network's probabilities, the way it behaves during training.
- **Grade** (shown as Bad / Good / Really good): the share of the reward gap between random play and a perfect instant find that the agent closes:

  `skill = (agent reward − random reward) / (target reward − random reward)`

  Random is pooled over every evaluated run in the same arena, so it converges as more runs are added. Really good ≥ 0.75, Good ≥ 0.30. For reference, a hand-written odor-following rule scores about 0.87.

---

## 4. Part 1 — the baseline was no better than random, and why

### The symptom

The first 100k-step MLP run scored **6% success on held-out episodes — exactly the same as the random agent (6%)**.

### Diagnosis

1. **What the trained network actually did.** Reading its saved weights showed that with most-likely actions it chose **"forward" 100% of the time** — it walked straight into a wall. Its only successes were episodes that started on top of the fruit. With sampled actions it circled left (60% forward, 38% left, 2% right) and ignored which side smelled stronger: a blind search.

2. **The task is solvable without memory.** A hand-written rule using only the two readings — *turn toward the stronger side if |log L − log R| > 0.02, otherwise go forward* — reaches the fruit in **97.6%** of episodes. (A naive "turn toward stronger" rule fails, 0–2%, because 15° turns never line up exactly and the fly wobbles in place; it needs a small dead-zone.)

3. **Root cause: the useful signal was vanishingly small.** The left/right difference in raw odor shrinks exponentially with distance:

   | Distance to fruit | Max left − right difference (raw) | Max difference in log(odor) |
   |---|---|---|
   | 1 | 0.091 | 0.15 |
   | 5 | 0.012 | 0.15 |
   | 10 | 0.001 | 0.15 |

   In log space the difference depends only on the direction to the fruit, not on distance. The raw network rarely discovers the "compare relative to concentration" computation within 100k steps.

4. **A second, smaller problem: most-likely evaluation undercounts.** Facing directly *away* from the fruit gives equal readings, just like facing toward it. A memoryless fly then walks forward into a wall; its position is clamped, the readings stop changing, and with most-likely actions it repeats "forward" forever. Sampling breaks the loop.

### Testing fixes (before touching the code)

PyTorch was not available in the environment used for this diagnosis, so PPO was re-implemented in NumPy with the same settings and its gradients were checked numerically (error 1.3·10⁻⁷). That one-off script is not part of this repository; the fix was then confirmed with the real training code (see below). Success on 200 held-out episodes per seed, 100k steps:

| Input to the network | Seeds | Most-likely (mean) | Sampled (mean) |
|---|---|---|---|
| Raw odor (original) | 6 | 12% (range 0–41%) | 41% (range 10–93%) |
| Raw + running normalization | 6 | 76% | 100% |
| log(odor) + normalization | 6 | 86% | 100% |
| **log(odor), no normalization** | 3 | 86% | 100% |

### The fix

- **A fixed log "sensory stage"**: `log(clip(odor, 10⁻⁶, 1))` applied to both readings before any network. It has no parameters, lives inside the saved model, and is **shared by every agent** (MLP, Bio, Random). Biologically it mirrors the roughly logarithmic way olfactory receptor neurons encode concentration. Raw input remains available as a labelled ablation.
- **Evaluation now reports both** most-likely and sampled success.

### Confirmed with the real training code (Stable-Baselines3)

100k steps, 100 held-out episodes per policy. "Steps to 80%" = training steps until the rolling 50-episode training success first reached 80%.

| Input | Seed | Most-likely | Sampled | Random | Steps to fruit (sampled) | Steps to 80% | Grade |
|---|---|---|---|---|---|---|---|
| Raw | 42 | 6% | — | 6% | — | never | Bad |
| Raw | 0 | 37% | 90% | 4% | 58 | 84k | Good |
| Raw | 1 | 19% | 80% | 5% | 91 | 82k | Good |
| **Log** | 0 | **88%** | **100%** | 4% | 33 | **39k** | Really good |
| **Log** | 1 | **75%** | **100%** | 5% | 36 | **68k** | Really good |
| **Log** | 2 | **83%** | **100%** | 9% | 30 | **53k** | Really good |

With log input, every seed solves the task, takes ~33 steps to the fruit (the hand-written rule takes ~32), and learns roughly twice as fast. **The agent does not memorize**: it only sees two numbers, every layout is random, and the test layouts were never seen in training. It learned the rule "steer toward the stronger smell".

### Side finding: the task is easy — and scale matters

- On the default arena the MLP hits ~100% within 2 minutes. That is good for a baseline but a risk for the main question: if every agent reaches 100%, final scores cannot distinguish them (a *ceiling effect*). **Learning speed** (steps to 80%) is the more sensitive comparison.
- On a 50 × 50 arena every agent, raw or log, stayed near random (0–3%). With decay 0.5 the odor is effectively zero beyond ~25 units and 200 steps are too few to cross the arena, so there is nothing to learn. Larger arenas need lower decay and a longer episode budget.

---

## 5. Part 2 — the fly connectome

### Choosing the data

- **Larva first, adult later.** The larval smell circuit is small (160 neurons), fully described neuron by neuron, and trains in minutes. The new adult male central-nervous-system connectome (Janelia/Google, *Cell*, September 2026; ~166,000 neurons) is the natural next step once the pipeline works.
- **Source:** Berck, Khandelwal et al. (2016), *The wiring diagram of a glomerular olfactory system*, **eLife 5:e14859**, CC BY 4.0 — the peer-reviewed journal's own supplementary files: synapse-count tables for the left and right antennal lobes. (An unofficial GitHub mirror of other data was deliberately not used.)

### Validating the data against the paper

| Check | Paper | Files |
|---|---|---|
| Total neurons | 160 | 160 ✓ |
| Per side: sensory neurons (ORNs) | 21 | 21 ✓ |
| Per side: uniglomerular projection neurons (uPNs) | 22 (one type has two) | 22 ✓ |
| Per side: multiglomerular projection neurons (mPNs) | 14 | 14 ✓ |
| Per side: local neurons (LNs) | 14 | 14 ✓ |
| Left vs right wiring | "stereotyped" | correlation r = 0.90 ✓ |

Other facts established: rows are the sending neuron and columns the receiving one (e.g. ORN 42a → its PN: 117 synapses, 0 back); the combined circuit has 29,480 synapses and 3,981 connections; about 70% of the neurons' inputs come from inside the circuit (the rest are from neurons outside the data).

### From the published data to our network

![From the published spreadsheet to the trainable network](connectome_pipeline.png)

*(1) The raw supplementary table: synapse counts between neurons, one table per side. (2) Both sides joined into one circuit of 160 neurons. (3) The 140-neuron network we train, plugged into the game. The orange numbers are the eight changes we made:*

1. *Merged 7 neurons per side that were stored as separate dendrite and axon halves.*
2. *Joined the left and right tables into one brain.*
3. *Removed 20 neurons outside the core smell circuit (12 taste-area, 2 descending, 6 neuromodulatory); kept all 3,124 connections among the other 140.*
4. *Added excite/inhibit signs from the paper; 30 neurons with unknown sign learn it.*
5. *Turned synapse counts into starting connection strengths.*
6. *Connected the game's left and right smell readings to the 21 left and 21 right smell-receptor neurons.*
7. *Added a learned decision layer from the 70 projection neurons to forward / left / right.*
8. *Ran it as a network: the signal spreads through the circuit 4 times per game step, then resets (no memory).*

*Which neurons connect to which is exactly as published — that wiring is what we test. Everything we added is identical for the shuffled control.*

### Excitation and inhibition (from the paper)

- ORNs and uPNs: **excitatory**
- Broad LNs, Choosy LNs, Keystone: **inhibitory** (GABA)
- Picky LNs: glutamate, **inhibitory** in this system
- mPNs and the Ventral LN: **unknown** — the network learns these signs rather than us guessing

### How the Bio agent works (design agreed before building)

1. **Neurons:** the 140 core smell neurons (42 ORNs, 42 uPNs, 28 mPNs, 28 LNs) and their **3,124 real connections**. Twenty peripheral neurons (taste-area, descending, neuromodulatory) are left out.
2. **Input (same rule for all connectome agents):** the left log-odor reading drives the 21 left ORNs, the right reading the 21 right ORNs, each with a learned sensitivity.
3. **Weights only on real connections**, starting at each connection's share of its target neuron's synaptic input. **Known signs can never flip** (Dale's law); unknown ones are learned.
4. **Loops without memory:** each step the activity settles for 4 iterations through the circuit's feedback loops, then resets — memoryless like the MLP, so the comparison is fair.
5. **Readout:** the 70 projection neurons (the circuit's outputs to the brain) feed a small learned layer that chooses forward / left / right.
6. **The critic** (PPO's value estimator) is the same small MLP for every agent — only the decision network differs.
7. **Firing rates** use a smooth non-negative activation (softplus). A first version with ReLU left 20 of the 70 output neurons permanently silent; softplus leaves none.

Size: the Bio policy has 7,978 learnable weights in total, the MLP 8,964 — comparable.

### The Random control

Connections are shuffled with degree-preserving swaps (a→b, c→d becomes a→d, c→b): every neuron keeps exactly its number of incoming and outgoing connections, its outgoing synapse counts and its sign; inputs and outputs are the same neurons; no duplicates. Each training seed produces a different shuffle. About 38% of the original connections survive, because the connection counts constrain the wiring heavily — a demanding control.

**Important caveat.** In the real circuit **90%** of sensor → output connections stay on the same side (left sensors → left outputs). The shuffle drops this to **~51%** (chance). Because the task is steering by comparing left and right, a Bio > Random result could partly reflect this left/right separation. A side-preserving shuffle is the natural next control.

At initialisation (before any training), the Bio network already produces a clean steering signal — more smell on the left raises left-side outputs and lowers right-side ones — while the shuffled network's signal is muddled.

### First results — honest

| Agent | Seed | Most-likely | Sampled | Random | Steps to 80% | Grade |
|---|---|---|---|---|---|---|
| MLP (log odor) | 0 | 88% | 100% | 4% | 39k | Really good |
| **Bio connectome** (log odor) | 0 | **4%** | **20%** | 4% | never | Bad |
| **Random connectome** (log odor) | 0 | **4%** | **15%** | 4% | never | Bad |

Neither connectome agent learned the task within the MLP's 100k-step budget; training success stayed around 10% throughout.

### Why — measured, not guessed

We loaded the trained networks and measured how their choices depend on the left/right smell difference (log L − log R, from −0.15 = "fruit to the right" to +0.15 = "fruit to the left"). The number shown is P(turn left) − P(turn right), 3 units from the fruit:

| Agent | −0.15 | −0.05 | 0 | +0.05 | +0.15 |
|---|---|---|---|---|---|
| MLP | −0.87 | −0.11 | 0.00 | +0.09 | +0.87 |
| Bio connectome | −0.24 | −0.24 | −0.24 | −0.24 | −0.24 |
| Random connectome | +0.21 | +0.21 | +0.21 | +0.21 | +0.21 |

The MLP steers toward the stronger side. **Both connectome agents ignore the direction completely**: they learned a blind spiral (mostly forward, always drifting one way), which finds the fruit 15–20% of the time. It is the same shortcut the raw-odor MLP took before the log fix.

The cause is again **signal size**:

- The biological circuit **does carry the correct steering signal**: with more smell on the left, its left projection neurons go up (+0.0047) and its right ones go down (−0.0022).
- But the signal is about **20× smaller** than in the MLP's hidden layer, because every neuron starts by averaging its inputs, and several layers of averaging and inhibition dilute the left/right difference.
- The readout weights only reached 0.15, so the smell difference moves the decision by ~0.003 — effectively nothing. Overall odor strength (distance), about 100× larger, is what PPO picked up instead.
- The circuit's own connections barely changed during training (median ×1.02).

So the result so far is **"the signal is too weak to learn from with these settings"**, not "fly wiring is bad". Fair fixes, applied identically to Bio and Random:

1. **Stronger initial weights**, so signals are not averaged away layer after layer.
2. **Normalising the projection-neuron activity** before the decision layer (the same idea that fixed the MLP's input).
3. **Longer training** (e.g. 1M steps).

Whether the real wiring beats the shuffled wiring is still open; with the left/right-separation caveat above, a side-preserving shuffle is also needed.

### Overnight: a 100× longer run

To test the "too little training" explanation, the Bio agent (seed 0, log odor) was trained for up to 10 million steps overnight. Training success, measured while it learned (sampled actions):

| Training steps | Success | Average steps to fruit |
|---|---|---|
| 0 – 1.0 M | 15–19% (blind spiral) | ~90 |
| 1.0 – 1.5 M | 30% | 94 |
| 1.5 – 2.0 M | **65%** — it starts steering | 85 |
| 2.0 – 9.0 M | 72–76% (plateau) | ~77 |

- **The fly circuit can learn to navigate by smell.** Around 1.3 M steps it broke out of the blind spiral; its best stretch was 49 successes in 50 episodes.
- **It learns far more slowly than the MLP:** it first reached 80% (rolling 50 episodes) at 1.7 M steps, against 39–68 k for the MLP — roughly **25–40× slower** — and it plateaus around 75% with less direct paths (~77 steps to the fruit versus ~33).
- **Caveats:** these are training-time numbers, not the held-out test; it is one seed; and the Random connectome has so far only trained for 100 k steps, so Bio versus Random is still untested at this budget.
- **The run did not finish.** The process stopped at 8.99 M of 10 M steps (probably the computer slept or restarted). The code only saved the network at the end, so the trained network was lost; the episode log survived. This is why periodic checkpoints and resuming were added next.

**Summary for now:** the larval smell circuit, used as a network, *can* learn odor navigation, but with identical settings it needs about 25× more experience than an ordinary network and ends less accurate. Fixing the weak left/right signal is the most promising way to close that gap before the fair Bio-versus-Random comparison.

---

## 6. The tools we built

- **Dashboard** (one screen, `http://127.0.0.1:8000`):
  - Left: pick the agent (Random, MLP, Bio, Random connectome) and a trained run; runs are colour-coded Bad / Good / Really good; delete one run or clear all.
  - Centre: the arena replays any trained run step by step, with a Sampled / Most-likely switch.
  - Right: train one or many seeds at once (raw, log or both), live learning curve against the random baseline, held-out results.
  - Environment settings (arena size, odor decay, noise, rewards…) in a slide-out drawer.
- **Reliability fixes along the way:** two dashboard servers no longer stop each other's runs; saving status files retries when Windows briefly locks a file (this had failed a run); the start script warns when the web build is out of date.
- **Tests:** 47 automated tests (real PPO training, checkpoint reloading and resuming, grading, batches, connectome data counts, the shuffle's guarantees, Dale's law surviving training, Bio/Random training and replay).

---

## 7. What's next

1. **Periodic checkpoints and resume**, so long runs survive sleep or crashes (done after the overnight run; see TRAINING.md).
2. **Fix the weak steering signal** in the connectome agents (stronger initial weights or normalised readout), identically for Bio and Random.
3. **More seeds for Bio and Random** (at least 3–5 each) with the same long budget (the overnight run shows ~2 M steps are needed today).
4. **Side-preserving shuffle** as a second control, to separate "left/right separation" from finer wiring.
5. **Learning speed** (steps to 80%) as a headline metric in the dashboard.
6. **Harder, more realistic tasks** — noisier, fainter, patchy (turbulent) odor — where the MLP no longer sits at the ceiling.
7. **A reserved final test set**, never looked at while developing, for the definitive comparison.
8. **The adult male connectome** once the larval pipeline gives clear answers.

---

## 8. How to reproduce

Inside an activated virtual environment (setup for Windows, macOS and Linux is in the README):

```bash
# setup (once)
python -m pip install -r requirements.txt
cd dashboard
pnpm install
pnpm run build
cd ..

# checks
python -m pytest -q
python -m experiments.inspect_berck2016      # connectome data vs paper

# run the dashboard
python dashboard_api.py                      # http://127.0.0.1:8000

# command-line training
python -m experiments.train_ppo --agent ppo_bio --seed 0 --steps 100000
python -m experiments.compare_sensory --seeds 0 1 2   # raw vs log odor, MLP
```

The connectome tables (Berck et al. 2016, CC BY 4.0) are included unmodified in `data/raw/berck2016/`.

**Key files:** `environment/` (arena), `rl/ppo_training.py` (training and evaluation), `rl/sensory.py` (log stage), `rl/grading.py` (grades), `connectome/berck2016.py` (data loader), `connectome/graph.py` and `connectome/randomize.py` (graphs), `connectome/policy.py` (connectome network), `dashboard/` (UI). Details: `TRAINING.md`.

---

## 9. References

- Berck ME, Khandelwal A, et al. (2016). The wiring diagram of a glomerular olfactory system. *eLife* 5:e14859. https://doi.org/10.7554/eLife.14859
- Winding M, et al. (2023). The connectome of an insect brain. *Science* 379:eadd9330. https://doi.org/10.1126/science.add9330
- Berg S, et al. (2026). Sexual dimorphism in the complete *Drosophila* male central nervous system connectome. *Cell* 189(18):5504–5526.e15. https://doi.org/10.1016/j.cell.2026.08.015
- Liu WW, Wilson RI (2013). Glutamate is an inhibitory neurotransmitter in the *Drosophila* olfactory system. *PNAS* 110:10294–10299.
- Maslov S, Sneppen K (2002). Specificity and stability in topology of protein networks. *Science* 296:910–913. (degree-preserving edge swaps)
- Schulman J, et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Stable-Baselines3 PPO documentation: https://stable-baselines3.readthedocs.io/
