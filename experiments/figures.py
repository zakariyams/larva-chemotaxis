"""Report figures drawn from saved runs (no training).

    .venv\\Scripts\\python.exe -m experiments.figures trajectories   # example paths on test episodes
    .venv\\Scripts\\python.exe -m experiments.figures tuning         # random-search score vs learning rate

trajectories: replays held-out test episodes of one test seed for every agent of
an experiment (default final_r2) and both hand-coded rules. Trained agents use
the evaluation's own seeding (rl/ppo_training.py: torch, NumPy and action-space
generators reseeded with evaluation_seed + 2), so every path is exactly an
episode that was scored; the script checks each outcome against the run's
evaluation.json. No episodes are picked by eye: the figure shows the seed's
first ``--episodes`` test episodes.

tuning: one panel per random search (rl/tuning.py), held-out fruit rate on the
validation seeds against the learning rate, one dot per seed, the default and
the selected trial marked.

Figures go to data/results/figures/.
"""
from __future__ import annotations

import argparse

import numpy as np

from experiments.results import AGENT_NAMES, AGENT_STYLE, GRID, INK, INK_2, SURFACE, style_axes
from rl.experiment_store import ROOT, read_json

OUT = ROOT / "data" / "results" / "figures"
RULE_COLOR = "#8a8984"   # neutral gray for the hand-coded references


# ---------------------------------------------------------------- trajectories

def play(env, act, seed: int, reseed=None) -> dict:
    """One episode from reset(seed); returns the path and its outcome."""
    obs, _ = env.reset(seed=seed)
    if reseed:
        reseed()
    state = env.unwrapped.debug_state()
    path = [state["agent_position"]]
    fruit, poison = state["fruit_position"], state["poison_position"]
    for step in range(1, env.config.max_steps + 1):
        obs, _, terminated, truncated, info = env.step(int(act(obs)))
        path.append(env.unwrapped.debug_state()["agent_position"])
        if terminated or truncated:
            break
    outcome = "fruit" if info["target_reached"] else "poison" if info.get("poisoned") else "timeout"
    return {"path": np.array(path), "fruit": fruit, "poison": poison, "outcome": outcome, "steps": step}


def trajectory_players(experiment: str, seed: int):
    """(label, color, linestyle, make-player) for both rules and each agent's run at this seed."""
    import torch
    from agents.odor_follow_agent import InformedFollowAgent, OdorFollowAgent
    from agents.ppo_agent import PPOAgent
    from experiments.runs import load_runs

    runs = {r["agent"]: r for r in load_runs() if r["experiment"] == experiment and r["seed"] == seed
            and r["status"] == "completed" and not read_json(r["directory"] / "config.json").get("overrides")}
    if not runs:
        raise SystemExit(f"No completed default-setting runs in {experiment!r} for seed {seed}.")
    environment = read_json(next(iter(runs.values()))["directory"] / "config.json")["environment"]

    def rule(informed: bool):
        def make(env, eval_seed):
            agent = InformedFollowAgent.for_env(env) if informed else OdorFollowAgent()
            agent.reset()
            return agent.act, None
        return make

    def trained(run):
        loader = PPOAgent()
        loader.load(run["directory"] / "model.zip", agent=run["agent"])
        model = loader.model

        def make(env, eval_seed):
            def reseed():   # identical to the sampled-action evaluation in train_run
                torch.manual_seed(eval_seed + 2)
                np.random.seed(eval_seed + 2)
                model.action_space.seed(eval_seed + 2)
            return (lambda obs: model.predict(obs, deterministic=False)[0]), reseed
        return make

    players = [("Odor rule", RULE_COLOR, (0, (4, 2)), rule(False), None),
               ("Informed rule", RULE_COLOR, "-", rule(True), None)]
    for agent in AGENT_NAMES:
        if agent in runs:
            color, dash = AGENT_STYLE[agent]
            players.append((AGENT_NAMES[agent], color, dash, trained(runs[agent]), runs[agent]))
    return environment, players


def trajectories(experiment: str, seed: int, count: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from config import FruitEnvConfig
    from environment import FruitEnv
    from rl.ppo_training import evaluation_seed

    environment, players = trajectory_players(experiment, seed)
    env = FruitEnv(FruitEnvConfig(**{**environment, "render_mode": None}))
    episodes = read_json(next(p[4] for p in players if p[4])["directory"] / "evaluation.json")["summary"]["random"]["episodes"]

    chosen = range(min(count, episodes))   # the first test episodes: no selection by outcome

    results = []
    for index in chosen:
        eval_seed = evaluation_seed(seed, index)
        row = []
        for label, color, dash, make, run in players:
            act, reseed = make(env, eval_seed)
            result = play(env, act, eval_seed, reseed)
            if run is not None:   # the replay must be the scored episode
                recorded = [e for e in read_json(run["directory"] / "evaluation.json")["episodes"]
                            if e["policy"] == "ppo_stochastic" and e["seed"] == eval_seed][0]
                assert recorded["steps"] == result["steps"] and recorded["success"] == (result["outcome"] == "fruit"), \
                    f"{label}: replay differs from the evaluation of episode {index}"
            row.append(result)
        results.append((index, row))
    env.close()

    columns = len(players)
    fig, axes = plt.subplots(len(results), columns, figsize=(2.05 * columns, 2.35 * len(results) + 0.7),
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    width, height, radius = environment["arena_width"], environment["arena_height"], environment["fruit_radius"]
    for r, (index, row) in enumerate(results):
        for c, ((label, color, dash, _, _), result) in enumerate(zip(players, row)):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            ax.set_xlim(0, width)
            ax.set_ylim(0, height)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(GRID)
            ax.add_patch(Circle(result["fruit"], radius, facecolor="none", edgecolor=INK, linewidth=1.4, zorder=2))
            ax.annotate("fruit", result["fruit"], xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=6.5, color=INK)
            if result["poison"] is not None:
                ax.add_patch(Circle(result["poison"], radius, facecolor="none", edgecolor=INK_2, hatch="xxxx",
                                    linewidth=1.0, zorder=2))
                ax.annotate("poison", result["poison"], xytext=(0, 9), textcoords="offset points", ha="center",
                            fontsize=6.5, color=INK_2)
            path = result["path"]
            ax.plot(path[:, 0], path[:, 1], color=color, linestyle=dash, linewidth=1.5, zorder=3)
            ax.scatter(*path[0], s=22, facecolor=SURFACE, edgecolor=INK, linewidth=1.1, zorder=4)
            ax.scatter(*path[-1], s=22, color=color, marker="o" if result["outcome"] == "fruit" else "X", zorder=4)
            outcome = {"fruit": f"fruit, {result['steps']} steps", "poison": f"poison, {result['steps']} steps",
                       "timeout": "timeout (200 steps)"}[result["outcome"]]
            ax.set_xlabel(outcome, fontsize=7.5, color=INK_2, labelpad=2)
            if r == 0:
                ax.set_title(label, fontsize=8.5, color=INK, pad=4)
            if c == 0:
                ax.set_ylabel(f"test episode {index}", fontsize=8, color=INK)
    fig.text(0.01, 0.01, f"The first {len(results)} held-out test episodes of seed {seed}, unselected; each row has "
             "the same layout and fruit/poison odor pair.\nOpen circle: start; dot: fruit reached; cross: poison or "
             "timeout. Trained agents: default settings, sampled actions, exactly the scored episodes.",
             fontsize=6.8, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"trajectories_{experiment}_seed{seed}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    for index, row in results:
        print(f"episode {index}: " + ", ".join(f"{p[0]}={res['outcome']}" for p, res in zip(players, row)))
    print(f"Written to {path}")


# ---------------------------------------------------------------- tuning

def tuning() -> None:
    import matplotlib.pyplot as plt
    from experiments import tune
    from rl.ppo_training import TrainingConfig
    from rl.tuning import SEARCHES, sample_trials

    panels = [("ppo_mlp", "learning_rate", "PPO · MLP"), ("connectome", "learning_rate", "PPO · Bio and Random"),
              ("dqn_mlp", "dqn_learning_rate", "DQN · MLP")]
    defaults = TrainingConfig()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (name, parameter, title) in zip(axes, panels):
        search = SEARCHES[name]
        trials = sample_trials(search)
        table, _ = tune.scores(search)
        ranking = read_json(ROOT / "data" / "results" / search.label / "ranking.json")
        style_axes(ax)
        ax.set_xscale("log")
        offsets = {agent: shift for agent, shift in zip(search.agents, (0.96, 1.04) if len(search.agents) > 1 else (1,))}
        for agent in search.agents:
            color = AGENT_STYLE[agent][0]
            for trial, overrides in enumerate(trials):
                values = table[trial][agent]
                if not values:
                    continue
                x = overrides.get(parameter, getattr(defaults, parameter)) * offsets[agent]
                ax.scatter([x] * len(values), values, s=12, color=color, alpha=0.35, linewidth=0, zorder=2)
                ax.scatter(x, np.mean(values), s=38, color=color, edgecolor=SURFACE, linewidth=1.0, zorder=3,
                           label=AGENT_NAMES[agent] if trial == 0 else None)
        for trial, text in ((0, "default"), (ranking["winner"], "selected")):
            x = trials[trial].get(parameter, getattr(defaults, parameter))
            score = next(r["score"] for r in ranking["ranking"] if r["trial"] == trial)
            ax.annotate(text if trial != 0 or ranking["winner"] != 0 else "default = selected", (x, score),
                        xytext=(0, 12 if text == "selected" else -16), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK, arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.6})
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(2.5e-5, 4e-3)   # the shared search range, so panels compare directly
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("Learning rate (log scale)", fontsize=9, color=INK)
        ax.set_title(f"{title}: {len(trials)} trials, seeds {list(search.seeds)}", fontsize=9.5, color=INK, loc="left")
        if len(search.agents) > 1:
            ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    axes[0].set_ylabel("Held-out fruit rate (validation seeds)", fontsize=9, color=INK)
    fig.text(0.01, 0.01, "Random search (rl/tuning.py). Large dots: mean over validation seeds; small dots: single "
             "seeds. Other sampled settings (entropy, rollout length; DQN: target update, exploration) vary per trial. "
             "Bio and Random share every configuration (joint tuning).", fontsize=7.2, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tuning_learning_rate.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=("trajectories", "tuning"))
    parser.add_argument("--experiment", default="final_r2", help="trajectories: experiment whose runs to replay")
    parser.add_argument("--seed", type=int, default=100, help="trajectories: test seed")
    parser.add_argument("--episodes", type=int, default=3, help="trajectories: number of test episodes (rows)")
    args = parser.parse_args()
    if args.figure == "trajectories":
        trajectories(args.experiment, args.seed, args.episodes)
    else:
        tuning()


if __name__ == "__main__":
    main()
