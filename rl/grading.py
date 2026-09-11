"""Grade runs by how much of the gap between random and perfect they close.

skill = (policy mean reward - random mean reward) / (target reward - random mean reward)

0 means no better than random; 1 would mean every episode ends instantly at the
fruit. The random baseline depends only on the environment, so it is pooled
across every evaluated run in the same arena (seed excluded) and converges as
more runs are evaluated. Mean reward includes speed through the step penalty,
so slow wandering scores lower than direct odor following. A hand-written
odor-following rule scores about 0.87 on the default arena.
"""
from __future__ import annotations

from collections import defaultdict

IGNORED_ENV_KEYS = {"seed", "render_mode", "render_size", "render_fps"}
LEVELS = (("really_good", "Really good", 0.75), ("good", "Good", 0.30), ("bad", "Bad", float("-inf")))
MIN_CONFIDENT_EPISODES = 30


def environment_key(environment: dict) -> tuple:
    return tuple(sorted((k, v) for k, v in environment.items() if k not in IGNORED_ENV_KEYS))


def pooled_random_baselines(runs: list[dict]) -> dict[tuple, dict]:
    totals: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for run in runs:
        environment = run.get("environment")
        random = (run.get("evaluation") or {}).get("random")
        if not environment or not random or not random.get("episodes"):
            continue
        n = random["episodes"]
        total = totals[environment_key(environment)]
        total[0] += random["mean_reward"] * n
        total[1] += random["success_rate"] * n
        total[2] += n
    return {key: {"mean_reward": r / n, "success_rate": s / n, "episodes": int(n)}
            for key, (r, s, n) in totals.items() if n}


def grade_run(run: dict, baselines: dict[tuple, dict]) -> dict | None:
    evaluation, environment = run.get("evaluation"), run.get("environment")
    if not evaluation or not environment or "random" not in evaluation:
        return None
    modes = [(name, evaluation[name]) for name in ("ppo_stochastic", "ppo") if evaluation.get(name)]
    if not modes:
        return None
    mode, best = max(modes, key=lambda item: item[1]["mean_reward"])
    baseline = baselines.get(environment_key(environment)) or evaluation["random"]
    gap = environment["target_reward"] - baseline["mean_reward"]
    if gap <= 0:
        return None
    skill = (best["mean_reward"] - baseline["mean_reward"]) / gap
    level, label = next((level, label) for level, label, low in LEVELS if skill >= low)
    return {
        "level": level, "label": label, "skill": round(skill, 3),
        "mode": "sampled" if mode == "ppo_stochastic" else "most_likely",
        "policy_success": best["success_rate"], "policy_reward": best["mean_reward"],
        "random_success": baseline["success_rate"], "random_reward": baseline["mean_reward"],
        "random_episodes": baseline.get("episodes", evaluation["random"]["episodes"]),
        "low_confidence": best["episodes"] < MIN_CONFIDENT_EPISODES,
    }


def grade_runs(runs: list[dict]) -> list[dict]:
    baselines = pooled_random_baselines(runs)
    return [{**run, "grade": grade_run(run, baselines)} for run in runs]
