"""Run baseline episodes and regenerate the README comparison figure.

Start the dashboard first, then run: python -m experiments.readme_demo
"""
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def main():
    output = Path(__file__).resolve().parents[1] / "docs" / "images"
    output.mkdir(parents=True, exist_ok=True)
    agents = [("random", "Random"), ("odor_rule", "Odor rule"),
              ("informed_rule", "Informed rule")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    fig.subplots_adjust(left=.04, right=.99, bottom=.20, top=.80, wspace=.20)
    summary = {"seed": 100, "episodes_per_agent": 30, "agents": {}}
    for ax, (agent, label) in zip(axes, agents, strict=True):
        episodes = []
        for episode in range(30):
            with urlopen(f"http://127.0.0.1:8000/api/replay?agent={agent}&seed=100&episode={episode}") as response:
                episodes.append(json.load(response))
        counts = Counter(e["outcome"] for e in episodes)
        summary["agents"][agent] = {
            "outcomes": dict(counts),
            "episodes": [{"episode": e["episode"], "seed": e["seed"],
                          "outcome": e["outcome"], "steps": len(e["frames"]) - 1,
                          "reward": e["frames"][-1]["total_reward"]} for e in episodes],
        }
        demo = episodes[0]
        frames = demo["frames"]
        xs, ys = zip(*(f["agent_position"] for f in frames), strict=True)
        ax.plot(xs, ys, color="#3b63b8", linewidth=2, label="Path")
        ax.scatter(xs[0], ys[0], marker="o", color="#3b63b8", s=35, label="Start", zorder=4)
        ax.scatter(xs[-1], ys[-1], marker="x", color="#172442", s=45, label="End", zorder=4)
        for key, color, name in [("fruit_position", "#37a46c", "Fruit"),
                                 ("poison_position", "#dc6464", "Poison")]:
            ax.add_patch(Circle(frames[0][key], demo["config"]["fruit_radius"], color=color, label=name))
        ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal",
               title=f"{label}\nEpisode 0: {demo['outcome']} ({len(frames)-1} steps)")
        ax.grid(alpha=.15)
        ax.set_xlabel(f"30 episodes: {counts['fruit']} fruit / {counts['poison']} poison / {counts['timeout']} timeout", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015), ncol=5, frameon=False)
    fig.suptitle("Same arena seeds, different navigation rules", fontsize=16)
    fig.savefig(output / "simulation-comparison.png", dpi=180)
    plt.close(fig)
    (output / "simulation-results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({a: v["outcomes"] for a, v in summary["agents"].items()}, indent=2))


if __name__ == "__main__":
    main()
