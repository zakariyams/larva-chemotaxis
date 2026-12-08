"""Shared look of the report figures: colors, line styles, axes and saving."""
from __future__ import annotations

from pathlib import Path

# Validated categorical slots (light surface), fixed per agent so colors never depend on
# which agents are present. Line styles are the secondary encoding.
AGENT_STYLE = {"ppo_mlp": ("#2a78d6", "-"), "ppo_bio": ("#eb6834", "-"),
               "ppo_random_graph": ("#1baf7a", "--"), "dqn_mlp": ("#eda100", ":")}
# Styles for further conditions (variants such as ablations), taken in order.
EXTRA_STYLES = [("#e87ba4", "-."), ("#008300", (0, (5, 1))), ("#4a3aa7", (0, (1, 2))), ("#e34948", (0, (3, 1, 1, 1)))]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e5e4e0", "#ffffff"


def style_axes(ax) -> None:
    """Plain axes on the figure surface: no top or right spine, a light horizontal grid behind the data."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def percent_axis(axis) -> None:
    """Label an axis (``ax.xaxis`` or ``ax.yaxis``) in whole percent."""
    import matplotlib.pyplot as plt

    axis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))


def save_figure(fig, path: Path) -> None:
    """Write the figure at 200 dpi on the figure surface, then free it."""
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
