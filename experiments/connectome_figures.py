"""Pictures of the larval antennal-lobe connectome for the README, drawn from the
published tables in data/raw/berck2016/ (Berck et al. 2016, eLife 5:e14859, CC BY 4.0).
No runs are needed.

    python -m experiments.connectome_figures   # writes docs/images/larva-connectome-*.png

matrix:  the published wiring diagram of both lobes, synapse counts between all 160 neurons.
circuit: the 140 core neurons as the agent's policy network, from receptor input to the actions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from connectome.berck2016 import load_circuit, side_of
from connectome.graph import bio_graph
from experiments.plotting import GRID, INK, INK_2, SURFACE
from rl.config import TrainingConfig
from rl.storage import ROOT

OUT = ROOT / "docs" / "images"
SOURCE = "Berck et al. (2016), eLife 5:e14859, CC BY 4.0"
# Edge colors by the presynaptic neuron's sign.
EXCITES, INHIBITS, LEARNED = "#2a78d6", "#e34948", "#8a8984"
SIGN_COLORS = {1: EXCITES, -1: INHIBITS, 0: LEARNED}
# Matrix blocks: the core classes in the order signals flow, then the neurons the agent does not use.
BLOCKS = ("ORN", "LN", "uPN", "mPN", "other")
NOT_USED = {"SEZ", "descending", "neuromodulatory"}
SIDES = ("left", "right", "midline")


def save_readme_png(fig, path: Path) -> None:
    """Save at 160 dpi and reduce to 256 colors, so a README picture stays sharp but small."""
    import matplotlib.pyplot as plt
    from PIL import Image

    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    with Image.open(path) as image:
        small = image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    small.save(path, optimize=True)


# Matrix

def matrix_figure(path: Path) -> None:
    """The published wiring diagram: synapses from each neuron (row) onto each neuron (column)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    circuit = load_circuit()
    block = ["other" if c in NOT_USED else c for c in circuit.classes]
    order = sorted(range(len(block)), key=lambda i: (BLOCKS.index(block[i]), SIDES.index(side_of(circuit.names[i])),
                                                      circuit.names[i]))
    matrix = circuit.matrix[np.ix_(order, order)]
    block = [block[i] for i in order]
    starts = [i for i in range(len(block)) if i == 0 or block[i] != block[i - 1]] + [len(block)]

    fig, ax = plt.subplots(figsize=(8.4, 8.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    other = block.index("other")
    ax.axhspan(other - 0.5, len(block) - 0.5, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    ax.axvspan(other - 0.5, len(block) - 0.5, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    cmap = LinearSegmentedColormap.from_list("synapses", ["#c9ddf5", EXCITES, "#0b2f66"])
    cmap.set_bad((0, 0, 0, 0))   # no connection: show the background
    image = ax.imshow(np.ma.masked_equal(matrix, 0), cmap=cmap, norm=LogNorm(1, matrix.max()),
                      interpolation="nearest", zorder=1)
    for start in starts[1:-1]:
        ax.axhline(start - 0.5, color=INK_2, linewidth=0.6, zorder=2)
        ax.axvline(start - 0.5, color=INK_2, linewidth=0.6, zorder=2)
    centres = [(a + b - 1) / 2 for a, b in zip(starts[:-1], starts[1:], strict=True)]
    labels = [f"{block[a]}\n{b - a}" for a, b in zip(starts[:-1], starts[1:], strict=True)]
    ax.set_yticks(centres, labels, fontsize=9, color=INK)
    ax.set_xticks(centres, [label.replace("\n", " ") for label in labels], fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_color(INK_2)
        spine.set_linewidth(0.6)
    ax.set_ylabel("from (presynaptic neuron)", fontsize=9.5, color=INK)
    ax.set_xlabel("to (postsynaptic neuron)", fontsize=9.5, color=INK)
    ax.xaxis.set_label_position("top")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("synapses", fontsize=9, color=INK)
    colorbar.ax.tick_params(labelsize=8, colors=INK_2)

    synapses, connections = int(matrix.sum()), int((matrix > 0).sum())
    fig.text(0.02, 0.975, "The larval antennal-lobe connectome", fontsize=14, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.94, f"Both lobes, mapped by electron microscopy: {len(block)} neurons, {connections:,} "
             f"connections, {synapses:,} synapses.\nORN: smell-receptor neurons; LN: local neurons; uPN and mPN: "
             "uni- and multiglomerular projection neurons.", fontsize=9, color=INK_2, va="top")
    fig.text(0.02, 0.012, f"Grey band: {len(block) - other} neurons the agent does not use (taste area, descending, "
             f"neuromodulatory). Each block lists left before right.\nData: {SOURCE}.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    save_readme_png(fig, path)


# Circuit

def circuit_layout(graph) -> tuple[np.ndarray, np.ndarray]:
    """x, y of every neuron: one block per lobe (left at x 0-1, right at x 1.2-2.2), with rows
    ORN (y 3), LN (y 2), uPN (y 1, each under the ORN of its glomerulus) and mPN (y 0.6)."""
    names = list(graph.names)
    x, y = np.zeros(graph.n), np.zeros(graph.n)

    def place(nodes, row: float, x0: float) -> None:
        for k, node in enumerate(nodes):
            x[node], y[node] = x0 + (k + 0.5) / len(nodes), row

    def of_class(cls: str, side: str) -> list[int]:
        return sorted((i for i in range(graph.n) if graph.classes[i] == cls and side_of(names[i]) == side),
                      key=lambda i: names[i])

    for side, orns, x0 in (("left", graph.orn_left, 0.0), ("right", graph.orn_right, 1.2)):
        receptors = [names[i].removesuffix(f" ORN {side}") for i in orns]   # in receptor-channel order
        upns = {names[i].split(" PN")[0]: i for i in of_class("uPN", side)}   # "35a PN bilateral left" -> "35a"
        place(orns, 3.0, x0)
        place(of_class("LN", side), 2.0, x0)
        place([upns[r] for r in receptors], 1.0, x0)
        place(of_class("mPN", side), 0.6, x0)
    return x, y


def edge_path(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """A straight segment between rows; an arc (bowing up, or down in the projection rows) within a row."""
    if y0 != y1:
        return np.array([[x0, y0], [x1, y1]])
    bow = (0.05 + 0.12 * min(abs(x1 - x0), 1.2)) * (1 if y0 >= 2 else -1)
    t = np.linspace(0, 1, 16)[:, None]
    start, end, control = np.array([x0, y0]), np.array([x1, y1]), np.array([(x0 + x1) / 2, y0 + 2 * bow])
    return (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end


def circuit_figure(path: Path) -> None:
    """The 140 core neurons as the agent's policy network: receptor input, the circuit, and the readout."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    graph = bio_graph()
    x, y = circuit_layout(graph)
    fig, ax = plt.subplots(figsize=(14, 8.4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_axis_off()
    ax.set_xlim(-0.12, 2.75)
    ax.set_ylim(-0.75, 4.05)

    # Connections, darker with more synapses; excitatory first so the fewer inhibitory ones stay visible.
    strength = np.log1p(graph.synapses) / np.log1p(graph.synapses.max())
    signs = graph.signs[graph.pre]
    order = np.argsort([{1: 0, 0: 1, -1: 2}[s] for s in signs], kind="stable")
    paths = [edge_path(x[graph.pre[e]], y[graph.pre[e]], x[graph.post[e]], y[graph.post[e]]) for e in order]
    colors = [to_rgba(SIGN_COLORS[signs[e]], 0.06 + 0.5 * strength[e]) for e in order]
    ax.add_collection(LineCollection(paths, colors=colors, linewidths=0.55, zorder=1))

    # Input: receptor channel r of each antenna drives that side's ORN expressing receptor r.
    for side, orns, x0 in (("left", graph.orn_left, 0.0), ("right", graph.orn_right, 1.2)):
        ax.add_collection(LineCollection([[(x[i], 3.55), (x[i], 3.0)] for i in orns], colors=INK_2,
                                         linewidths=0.7, zorder=1))
        ax.scatter(x[orns], np.full(len(orns), 3.55), marker="s", s=16, color=INK_2, zorder=3)
        ax.text(x0 + 0.5, 3.75, f"{side} antenna: {len(orns)} receptor channels", ha="center", fontsize=9.5,
                color=INK, weight="bold")
    ax.plot([1.1, 1.1], [0.45, 3.65], color=GRID, linestyle="--", linewidth=1, zorder=0)

    # Readout: a learned layer from the 70 projection neurons to the three actions.
    actions = {"forward": 0.75, "turn left": 1.1, "turn right": 1.45}
    readout = [[(x[i], y[i]), (ax_x, -0.32)] for i in graph.readout for ax_x in actions.values()]
    ax.add_collection(LineCollection(readout, colors=to_rgba(INK_2, 0.05), linewidths=0.5, zorder=1))
    for label, ax_x in actions.items():
        ax.add_patch(FancyBboxPatch((ax_x - 0.14, -0.6), 0.28, 0.24, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    facecolor="#f3f2ee", edgecolor=INK_2, linewidth=1, zorder=3))
        ax.text(ax_x, -0.48, label, ha="center", va="center", fontsize=10, color=INK, zorder=4)
    ax.text(1.1, -0.2, f"learned readout of the {len(graph.readout)} projection neurons", ha="center",
            fontsize=8.5, color=INK_2, zorder=4)

    ax.scatter(x, y, s=14, facecolor=SURFACE, edgecolor=INK, linewidth=0.7, zorder=3)
    per_side = {cls: graph.classes.count(cls) // 2 for cls in ("ORN", "LN", "uPN", "mPN")}
    for row, text in ((3.0, f"{per_side['ORN']} smell-receptor neurons\n(ORNs) per side"),
                      (2.0, f"{per_side['LN']} local neurons (LNs)\nper side, mostly inhibitory"),
                      (1.0, f"{per_side['uPN']} uniglomerular projection\nneurons (uPNs), each under its ORN"),
                      (0.6, f"{per_side['mPN']} multiglomerular projection\nneurons (mPNs) per side")):
        ax.text(2.3, row, text, va="center", fontsize=8.5, color=INK_2)

    fig.text(0.015, 0.975, "The larval smell circuit as the agent's policy network", fontsize=14, weight="bold",
             color=INK, va="top")
    fig.text(0.015, 0.94, f"{graph.n} neurons and {len(graph.pre):,} connections of both lobes; darker lines carry "
             f"more synapses. Each step the receptor channels drive the ORNs,\nactivity settles through the circuit "
             f"{TrainingConfig().settle_steps} times (the default), and a learned readout of the projection neurons "
             "picks the action.", fontsize=9, color=INK_2, va="top")
    handles = [Line2D([], [], color=EXCITES, linewidth=2.5, label="excites (fixed sign)"),
               Line2D([], [], color=INHIBITS, linewidth=2.5, label="inhibits (fixed sign)"),
               Line2D([], [], color=LEARNED, linewidth=2.5, label="sign learned (transmitter unknown)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.015, 0.045), ncol=3, frameon=False,
               fontsize=9, labelcolor=INK)
    fig.text(0.015, 0.015, "Training changes connection strengths only: no connections are added and fixed signs "
             f"cannot flip. Wiring: {SOURCE}.", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    save_readme_png(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT, help="folder for the pictures (default: docs/images)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in (("larva-connectome-matrix.png", matrix_figure), ("larva-connectome-circuit.png", circuit_figure)):
        draw(args.out / name)
        print(f"Written to {args.out / name}")


if __name__ == "__main__":
    main()
