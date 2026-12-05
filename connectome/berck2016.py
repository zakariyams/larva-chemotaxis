"""Loader for the larval antennal-lobe wiring diagram of Berck et al. (2016).

Source: Berck, Khandelwal et al. "The wiring diagram of a glomerular olfactory
system", eLife 5:e14859 (2016), https://doi.org/10.7554/eLife.14859, CC BY 4.0.
Supplementary files 1 and 2 are the left and right antennal-lobe adjacency
matrices. They are included unmodified in data/raw/berck2016/ (see the README
there); the originals are at https://elifesciences.org/articles/14859/figures.

Matrix orientation (verified): rows are presynaptic, columns postsynaptic; each
entry counts synapses. Example: 42a ORN -> 42a PN has 117 (left) / 120 (right)
synapses and none in reverse. Each file only contains synapses located in that
antennal lobe, so neurons that innervate both lobes (e.g. Keystone, bilateral
PNs) appear in both files and their counts are summed when the lobes are combined.

Transmitter labels follow the paper: ORNs and uPNs excitatory; Broad LNs,
Choosy LNs and Keystone GABAergic; Picky LNs glutamatergic (at least 4 of 5),
which the paper treats as inhibitory in this system. Other neurons are
labelled "unknown" or "modulatory" rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "berck2016"
FILES = {"left": "elife-14859-supp1-v2.xlsx", "right": "elife-14859-supp2-v2.xlsx"}
TOTAL_ROW = "DENDRITIC ARBOR TOTAL"
CITATION = ("Berck ME, Khandelwal A, et al. (2016) The wiring diagram of a glomerular "
            "olfactory system. eLife 5:e14859. https://doi.org/10.7554/eLife.14859 (CC BY 4.0)")


def neuron_class(name: str) -> str:
    if " ORN " in f" {name} ":
        return "ORN"
    if name.startswith("mPN"):
        return "mPN"
    if name.startswith("Descending"):
        return "descending"
    if re.search(r"\bPN\b", name):
        return "uPN"
    if name.startswith(("Broad", "Keystone", "Picky", "Choosy", "Ventral LN")):
        return "LN"
    if name.startswith("SEZ"):
        return "SEZ"
    if name.startswith(("CSD", "lAL-1", "tdc")):
        return "neuromodulatory"
    return "other"


def transmitter(name: str) -> str:
    cls = neuron_class(name)
    if cls in ("ORN", "uPN"):
        return "excitatory"
    if name.startswith(("Broad", "Choosy", "Keystone")):
        return "GABA"
    if name.startswith("Picky"):
        return "glutamate"
    if cls == "neuromodulatory":
        return "modulatory"
    return "unknown"


def sign(name: str) -> int:
    """+1 excitatory, -1 inhibitory (GABA; glutamate per Liu & Wilson 2013), 0 unknown."""
    return {"excitatory": 1, "GABA": -1, "glutamate": -1}.get(transmitter(name), 0)


def side_of(name: str) -> str:
    if re.search(r"\bleft\b", name):
        return "left"
    if re.search(r"\bright\b", name):
        return "right"
    return "midline"


def base_name(name: str) -> str:
    """Merge compartments: 'Picky 0 left [axon]' -> 'Picky 0 left'."""
    return re.sub(r"\s*\[(dendrites|axon)\]$", "", name)


@dataclass
class Lobe:
    """One antennal-lobe table: synapse counts M[pre, post] and dendritic input totals."""
    side: str
    names: list[str]
    matrix: np.ndarray
    dendritic_totals: np.ndarray


@dataclass
class Circuit:
    """Neuron-level graph (compartments merged) of one or both lobes."""
    names: list[str]
    matrix: np.ndarray                      # synapses, rows presynaptic
    classes: list[str] = field(default_factory=list)
    signs: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def index(self, name: str) -> int:
        return self.names.index(name)


def read_lobe(side: str, data_dir: Path = DATA_DIR) -> Lobe:
    import openpyxl

    path = data_dir / FILES[side]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Download it from https://elifesciences.org/articles/14859/figures.")
    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
    header = list(rows[0][1:])
    keep = [i for i, name in enumerate(header) if name]
    names = [str(header[i]).strip() for i in keep]
    body = {str(r[0]).strip(): r[1:] for r in rows[1:] if r[0]}
    missing = [n for n in names if n not in body]
    if missing:
        raise ValueError(f"{path.name}: rows missing for {missing}")
    matrix = np.array([[float(body[n][i] or 0) for i in keep] for n in names])
    totals = np.array([float(body[TOTAL_ROW][i] or 0) for i in keep])
    if (matrix < 0).any() or (matrix != np.round(matrix)).any():
        raise ValueError(f"{path.name}: synapse counts must be non-negative integers")
    return Lobe(side, names, matrix, totals)


def merge_compartments(names: list[str], matrix: np.ndarray) -> tuple[list[str], np.ndarray]:
    merged = list(dict.fromkeys(base_name(n) for n in names))
    pos = {n: i for i, n in enumerate(merged)}
    P = np.zeros((len(names), len(merged)))
    for i, n in enumerate(names):
        P[i, pos[base_name(n)]] = 1
    return merged, P.T @ matrix @ P


def load_circuit(sides=("left", "right"), data_dir: Path = DATA_DIR) -> Circuit:
    """Combine lobes; each synapse lives in exactly one lobe, so counts add."""
    parts = [merge_compartments(*(lambda lobe: (lobe.names, lobe.matrix))(read_lobe(s, data_dir))) for s in sides]
    names = list(dict.fromkeys(n for part_names, _ in parts for n in part_names))
    pos = {n: i for i, n in enumerate(names)}
    total = np.zeros((len(names), len(names)))
    for part_names, M in parts:
        idx = [pos[n] for n in part_names]
        total[np.ix_(idx, idx)] += M
    return Circuit(names, total, [neuron_class(n) for n in names], np.array([sign(n) for n in names]))
