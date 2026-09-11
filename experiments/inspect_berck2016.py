"""Validate the Berck et al. (2016) larval antennal-lobe tables against the paper.

    .venv\\Scripts\\python.exe -m experiments.inspect_berck2016
"""
from collections import Counter
import re

import numpy as np

from connectome.berck2016 import CITATION, base_name, load_circuit, merge_compartments, neuron_class, read_lobe, side_of, transmitter

# Per antennal lobe, from the paper's Results (neurons whose home side is that lobe).
EXPECTED_PER_SIDE = {"ORN": 21, "uPN": 22, "LN": 14, "mPN": 14, "SEZ": 6, "descending": 1}
# uPN: 21 glomeruli, and 35a has 2 bilateral uPNs (one per side, both innervate each lobe).
# mPN: 13 pairs plus one of the 2 unpaired VUM mPNs, which are labelled left/right.
EXPECTED_TOTAL = 160  # "We reconstructed 160 neuronal arbors" (78 pairs + 4 unpaired neurons)


def main():
    print(CITATION, "\n")
    ok = True
    lobes = {s: read_lobe(s) for s in ("left", "right")}
    for side, lobe in lobes.items():
        names, M = merge_compartments(lobe.names, lobe.matrix)
        own = Counter(neuron_class(n) for n in names if side_of(n) == side)
        print(f"== {side} lobe: {len(names)} neurons after merging compartments, {int(M.sum()):,} synapses")
        for cls, want in EXPECTED_PER_SIDE.items():
            got = own[cls] + (1 if cls == "uPN" and any("35a PN bilateral" in n and side_of(n) != side for n in names) else 0)
            mark = "OK " if got == want else "MISMATCH"
            ok &= got == want
            print(f"   {mark} {cls:11s} {got:3d}  (paper: {want})")
        inside = lobe.matrix.sum(0)
        with np.errstate(invalid="ignore"):
            coverage = inside[lobe.dendritic_totals > 0].sum() / lobe.dendritic_totals[lobe.dendritic_totals > 0].sum()
        print(f"   inputs from inside the table: {coverage:.0%} of dendritic inputs (the rest come from neurons outside the circuit)")

    # Stereotypy: same connection in left vs right lobe (paper: 'stereotyped connectivity').
    L_names, L = merge_compartments(lobes["left"].names, lobes["left"].matrix)
    R_names, R = merge_compartments(lobes["right"].names, lobes["right"].matrix)
    mirror = lambda n: re.sub(r"\bleft\b", "RIGHT_", re.sub(r"\bright\b", "left", n)).replace("RIGHT_", "right")
    pairs = [(n, mirror(n)) for n in L_names if mirror(n) in R_names]
    li = [L_names.index(a) for a, _ in pairs]; ri = [R_names.index(b) for _, b in pairs]
    a, b = L[np.ix_(li, li)].ravel(), R[np.ix_(ri, ri)].ravel()
    both = (a > 0) | (b > 0)
    r = np.corrcoef(a[both], b[both])[0, 1]
    strong = (a >= 5) & (b >= 5)
    print(f"\n== Left/right stereotypy over {len(pairs)} matched neurons")
    print(f"   correlation of synapse counts: r = {r:.2f}")
    print(f"   connections with >=5 synapses on one side that also have >=5 on the other: "
          f"{strong.sum() / max(1, ((a >= 5) | (b >= 5)).sum()):.0%}")

    circuit = load_circuit()
    ok &= len(circuit.names) == EXPECTED_TOTAL
    print(f"\n== Combined circuit (both lobes): {len(circuit.names)} neurons (paper: {EXPECTED_TOTAL}), {int(circuit.matrix.sum()):,} synapses, "
          f"{int((circuit.matrix > 0).sum()):,} connections")
    for cls, n in sorted(Counter(circuit.classes).items()):
        print(f"   {cls:15s} {n}")
    signs = Counter(transmitter(n) for n in circuit.names)
    print("   transmitters:", dict(signs))
    print("\nRESULT:", "all neuron counts match the paper" if ok else "some counts differ from the paper; see above")


if __name__ == "__main__":
    main()
