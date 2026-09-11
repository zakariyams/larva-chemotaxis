"""The Berck et al. (2016) tables load with the counts reported in the paper."""
import pytest

pytest.importorskip("openpyxl")
from connectome.berck2016 import DATA_DIR, FILES, load_circuit, read_lobe, sign

pytestmark = pytest.mark.skipif(
    not all((DATA_DIR / f).is_file() for f in FILES.values()),
    reason="Download eLife 14859 supplementary files 1 and 2 into data/raw/berck2016/",
)


def test_orientation_rows_are_presynaptic():
    lobe = read_lobe("left")
    ix = {n: i for i, n in enumerate(lobe.names)}
    assert lobe.matrix[ix["42a ORN left"], ix["42a PN left"]] == 117
    assert lobe.matrix[ix["42a PN left"], ix["42a ORN left"]] == 0


def test_combined_circuit_matches_paper():
    circuit = load_circuit()
    assert len(circuit.names) == 160
    counts = {c: circuit.classes.count(c) for c in set(circuit.classes)}
    assert counts == {"ORN": 42, "uPN": 42, "mPN": 28, "LN": 28, "SEZ": 12, "descending": 2, "neuromodulatory": 6}
    assert not any("[axon]" in n or "[dendrites]" in n for n in circuit.names)
    assert sign("Broad T1 left") == -1 and sign("Picky 0 left") == -1 and sign("1a ORN left") == 1
    assert circuit.matrix.sum() == read_lobe("left").matrix.sum() + read_lobe("right").matrix.sum()
