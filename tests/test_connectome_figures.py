"""The README pictures of the larval connectome are drawn from the bundled tables."""
import pytest
from PIL import Image

from connectome.berck2016 import DATA_DIR, FILES
from connectome.graph import bio_graph
from experiments.connectome_figures import circuit_figure, circuit_layout, matrix_figure

pytestmark = pytest.mark.skipif(
    not all((DATA_DIR / f).is_file() for f in FILES.values()),
    reason="The Berck et al. (2016) tables are missing from data/raw/berck2016/",
)


def test_layout_puts_each_upn_under_the_orn_of_its_glomerulus():
    graph = bio_graph()
    x, y = circuit_layout(graph)
    names = list(graph.names)
    for side, orns in (("left", graph.orn_left), ("right", graph.orn_right)):
        for orn in orns:
            receptor = names[orn].removesuffix(f" ORN {side}")
            upn = next(i for i, n in enumerate(names) if graph.classes[i] == "uPN"
                       and n.split(" PN")[0] == receptor and n.endswith(side))
            assert x[upn] == x[orn] and y[upn] < y[orn]


@pytest.mark.parametrize("draw", [matrix_figure, circuit_figure])
def test_pictures_are_written_small(tmp_path, draw):
    path = tmp_path / "picture.png"
    draw(path)
    with Image.open(path) as image:
        assert image.mode == "P" and image.width > 1000   # 256 colors, still sharp
    assert path.stat().st_size < 1_500_000
