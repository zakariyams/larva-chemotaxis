"""Bio and shuffled connectome agents: graphs, network constraints, training and reloading."""
import numpy as np
import pytest
import torch

from conftest import make_run, needs_connectome_data
from connectome.berck2016 import side_of
from environment.receptors import RECEPTOR_TYPES

pytestmark = needs_connectome_data


def sides(left: float, right: float) -> torch.Tensor:
    """A batch of one log-odor input with every channel of a side at the same value."""
    return torch.tensor([[left] * 21 + [right] * 21])


def test_bio_graph_matches_the_core_circuit():
    from connectome.graph import build_graph

    graph = build_graph("bio")
    assert graph.n == 140 and len(graph.pre) == 3124
    assert len(graph.orn_left) == len(graph.orn_right) == 21 and len(graph.readout) == 70
    for side, nodes in (("left", graph.orn_left), ("right", graph.orn_right)):
        assert [graph.names[i] for i in nodes] == [f"{r} ORN {side}" for r in RECEPTOR_TYPES]
    assert set(np.unique(graph.signs)) == {-1, 0, 1}
    assert np.allclose(np.bincount(graph.post, graph.init_magnitudes(), graph.n)[graph.in_degree() > 0], 1)


def test_shuffle_preserves_degrees_signs_and_neurons():
    from connectome.graph import build_graph

    bio, shuffled = build_graph("bio"), build_graph("random", seed=3)
    assert np.array_equal(bio.in_degree(), shuffled.in_degree())
    assert np.array_equal(bio.out_degree(), shuffled.out_degree())
    assert np.array_equal(bio.signs, shuffled.signs) and bio.names == shuffled.names
    assert len(shuffled.edge_set()) == len(shuffled.pre)                     # no duplicate edges
    assert (shuffled.pre == shuffled.post).sum() == (bio.pre == bio.post).sum()
    assert shuffled.edge_set() != bio.edge_set()
    assert build_graph("random", seed=3).edge_set() == shuffled.edge_set()   # the seed fixes the shuffle


def test_connectome_net_is_memoryless_signed_and_lateralized():
    from connectome.graph import build_graph
    from connectome.policy import ConnectomeNet

    graph = build_graph("bio")
    net = ConnectomeNet(graph, settle_steps=4, readout_norm=False)
    assert sum(p.numel() for p in net.parameters()) == 3124 + 140 + 2 * 42
    assert torch.all(net.edge_weights()[net.known] * net.edge_sign[net.known] > 0)   # Dale's law
    centre, left = net(sides(-3.0, -3.0)), net(sides(-2.5, -3.0))
    assert torch.equal(net(sides(-3.0, -3.0)), centre)                                # no state between calls
    assert (net(torch.cat([sides(-7.0, -7.0), sides(-0.25, -0.25)])) > 0).all()     # no silent readout units
    readout_sides = np.array([side_of(graph.names[i]) for i in graph.readout])
    delta = (left - centre)[0].detach().numpy()
    assert delta[readout_sides == "left"].mean() > delta[readout_sides == "right"].mean()


def test_channel_r_drives_only_the_orn_of_receptor_r():
    from connectome.graph import build_graph
    from connectome.policy import ConnectomeNet

    graph = build_graph("bio")
    net = ConnectomeNet(graph, settle_steps=1, readout_norm=False)   # one step from rest: just the ORN drive
    with torch.no_grad():
        base = torch.full((1, 42), -5.0)
        probe = base.clone()
        probe[0, 7] = 0.0                        # left channel 7 = receptor 42a
        net.readout = torch.arange(graph.n)
        changed = (net(probe) - net(base)).abs()[0] > 1e-6
    assert changed.nonzero().flatten().tolist() == [int(graph.orn_left[7])]


@pytest.mark.parametrize("kind", ["bio", "random"])
def test_readout_norm_is_parameter_free_and_keeps_the_steering_signal(kind):
    from connectome.graph import build_graph
    from connectome.policy import ConnectomeNet

    graph = build_graph(kind, seed=0)
    raw = ConnectomeNet(graph, settle_steps=4, readout_norm=False)
    normed = ConnectomeNet(graph, settle_steps=4, readout_norm=True)
    normed.load_state_dict(raw.state_dict())   # same parameters: normalization adds none
    obs = torch.cat([sides(-1.5, -1.5), sides(-1.425, -1.575), sides(-3.0, -3.0)])   # centre, left, farther
    with torch.no_grad():
        latent, plain = normed(obs), raw(obs)
    assert torch.allclose(latent.mean(dim=1), torch.zeros(3), atol=1e-5)
    assert torch.allclose(latent.std(dim=1, unbiased=False), torch.ones(3), atol=1e-3)
    # Bearing must outweigh the shared distance component more after normalization than before.
    ratio = lambda x: (x[1] - x[0]).norm() / (x[2] - x[0]).norm()
    assert ratio(latent) > 3 * ratio(plain)


@pytest.mark.parametrize("agent", ["ppo_bio", "ppo_random_graph"])
def test_connectome_agent_trains_saves_and_reloads(tmp_path, agent):
    from connectome.policy import ConnectomePolicy
    from rl.evaluation import RUN_POLICIES
    from rl.models import load_model
    from rl.storage import read_json
    from rl.training import train_run

    make_run(tmp_path, agent=agent, n_epochs=2, evaluation_episodes=2, seed=5)
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    model = load_model(tmp_path / "model.zip", agent)
    assert isinstance(model.policy, ConnectomePolicy)
    assert model.policy.graph.kind == ("bio" if agent == "ppo_bio" else "random")
    net = model.policy.mlp_extractor.policy_net
    assert net.readout_norm
    assert (net.edge_weights()[net.known] * net.edge_sign[net.known] > 0).all()   # Dale's law survives training
    assert set(state["evaluation"]) == set(RUN_POLICIES)
