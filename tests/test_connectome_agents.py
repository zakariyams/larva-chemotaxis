"""Bio and shuffled connectome agents: graph, constraints, training and replay."""
from dataclasses import asdict
from uuid import uuid4

import numpy as np
import pytest

pytest.importorskip("openpyxl")
from connectome.berck2016 import DATA_DIR, FILES, side_of

pytestmark = pytest.mark.skipif(
    not all((DATA_DIR / f).is_file() for f in FILES.values()),
    reason="Download eLife 14859 supplementary files 1 and 2 into data/raw/berck2016/",
)


def test_bio_graph_matches_core_circuit():
    from connectome.graph import build_graph
    graph = build_graph("bio")
    assert graph.n == 140 and len(graph.pre) == 3124
    assert len(graph.orn_left) == len(graph.orn_right) == 21 and len(graph.readout) == 70
    assert all(side_of(graph.names[i]) == "left" for i in graph.orn_left)
    assert set(np.unique(graph.signs)) == {-1, 0, 1}
    assert np.allclose(np.bincount(graph.post, graph.init_magnitudes(), graph.n)[graph.in_degree() > 0], 1)


def test_shuffle_preserves_degrees_signs_and_nodes():
    from connectome.graph import build_graph
    bio, shuffled = build_graph("bio"), build_graph("random", seed=3)
    assert np.array_equal(bio.in_degree(), shuffled.in_degree())
    assert np.array_equal(bio.out_degree(), shuffled.out_degree())
    assert np.array_equal(bio.signs, shuffled.signs) and bio.names == shuffled.names
    assert len(shuffled.edge_set()) == len(shuffled.pre)
    assert (shuffled.pre == shuffled.post).sum() == (bio.pre == bio.post).sum()
    assert shuffled.edge_set() != bio.edge_set()
    assert build_graph("random", seed=3).edge_set() == shuffled.edge_set()


def test_connectome_net_is_memoryless_signed_and_lateralized():
    import torch
    from connectome.graph import build_graph
    from connectome.policy import ConnectomeNet
    graph = build_graph("bio")
    net = ConnectomeNet(graph, settle_steps=4)
    assert sum(p.numel() for p in net.parameters()) == 3124 + 140 + 2 * 42
    weights = net.edge_weights().detach()
    known = net.known
    assert torch.all(weights[known] * net.edge_sign[known] > 0)
    obs = torch.tensor([[-3.0, -3.0], [-2.5, -3.0]])
    first, second = net(obs), net(obs)
    assert (net(torch.tensor([[-7.0, -7.0], [-0.25, -0.25]])) > 0).all()   # no silent readout units
    assert first.shape == (2, 70) and torch.equal(first, second) and torch.isfinite(first).all()
    # Stronger smell on the left should excite left-side outputs more than right-side ones.
    readout_sides = np.array([side_of(graph.names[i]) for i in graph.readout])
    delta = (first[1] - first[0]).detach().numpy()
    assert delta[readout_sides == "left"].mean() > delta[readout_sides == "right"].mean()


@pytest.mark.parametrize("kind", ["bio", "random"])
def test_readout_norm_is_parameter_free_and_keeps_the_steering_signal(kind):
    import torch
    from connectome.graph import build_graph
    from connectome.policy import ConnectomeNet
    graph = build_graph(kind, seed=0)
    torch.manual_seed(0)
    raw = ConnectomeNet(graph, settle_steps=4)
    normed = ConnectomeNet(graph, settle_steps=4, readout_norm=True)
    normed.load_state_dict(raw.state_dict())   # same parameters: normalization adds none
    obs = torch.tensor([[-1.5, -1.5], [-1.425, -1.575], [-3.0, -3.0]])   # centre, fruit to the left, farther
    with torch.no_grad():
        latent, plain = normed(obs), raw(obs)
    assert torch.allclose(latent.mean(dim=1), torch.zeros(3), atol=1e-5)
    assert torch.allclose(latent.std(dim=1, unbiased=False), torch.ones(3), atol=1e-3)
    # Bearing must outweigh the shared distance component more after normalization than before.
    ratio = lambda x: (x[1] - x[0]).norm() / (x[2] - x[0]).norm()
    assert ratio(latent) > 3 * ratio(plain)


def test_readout_norm_is_on_for_new_runs_and_off_for_old_checkpoints():
    from config import FruitEnvConfig
    from connectome.policy import ConnectomePolicy
    from environment import FruitEnv
    from rl.ppo_training import TrainingConfig, architecture_label, build_model
    config = TrainingConfig(agent="ppo_bio", n_steps=32, batch_size=16)
    model = build_model(FruitEnv(FruitEnvConfig(seed=0)), config)
    assert model.policy.mlp_extractor.policy_net.readout_norm and "normalized PN readout" in architecture_label(config)
    ablation = TrainingConfig(agent="ppo_bio", n_steps=32, batch_size=16, readout_norm=False)
    assert not build_model(FruitEnv(FruitEnvConfig(seed=0)), ablation).policy.mlp_extractor.policy_net.readout_norm
    import inspect
    assert inspect.signature(ConnectomePolicy).parameters["readout_norm"].default is False


@pytest.mark.parametrize("agent", ["ppo_bio", "ppo_random_graph"])
def test_connectome_agent_trains_saves_and_replays(tmp_path, agent):
    from agents.ppo_agent import PPOAgent
    from config import FruitEnvConfig
    from connectome.policy import ConnectomePolicy
    from environment import FruitEnv
    from rl.experiment_store import read_json, write_json
    from rl.ppo_training import TrainingConfig, architecture_label, initial_status, train_run
    settings = TrainingConfig(total_timesteps=64, n_steps=32, batch_size=16, n_epochs=2,
                              evaluation_episodes=2, seed=5, agent=agent)
    write_json(tmp_path / "config.json", {"agent": agent, "training": asdict(settings),
               "environment": asdict(FruitEnvConfig(max_steps=10)), "architecture": architecture_label(settings)})
    write_json(tmp_path / "status.json", initial_status(uuid4().hex, settings))
    train_run(tmp_path)
    state = read_json(tmp_path / "status.json")
    assert state["status"] == "completed", state
    loaded = PPOAgent()
    loaded.load(tmp_path / "model.zip")
    assert isinstance(loaded.model.policy, ConnectomePolicy)
    assert loaded.model.policy.graph.kind == ("bio" if agent == "ppo_bio" else "random")
    net = loaded.model.policy.mlp_extractor.policy_net
    known = net.known
    assert (net.edge_weights()[known] * net.edge_sign[known] > 0).all()   # Dale's law survives training
    observation, _ = FruitEnv().reset(seed=1)
    assert loaded.act(observation) in (0, 1, 2)
    assert set(read_json(tmp_path / "evaluation.json")["summary"]) == {"ppo", "ppo_stochastic", "random"}


def test_api_records_agent_and_catalog_is_ready(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from dashboard_api import app
    from rl import experiment_store as store
    import training_api

    class FakeProcess:
        pid = 777
        def __init__(self, *a, **k): pass
        def poll(self): return None

    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(training_api, "workers", {})
    monkeypatch.setattr(training_api.subprocess, "Popen", FakeProcess)
    client = TestClient(app)
    agents = {a["id"]: a["status"] for a in client.get("/api/agents").json()["agents"]}
    assert agents["ppo_bio"] == agents["ppo_random_graph"] == "ready"
    run = client.post("/api/training/runs", json={"environment": {}, "agent": "ppo_random_graph", "seeds": [4]}).json()["runs"][0]
    manifest = store.read_json(tmp_path / run["id"] / "config.json")
    assert manifest["agent"] == "ppo_random_graph" and manifest["training"]["agent"] == "ppo_random_graph"
    assert "graph seed 4" in manifest["architecture"]
    assert client.post("/api/training/runs", json={"environment": {}, "agent": "ppo_nope"}).status_code == 422
