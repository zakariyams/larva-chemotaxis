"""Agents the dashboard can place in the arena.

``planned`` agents are listed so the comparison structure is visible before the
connectome policies exist; they cannot be selected yet. All PPO agents share the
same environment, observations, sensory stage (rl/sensory.py), rewards,
training budget and evaluation protocol; only the policy network differs.
"""

from rl.ppo_training import CONNECTOME_AGENTS

AGENT_KINDS = [
    {"id": "random", "label": "Random", "status": "ready", "trainable": False,
     "description": "Uniform random actions. Lower bound, no learning."},
    {"id": "ppo_mlp", "label": "PPO · MLP", "status": "ready", "trainable": True,
     "description": "Conventional 64×64 network trained with PPO on log-odor input."},
    {"id": "ppo_bio", "label": "PPO · Bio connectome", "status": "ready", "trainable": True,
     "description": "Larval antennal-lobe wiring (Berck et al. 2016): 140 neurons on real connections."},
    {"id": "ppo_random_graph", "label": "PPO · Random connectome", "status": "ready", "trainable": True,
     "description": "Same neurons, connection counts and signs, shuffled. Graph seed = training seed."},
    {"id": "dqn_mlp", "label": "DQN · MLP", "status": "ready", "trainable": True,
     "description": "Algorithm baseline: the same 64×64 network and log-odor input, trained with DQN. "
                    "Sampled = epsilon-greedy."},
]
MISSING_DATA = "Needs the Berck 2016 tables in data/raw/berck2016/ (see TRAINING.md)."


def connectome_data_available() -> bool:
    from connectome.berck2016 import DATA_DIR, FILES
    return all((DATA_DIR / name).is_file() for name in FILES.values())


def agent_kinds() -> list[dict]:
    """Catalog with connectome agents disabled when their data is missing."""
    ready = connectome_data_available()
    return [kind if kind["id"] not in CONNECTOME_AGENTS or ready
            else {**kind, "status": "planned", "description": MISSING_DATA} for kind in AGENT_KINDS]


def ready_trained_agents() -> set[str]:
    return {kind["id"] for kind in agent_kinds() if kind["status"] == "ready" and kind["trainable"]}
