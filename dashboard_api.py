"""REST API connecting the TypeScript dashboard to the Python environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.util import find_spec
import math
from pathlib import Path
from threading import RLock
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import BaseAgent, RandomAgent
from agents.catalog import AGENT_KINDS, agent_kinds, ready_trained_agents
from config import FruitEnvConfig
from environment import FruitEnv
from rl import experiment_store as store


class EnvironmentConfigPayload(BaseModel):
    """Browser-editable subset of ``FruitEnvConfig``."""

    arena_width: float = Field(10.0, gt=1.0, le=100.0)
    arena_height: float = Field(10.0, gt=1.0, le=100.0)
    max_steps: int = Field(200, ge=10, le=10_000)
    move_distance: float = Field(0.25, gt=0.0, le=10.0)
    turn_angle_degrees: float = Field(15.0, gt=0.0, le=180.0)
    fruit_radius: float = Field(0.5, gt=0.0, le=20.0)
    observation_mode: Literal["position", "odor"] = "odor"
    odor_enabled: bool = True
    odor_decay: float = Field(0.5, ge=0.0, le=10.0)
    odor_noise_std: float = Field(0.0, ge=0.0, le=1.0)
    odor_sensor_offset: float = Field(0.15, ge=0.0, le=5.0)
    target_reward: float = Field(1.0, ge=-100.0, le=100.0)
    step_penalty: float = Field(-0.01, ge=-10.0, le=10.0)
    receptor_channels: int = Field(0, ge=0, le=64)
    poison_enabled: bool = False
    poison_reward: float = Field(-5.0, ge=-1000.0, le=0.0)
    odor_similarity: float = Field(0.0, ge=0.0, le=1.0)
    seed: int | None = Field(42, ge=0, le=2_147_483_647)

    @classmethod
    def from_environment_config(cls, values: dict) -> dict:
        """Browser-shaped settings from a saved ``FruitEnvConfig`` dictionary."""
        payload = {name: values[name] for name in cls.model_fields if name in values}
        payload["turn_angle_degrees"] = round(math.degrees(values["turn_angle"]), 6)
        return cls(**payload).model_dump()   # runs saved before newer settings get their defaults

    def to_environment_config(self) -> FruitEnvConfig:
        return FruitEnvConfig(
            arena_width=self.arena_width,
            arena_height=self.arena_height,
            max_steps=self.max_steps,
            move_distance=self.move_distance,
            turn_angle=math.radians(self.turn_angle_degrees),
            fruit_radius=self.fruit_radius,
            observation_mode=self.observation_mode,
            odor_enabled=self.odor_enabled,
            odor_decay=self.odor_decay,
            odor_noise_std=self.odor_noise_std,
            odor_sensor_offset=self.odor_sensor_offset,
            target_reward=self.target_reward,
            step_penalty=self.step_penalty,
            receptor_channels=self.receptor_channels,
            poison_enabled=self.poison_enabled,
            poison_reward=self.poison_reward,
            odor_similarity=self.odor_similarity,
            seed=self.seed,
        )


class StepPayload(BaseModel):
    action: int | None = Field(default=None, ge=0, le=2)


class ResetPayload(BaseModel):
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


class AgentPayload(BaseModel):
    kind: str = "random"
    run_id: str | None = None
    deterministic: bool = False


RANDOM_CONTROLLER = {"kind": "random", "label": "Random", "run_id": None, "deterministic": False}


@dataclass(slots=True)
class DashboardSession:
    env: FruitEnv
    agent: BaseAgent
    observation: object
    episode: int = 1
    total_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    last_reward: float = 0.0
    target_reached: bool = False
    poisoned: bool = False
    controller: dict = field(default_factory=lambda: dict(RANDOM_CONTROLLER))


app = FastAPI(title="Drosophila Navigation Lab", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

_sessions: dict[str, DashboardSession] = {}
_sessions_lock = RLock()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.get("/api/agents")
def list_agents() -> dict[str, object]:
    return {"agents": agent_kinds(), "training_available": find_spec("stable_baselines3") is not None}


_policy_cache: dict[tuple[str, int], object] = {}


def _load_policy(run_id: str):
    """Load a saved checkpoint once per file version; inference only."""
    try:
        directory = store.run_path(run_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    model_path = directory / "model.zip"
    if not model_path.is_file():
        raise HTTPException(status_code=409, detail="This run has no saved policy checkpoint.")
    key = (str(model_path), model_path.stat().st_mtime_ns)
    manifest = store.read_json(directory / "config.json")
    if key not in _policy_cache:
        from agents.ppo_agent import PPOAgent

        loader = PPOAgent()
        loader.load(model_path, agent=manifest.get("agent", "ppo_mlp"))
        while len(_policy_cache) >= 4:
            _policy_cache.pop(next(iter(_policy_cache)))
        _policy_cache[key] = loader.model
    return _policy_cache[key], manifest


def forget_policy(directory) -> None:
    """Drop cached checkpoints under ``directory`` (called before deleting a run)."""
    prefix = str(directory)
    for key in [key for key in _policy_cache if key[0].startswith(prefix)]:
        _policy_cache.pop(key, None)


@app.post("/api/sessions/{session_id}/agent")
def set_session_agent(session_id: str, payload: AgentPayload) -> dict[str, object]:
    """Choose who drives the arena: the random agent or a saved trained policy."""
    if payload.kind == "random":
        agent, controller = None, dict(RANDOM_CONTROLLER)
    elif payload.kind in ready_trained_agents():
        if payload.run_id is None:
            raise HTTPException(status_code=422, detail="Select a saved run for this agent.")
        if find_spec("stable_baselines3") is None:
            raise HTTPException(status_code=503, detail="Install project requirements to replay trained policies.")
        model, manifest = _load_policy(payload.run_id)
        if manifest.get("agent", "ppo_mlp") != payload.kind:
            raise HTTPException(status_code=422, detail="This run was trained for a different agent.")
        from agents.ppo_agent import PPOAgent

        agent = PPOAgent(model, deterministic=payload.deterministic)
        label = next(kind["label"] for kind in AGENT_KINDS if kind["id"] == payload.kind)
        controller = {"kind": payload.kind, "label": label, "run_id": payload.run_id,
                      "deterministic": payload.deterministic,
                      "sensory_transform": manifest.get("training", {}).get("sensory_transform", "linear")}
    else:
        raise HTTPException(status_code=422, detail=f"Agent {payload.kind!r} is not available yet.")
    with _sessions_lock:
        session = _get_session(session_id)
        if agent is None:
            agent = RandomAgent(session.env.action_space, seed=session.env.config.seed)
        elif session.env.config.observation_mode != "odor":
            raise HTTPException(status_code=409, detail="Trained policies read bilateral odor. Select Bilateral odor and apply.")
        session.agent = agent
        session.controller = controller
        return _snapshot(session_id, session)


@app.post("/api/sessions", status_code=status.HTTP_201_CREATED)
def create_session(payload: EnvironmentConfigPayload) -> dict[str, object]:
    try:
        config = payload.to_environment_config()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    env = FruitEnv(config)
    observation, _ = env.reset(seed=config.seed)
    agent = RandomAgent(env.action_space, seed=config.seed)
    session_id = uuid4().hex
    session = DashboardSession(env=env, agent=agent, observation=observation)
    with _sessions_lock:
        _sessions[session_id] = session
    return _snapshot(session_id, session)


@app.post("/api/sessions/{session_id}/step")
def step_session(session_id: str, payload: StepPayload) -> dict[str, object]:
    with _sessions_lock:
        session = _get_session(session_id)
        if session.terminated or session.truncated:
            raise HTTPException(status_code=409, detail="Episode is complete; reset before stepping.")
        action = payload.action
        if action is None:
            action = session.agent.act(session.observation)  # type: ignore[arg-type]
        next_observation, reward, terminated, truncated, info = session.env.step(action)
        session.target_reached, session.poisoned = bool(info["target_reached"]), bool(info["poisoned"])
        session.agent.observe(
            session.observation,  # type: ignore[arg-type]
            action,
            reward,
            next_observation,
            terminated or truncated,
        )
        session.observation = next_observation
        session.total_reward += reward
        session.last_reward = reward
        session.terminated = terminated
        session.truncated = truncated
        result = _snapshot(session_id, session)
        result["last_action"] = action
        return result


@app.post("/api/sessions/{session_id}/reset")
def reset_session(session_id: str, payload: ResetPayload) -> dict[str, object]:
    with _sessions_lock:
        session = _get_session(session_id)
        observation, _ = session.env.reset(seed=payload.seed)
        session.agent.reset()
        session.observation = observation
        session.episode += 1
        session.total_reward = 0.0
        session.last_reward = 0.0
        session.terminated = False
        session.truncated = False
        session.target_reached = session.poisoned = False
        return _snapshot(session_id, session)


@app.delete("/api/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: str) -> Response:
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown dashboard session.")
    session.env.close()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _get_session(session_id: str) -> DashboardSession:
    session = _sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown dashboard session.")
    return session


def _snapshot(session_id: str, session: DashboardSession) -> dict[str, object]:
    state = session.env.debug_state()
    config = session.env.config
    return {
        "session_id": session_id,
        "episode": session.episode,
        "step": state["steps"],
        "max_steps": config.max_steps,
        "total_reward": session.total_reward,
        "last_reward": session.last_reward,
        "terminated": session.terminated,
        "truncated": session.truncated,
        "done": session.terminated or session.truncated,
        "target_reached": session.target_reached,
        "poisoned": session.poisoned,
        "poison": {"x": state["poison_position"][0], "y": state["poison_position"][1],
                   "radius": config.fruit_radius} if state["poison_position"] is not None else None,
        "agent": {
            "x": state["agent_position"][0],  # type: ignore[index]
            "y": state["agent_position"][1],  # type: ignore[index]
            "heading": state["heading"],
        },
        "fruit": {
            "x": state["fruit_position"][0],  # type: ignore[index]
            "y": state["fruit_position"][1],  # type: ignore[index]
            "radius": config.fruit_radius,
        },
        "distance_to_target": state["distance_to_target"],
        "sensors": state["sensors"],
        "arena": {"width": config.arena_width, "height": config.arena_height},
        "observation": session.observation.tolist(),  # type: ignore[union-attr]
        "controller": session.controller,
    }


from training_api import router as training_router

app.include_router(training_router)

dashboard_dist = Path(__file__).resolve().parent / "dashboard" / "dist"
if dashboard_dist.exists():
    app.mount("/", StaticFiles(directory=dashboard_dist, html=True), name="dashboard")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("dashboard_api:app", host="127.0.0.1", port=8000, reload=False)
