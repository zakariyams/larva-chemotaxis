"""Persistent training jobs. One isolated CPU worker at a time per API process."""
from dataclasses import asdict
from importlib.util import find_spec
import csv
import shutil
import subprocess
import os
import sys
from threading import RLock
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from typing import Literal

from rl import experiment_store as store
from rl.grading import grade_runs
from rl.ppo_training import CONNECTOME_AGENTS, TrainingConfig, architecture_label, initial_status, tie_odor_pair

MAX_BATCH_RUNS = 20

router = APIRouter(prefix="/api/training")
lock = RLock()
workers: dict[str, subprocess.Popen] = {}


def process_alive(pid: int | None) -> bool:
    """Read process liveness; access denied means unknown, never proof of death."""
    if pid is None:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() != 87  # invalid PID; denied is inconclusive
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # POSIX liveness check only; never used on Windows.
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_metadata(directory):
    """Read-only facts from config.json used to pick runs for arena replay."""
    try:
        manifest = store.read_json(directory / "config.json")
    except (OSError, ValueError):
        return {}
    from dashboard_api import EnvironmentConfigPayload
    training = manifest.get("training", {})
    environment = manifest.get("environment")
    return {
        "agent": manifest.get("agent", "ppo_mlp"),
        # Runs created before the sensory stage existed fed raw odor to the MLP.
        "sensory_transform": training.get("sensory_transform", "linear"),
        "training_seed": training.get("seed"),
        "environment": EnvironmentConfigPayload.from_environment_config(environment) if environment else None,
    }


def run_snapshot(path):
    """GET is read-only, even when another server owns the worker."""
    state = store.read_json(path)
    if state["status"] not in store.ACTIVE:
        return state
    worker = workers.get(state["id"])
    alive = worker.poll() is None if worker is not None else process_alive(
        state.get("worker_pid") or state.get("server_pid"))
    if not alive:
        # The process may have just written a terminal status before exiting.
        state = store.read_json(path)
        if state["status"] in store.ACTIVE:
            state = {**state, "status": "interrupted",
                     "message": "The training process exited before reporting completion. Saved artifacts are retained."}
    return state


class TrainingPayload(BaseModel):
    environment: dict
    total_timesteps: int = Field(100_000, ge=1024, le=10_000_000)
    seed: int = Field(42, ge=0, lt=1_000_000)
    evaluation_episodes: int = Field(50, ge=1, le=1000)
    # Several seeds train one after another in a single worker process.
    seeds: list[int] | None = Field(None, min_length=1, max_length=10)
    # "both" trains a raw-odor and a log-odor run for every seed.
    sensory_transform: Literal["log", "linear", "both"] = "log"
    agent: Literal["ppo_mlp", "ppo_bio", "ppo_random_graph", "dqn_mlp"] = "ppo_mlp"


def get_directory(run_id):
    try:
        return store.run_path(run_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/runs")
def list_runs():
    with lock:
        runs = []
        for path in store.RUNS.glob("*/status.json"):
            runs.append({**run_snapshot(path), **run_metadata(path.parent)})
        runs = grade_runs(runs)
        return {"available": find_spec("stable_baselines3") is not None,
                "runs": sorted(runs, key=lambda x: x["created_at"], reverse=True)}


@router.post("/runs", status_code=201)
def start_run(payload: TrainingPayload):
    """Queue one or more runs (seeds x sensory inputs) in one isolated worker."""
    from dashboard_api import EnvironmentConfigPayload
    with lock:
        if any(process.poll() is None for process in workers.values()):
            raise HTTPException(409, "A training worker is already running.")
        if any(run_snapshot(path)["status"] in store.ACTIVE for path in store.RUNS.glob("*/status.json")):
            raise HTTPException(409, "A training run is already active in this project.")
        if find_spec("stable_baselines3") is None:
            raise HTTPException(503, "Install project requirements to enable training.")
        if payload.agent in CONNECTOME_AGENTS:
            from agents.catalog import MISSING_DATA, connectome_data_available
            if not connectome_data_available():
                raise HTTPException(422, MISSING_DATA)
        seeds = list(dict.fromkeys(payload.seeds or [payload.seed]))
        transforms = ["linear", "log"] if payload.sensory_transform == "both" else [payload.sensory_transform]
        if len(seeds) * len(transforms) > MAX_BATCH_RUNS:
            raise HTTPException(422, f"At most {MAX_BATCH_RUNS} runs per batch.")
        try:
            config = EnvironmentConfigPayload(**payload.environment).to_environment_config()
            if config.observation_mode != "odor":
                raise ValueError("Select Bilateral odor and Apply & reset before training.")
            plans = [TrainingConfig(total_timesteps=payload.total_timesteps, seed=seed,
                                    evaluation_episodes=payload.evaluation_episodes, sensory_transform=transform,
                                    agent=payload.agent)
                     for transform in transforms for seed in seeds]
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        batch_id = uuid4().hex
        directories, states = [], []
        for index, settings in enumerate(plans):
            run_id = uuid4().hex
            directory = store.RUNS / run_id
            directory.mkdir(parents=True)
            store.write_json(directory / "config.json", {"experiment": "dashboard", "agent": payload.agent,
                             "environment": asdict(tie_odor_pair(config, settings.seed)),
                             "training": asdict(settings), "architecture": architecture_label(settings), "device": "cpu"})
            state = initial_status(run_id, settings)
            state.update(managed_by_api=True, server_pid=os.getpid(), batch_id=batch_id,
                         batch_index=index, batch_size=len(plans))
            store.write_json(directory / "status.json", state)
            directories.append(directory)
            states.append(state)
        try:
            with (directories[0] / "worker.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "experiments.train_ppo", "--run-dir", *map(str, directories)],
                    cwd=store.ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        except OSError as exc:
            for directory, state in zip(directories, states):
                state.update(status="failed", message=str(exc))
                store.write_json(directory / "status.json", state)
            raise HTTPException(500, "Could not start training worker.") from exc
        workers[states[0]["id"]] = process
        for directory, state in zip(directories, states):
            state["worker_pid"] = process.pid
            store.write_json(directory / "status.json", state)
        return {"batch_id": batch_id, "runs": states}


def batch_members(state):
    if not state.get("batch_id"):
        return []
    members = []
    for path in store.RUNS.glob("*/status.json"):
        try:
            other = store.read_json(path)
        except (OSError, ValueError):
            continue
        if other.get("batch_id") == state["batch_id"]:
            members.append((path.parent, other))
    return members


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: str):
    """Stop this run; in a batch, also cancel the runs still waiting."""
    directory = get_directory(run_id)
    (directory / "STOP").touch()
    for member, state in batch_members(store.read_json(directory / "status.json")):
        if state["status"] in store.ACTIVE:
            (member / "STOP").touch()
    return {"message": "Stop requested. Waiting for the worker to save its checkpoint."}


RESUMABLE = {"interrupted", "stopped", "failed"}


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: str):
    """Continue an interrupted, stopped or failed run from its last checkpoint, then evaluate."""
    with lock:
        directory = get_directory(run_id)
        snapshot = run_snapshot(directory / "status.json")
        if snapshot["status"] not in RESUMABLE:
            raise HTTPException(409, f"Only interrupted, stopped or failed runs can be resumed (this one is {snapshot['status']}).")
        if not (directory / "model.zip").is_file():
            raise HTTPException(409, "This run has no saved checkpoint to resume from.")
        if any(process.poll() is None for process in workers.values()) or any(
                run_snapshot(path)["status"] in store.ACTIVE for path in store.RUNS.glob("*/status.json")):
            raise HTTPException(409, "Another training run is active. Wait for it or stop it first.")
        if find_spec("stable_baselines3") is None:
            raise HTTPException(503, "Install project requirements to enable training.")
        (directory / "STOP").unlink(missing_ok=True)
        state = store.read_json(directory / "status.json")
        state.update(status="queued", message="Resuming from the last checkpoint.", managed_by_api=True,
                     server_pid=os.getpid())
        store.write_json(directory / "status.json", state)
        try:
            with (directory / "worker.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "experiments.train_ppo", "--resume", "--run-dir", str(directory)],
                    cwd=store.ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        except OSError as exc:
            state.update(status="failed", message=str(exc))
            store.write_json(directory / "status.json", state)
            raise HTTPException(500, "Could not start training worker.") from exc
        workers[run_id] = process
        state["worker_pid"] = process.pid
        store.write_json(directory / "status.json", state)
        return state


def remove_run_directory(directory):
    from dashboard_api import forget_policy
    forget_policy(directory)
    try:
        shutil.rmtree(directory)
    except OSError as exc:
        raise HTTPException(409, f"Could not delete {directory.name}: a file is in use. Try again.") from exc


@router.delete("/runs/{run_id}")
def delete_run(run_id: str):
    with lock:
        directory = get_directory(run_id)
        if run_snapshot(directory / "status.json")["status"] in store.ACTIVE:
            raise HTTPException(409, "Stop this run before deleting it.")
        remove_run_directory(directory)
        return {"deleted": 1}


@router.delete("/runs")
def delete_all_runs():
    with lock:
        paths = list(store.RUNS.glob("*/status.json"))
        if any(run_snapshot(path)["status"] in store.ACTIVE for path in paths):
            raise HTTPException(409, "Stop the active training run before clearing all runs.")
        for path in paths:
            remove_run_directory(path.parent)
        return {"deleted": len(paths)}


@router.get("/runs/{run_id}/curve")
def learning_curve(run_id: str, window: int = 50, points: int = 150):
    """Rolling training success and reward over the whole run, downsampled."""
    directory = get_directory(run_id)
    window, points = max(1, min(window, 500)), max(10, min(points, 500))
    path = directory / "episodes.csv"
    rows = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as file:
            for record in csv.DictReader(file):
                # The worker may be appending the last line right now; skip partial rows.
                if record.get("success") not in ("True", "False"):
                    continue
                try:
                    rows.append((int(record["timesteps"]), float(record["reward"]), record["success"] == "True"))
                except (KeyError, TypeError, ValueError):
                    continue
    curve, reward_sum, success_sum = [], 0.0, 0
    for index, (timesteps, reward, success) in enumerate(rows):
        reward_sum += reward
        success_sum += success
        if index >= window:
            reward_sum -= rows[index - window][1]
            success_sum -= rows[index - window][2]
        n = min(index + 1, window)
        curve.append({"t": timesteps, "success": success_sum / n, "reward": reward_sum / n})
    if len(curve) > points:
        step = (len(curve) - 1) / (points - 1)
        curve = [curve[round(i * step)] for i in range(points)]
    return {"window": window, "episodes": len(rows), "points": curve}


@router.get("/runs/{run_id}/files/{name}")
def download_artifact(run_id: str, name: str):
    allowed = {"config.json", "status.json", "versions.json", "model.zip", "episodes.csv", "evaluation.json", "worker.log", "error.log"}
    if name not in allowed:
        raise HTTPException(404, "Unknown artifact.")
    path = get_directory(run_id) / name
    if not path.is_file():
        raise HTTPException(404, "Artifact is not available yet.")
    return FileResponse(path, filename=f"{run_id}-{name}")
