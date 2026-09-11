"""Persistent training jobs. One isolated CPU worker at a time per API process."""
from dataclasses import asdict
from importlib.util import find_spec
import subprocess
import os
import sys
from threading import RLock
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rl import experiment_store as store
from rl.ppo_training import TrainingConfig, initial_status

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
            runs.append(run_snapshot(path))
        return {"available": find_spec("stable_baselines3") is not None,
                "runs": sorted(runs, key=lambda x: x["created_at"], reverse=True)}


@router.post("/runs", status_code=201)
def start_run(payload: TrainingPayload):
    from dashboard_api import EnvironmentConfigPayload
    with lock:
        if any(process.poll() is None for process in workers.values()):
            raise HTTPException(409, "A training worker is already running.")
        if any(run_snapshot(path)["status"] in store.ACTIVE for path in store.RUNS.glob("*/status.json")):
            raise HTTPException(409, "A training run is already active in this project.")
        if find_spec("stable_baselines3") is None:
            raise HTTPException(503, "Install project requirements to enable PPO training.")
        try:
            config = EnvironmentConfigPayload(**payload.environment).to_environment_config()
            if config.observation_mode != "odor":
                raise ValueError("Select Bilateral odor and Apply & reset before training.")
            settings = TrainingConfig(total_timesteps=payload.total_timesteps, seed=payload.seed,
                                      evaluation_episodes=payload.evaluation_episodes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        run_id = uuid4().hex
        directory = store.RUNS / run_id
        directory.mkdir(parents=True)
        store.write_json(directory / "config.json", {"environment": asdict(config), "training": asdict(settings),
                         "architecture": "MlpPolicy: separate 64x64 Tanh actor and critic", "device": "cpu"})
        state = initial_status(run_id, settings)
        state.update(managed_by_api=True, server_pid=os.getpid())
        store.write_json(directory / "status.json", state)
        try:
            with (directory / "worker.log").open("w", encoding="utf-8") as log:
                workers[run_id] = subprocess.Popen(
                    [sys.executable, "-m", "experiments.train_ppo", "--run-dir", str(directory)],
                    cwd=store.ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        except OSError as exc:
            state.update(status="failed", message=str(exc))
            store.write_json(directory / "status.json", state)
            raise HTTPException(500, "Could not start training worker.") from exc
        return state


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: str):
    directory = get_directory(run_id)
    (directory / "STOP").touch()
    return {"message": "Stop requested. Waiting for the worker to save its checkpoint."}


@router.get("/runs/{run_id}/files/{name}")
def download_artifact(run_id: str, name: str):
    allowed = {"config.json", "status.json", "versions.json", "model.zip", "episodes.csv", "evaluation.json", "worker.log", "error.log"}
    if name not in allowed:
        raise HTTPException(404, "Unknown artifact.")
    path = get_directory(run_id) / name
    if not path.is_file():
        raise HTTPException(404, "Artifact is not available yet.")
    return FileResponse(path, filename=f"{run_id}-{name}")
