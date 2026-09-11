"""Small persistent run store shared by the API, CLI and isolated worker."""
import json
import os
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
ACTIVE = {"queued", "training", "evaluating"}


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_path(run_id: str) -> Path:
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Invalid run ID.")
    path = RUNS / run_id
    if not (path / "status.json").is_file():
        raise FileNotFoundError("Unknown training run.")
    return path
