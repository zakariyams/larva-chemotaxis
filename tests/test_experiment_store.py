"""Atomic JSON writes survive transient Windows file locks."""
import os

import pytest

from rl import experiment_store as store


def test_write_json_retries_transient_permission_errors(tmp_path, monkeypatch):
    real_replace = os.replace
    failures = {"left": 3}

    def flaky_replace(src, dst):
        if failures["left"]:
            failures["left"] -= 1
            raise PermissionError("[WinError 5] Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(store.os, "replace", flaky_replace)
    monkeypatch.setattr(store.time, "sleep", lambda seconds: None)
    store.write_json(tmp_path / "status.json", {"status": "training"})
    assert store.read_json(tmp_path / "status.json") == {"status": "training"}
    assert not list(tmp_path.glob("*.tmp"))


def test_write_json_gives_up_and_cleans_up(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr(store.os, "replace", locked)
    monkeypatch.setattr(store.time, "sleep", lambda seconds: None)
    with pytest.raises(PermissionError):
        store.write_json(tmp_path / "status.json", {"status": "training"}, attempts=3)
    assert not list(tmp_path.glob("*.tmp"))
