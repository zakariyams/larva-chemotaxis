from fastapi.testclient import TestClient

from dashboard_api import app


client = TestClient(app)


def test_dashboard_session_lifecycle() -> None:
    created = client.post(
        "/api/sessions",
        json={"arena_width": 14, "arena_height": 8, "max_steps": 10, "seed": 9},
    )
    assert created.status_code == 201
    snapshot = created.json()
    session_id = snapshot["session_id"]
    assert snapshot["arena"] == {"width": 14.0, "height": 8.0}
    assert snapshot["step"] == 0

    stepped = client.post(f"/api/sessions/{session_id}/step", json={"action": 1})
    assert stepped.status_code == 200
    assert stepped.json()["step"] == 1
    assert stepped.json()["last_action"] == 1

    reset = client.post(f"/api/sessions/{session_id}/reset", json={"seed": 9})
    assert reset.status_code == 200
    assert reset.json()["episode"] == 2
    assert reset.json()["step"] == 0

    deleted = client.delete(f"/api/sessions/{session_id}")
    assert deleted.status_code == 204


def test_dashboard_rejects_impossible_fruit_radius() -> None:
    response = client.post(
        "/api/sessions",
        json={"arena_width": 4, "arena_height": 4, "fruit_radius": 2},
    )
    assert response.status_code == 422


def test_dashboard_reports_poison_separately_from_fruit() -> None:
    from dashboard_api import _sessions

    created = client.post("/api/sessions", json={"receptor_channels": 21, "poison_enabled": True, "seed": 3})
    assert created.status_code == 201
    snapshot = created.json()
    assert snapshot["poison"] is not None and len(snapshot["observation"]) == 42
    env = _sessions[snapshot["session_id"]].env
    env._state.agent_position = env._state.poison_position.copy()
    stepped = client.post(f"/api/sessions/{snapshot['session_id']}/step", json={"action": 1}).json()
    assert stepped["done"] and stepped["poisoned"] and not stepped["target_reached"]
    assert stepped["last_reward"] == -5.0
    assert client.post("/api/sessions", json={"poison_enabled": True}).status_code == 422   # needs channels
