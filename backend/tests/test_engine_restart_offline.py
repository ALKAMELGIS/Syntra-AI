"""Restart engine: only for an engine run by run-engine.bat, only from this computer."""
from fastapi.testclient import TestClient


def test_restart_refused_unless_supervised_and_local(monkeypatch):
    from app import main
    exits = []
    monkeypatch.setattr(main.os, "_exit", exits.append)
    c = TestClient(main.app)
    monkeypatch.delenv("SYNTRA_SUPERVISED", raising=False)
    assert c.get("/api/health").json()["restart"] is False
    assert c.post("/api/engine/restart").status_code == 409
    monkeypatch.setenv("SYNTRA_SUPERVISED", "1")
    monkeypatch.setenv("SYNTRA_ALLOW_ENV_ACTIONS", "0")
    assert c.get("/api/health").json()["restart"] is True
    assert c.post("/api/engine/restart").status_code == 403
    assert exits == []


def test_restart_exits_with_the_restart_code(monkeypatch):
    import threading

    from app import main
    exits = []
    monkeypatch.setattr(main.os, "_exit", exits.append)
    monkeypatch.setattr(threading, "Timer", lambda s, f: type("T", (), {"start": lambda self: f()})())
    monkeypatch.setenv("SYNTRA_SUPERVISED", "1")
    monkeypatch.setenv("SYNTRA_ALLOW_ENV_ACTIONS", "1")
    r = TestClient(main.app).post("/api/engine/restart")
    assert r.status_code == 200 and exits == [main.RESTART_CODE]


def test_a_run_can_be_stopped_between_tiles():
    import pytest

    from app.api import predict
    from app.core.jobs import get_store
    c = TestClient(main_app())
    get_store().create(predict.KIND, job_id="stop-me", model_id="x", status="processing")
    r = c.post("/api/predict/stop-me/stop")
    assert r.status_code == 200 and r.json()["status"] == "stopping"
    with pytest.raises(predict.RunStopped):
        predict._check_stop("stop-me")
    assert c.post("/api/predict/nope/stop").status_code == 404
    predict._STOP.discard("stop-me")


def main_app():
    from app.main import app
    return app


def test_owners_named_in_the_env_need_no_credits(monkeypatch):
    from app.core import auth
    store = auth.get_auth_store()
    store.create("first@example.com", "First", "a-long-password-1")          # the first account is the owner
    u = store.create("second@example.com", "Second", "a-long-password-2")
    assert not store.get(u.id).is_admin
    monkeypatch.setenv("SYNTRA_OWNERS", "first@example.com, SECOND@example.com")
    assert auth.promote_owners(store) == ["second@example.com"]
    assert store.get(u.id).is_admin
    assert auth.promote_owners(store) == []


def test_a_finished_run_can_be_deleted_for_good():
    from app.core.config import settings
    from app.core.jobs import get_store
    c = TestClient(main_app())
    get_store().create("predict", job_id="gone-1", model_id="x", status="completed")
    d = settings.RESULTS_DIR / "gone-1"
    d.mkdir(parents=True, exist_ok=True)
    (d / "x.geojson").write_text("{}")
    get_store().create("predict", job_id="busy-1", model_id="x", status="processing")
    assert c.delete("/api/jobs/busy-1").status_code == 409
    r = c.delete("/api/jobs/gone-1")
    assert r.status_code == 200 and not d.exists() and get_store().get("gone-1") is None
    assert c.delete("/api/jobs/..").status_code in (400, 404, 405)


def test_the_github_pages_interface_may_call_this_engine():
    c = TestClient(main_app())
    o = "https://alkamelgis.github.io"
    r = c.options("/api/health", headers={"Origin": o, "Access-Control-Request-Method": "GET",
                                           "Access-Control-Request-Private-Network": "true"})
    assert r.headers.get("access-control-allow-origin") == o
    assert r.headers.get("access-control-allow-private-network") == "true"
    assert c.get("/api/health", headers={"Origin": o}).headers.get("access-control-allow-origin") == o
