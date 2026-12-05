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
