"""Integration tests for Flask web app, auth, advisory flow, feedback, and live server."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from app import create_app


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_app.db"
    app = create_app(
        {
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{db_file.as_posix()}",
            "CSRF_ENABLED": False,
        }
    )
    with app.test_client() as c:
        yield c


def _register_and_login(client) -> None:
    resp = client.post(
        "/register",
        data={"name": "Farmer Ravi", "email": "ravi@example.com", "password": "password123"},
        follow_redirects=True,
    )
    assert resp.status_code == 200


def test_auth_and_dashboard_protection(client) -> None:
    r_dash = client.get("/dashboard", follow_redirects=False)
    assert r_dash.status_code == 302
    assert "/login" in r_dash.headers["Location"]

    _register_and_login(client)
    client.get("/logout", follow_redirects=True)

    bad_login = client.post(
        "/login",
        data={"email": "ravi@example.com", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401


def test_advisory_flow_3_locations_stale_validation_feedback_history(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register_and_login(client)

    # Bad soil input -> 400 validation error
    bad_soil = client.post(
        "/dashboard",
        data={"location_id": "ooty", "N": "90", "P": "42", "K": "43", "ph": "1.0"},
    )
    assert bad_soil.status_code == 400
    assert b"Soil pH" in bad_soil.data

    # Simulate API outage -> stale/offline badge still renders advisory
    def fail_get(*args, **kwargs):
        raise requests.ConnectionError("Offline test")

    monkeypatch.setattr(requests, "get", fail_get)

    for loc_id in ["coimbatore", "ooty", "kodaikanal"]:
        resp = client.post(
            "/dashboard",
            data={"location_id": loc_id, "N": "90", "P": "42", "K": "43", "ph": "6.0"},
            follow_redirects=True,
        )
        assert resp.status_code == 200
        assert b"Stale/Offline" in resp.data

    # Feedback on advice #1
    fb_resp = client.post(
        "/advice/1/feedback",
        data={"helpful": "yes", "comment": "Very clear SHAP sentences"},
        follow_redirects=True,
    )
    assert fb_resp.status_code == 200
    assert b"Very clear SHAP sentences" in fb_resp.data

    # History & Print
    hist = client.get("/history")
    assert hist.status_code == 200
    assert b"Coimbatore" in hist.data

    pr = client.get("/advice/1/print")
    assert pr.status_code == 200
    assert b"Farm Advisory Report" in pr.data


def test_performance_how_it_works_and_api_endpoints(client) -> None:
    perf = client.get("/performance")
    assert perf.status_code == 200
    assert b"Crop Recommendation Baselines" in perf.data
    assert b"Slope-Aware DQN Irrigation" in perf.data

    how = client.get("/how-it-works")
    assert how.status_code == 200
    assert b"Algorithm 1" in how.data

    health = client.get("/api/health").get_json()
    assert health["status"] == "ok"
    assert health["models_loaded"] is True

    locs = client.get("/api/locations").get_json()
    assert len(locs) == 7


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_live_subprocess_server() -> None:
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"from app import create_app; create_app().run(host='127.0.0.1', port={port}, debug=False, use_reloader=False)",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        for _ in range(30):
            try:
                r = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=2)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.3)
        assert ready, "Live Flask subprocess did not become ready in time."
        r_home = requests.get(f"http://127.0.0.1:{port}/", timeout=5)
        assert r_home.status_code == 200
        assert b"HillAgri Advisor" in r_home.content
    finally:
        proc.terminate()
        proc.wait(timeout=5)
