"""0.4.14: where there is no systemd user manager (a container), the daily device-clip sync says so
plainly and gives the cron line, instead of a raw "No such file or directory: 'systemctl'"."""

import subprocess

import pytest

from wakesmith import jobs


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "data" / "projects"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path


def test_no_systemctl_means_no_user_manager(monkeypatch):
    monkeypatch.setattr(jobs.shutil, "which", lambda name: None)
    assert jobs.systemd_user_manager() is False
    assert jobs._systemd_user() is False


def test_a_systemctl_that_fails_to_run_means_none(monkeypatch):
    monkeypatch.setattr(jobs.shutil, "which", lambda name: "/usr/bin/" + name)

    def boom(*a, **kw):
        raise subprocess.TimeoutExpired("systemctl", 10)

    monkeypatch.setattr(jobs.subprocess, "run", boom)
    assert jobs.systemd_user_manager() is False


def test_a_running_manager_counts(monkeypatch):
    monkeypatch.setattr(jobs.shutil, "which", lambda name: "/usr/bin/" + name)
    out = subprocess.CompletedProcess([], 1, stdout="degraded\n", stderr="")
    monkeypatch.setattr(jobs.subprocess, "run", lambda *a, **kw: out)
    assert jobs.systemd_user_manager() is True


def test_the_page_says_so_and_refuses_to_turn_it_on(home, monkeypatch):
    from fastapi.testclient import TestClient

    from wakesmith.web.server import create_app

    monkeypatch.setattr(jobs, "systemd_user_manager", lambda: False)
    c = TestClient(create_app(), base_url="http://localhost")
    s = c.get("/api/clips-schedule").json()
    assert s["systemd"] is False and s["installed"] is False
    assert "cron" in s["no_systemd"] and "wakesmith clips sync-all" in s["no_systemd"]
    r = c.put("/api/clips-schedule", json={"on": True, "at": "03:30"})
    assert r.status_code == 400 and "systemd user manager" in r.json()["detail"]
    assert "Errno" not in r.json()["detail"]
    r = c.put("/api/clips-schedule", json={"on": False})
    assert r.status_code == 200 and r.json()["installed"] is False


def test_the_command_line_says_so(home, monkeypatch):
    from typer.testing import CliRunner

    from wakesmith.cli import app

    monkeypatch.setattr(jobs, "systemd_user_manager", lambda: False)
    r = CliRunner().invoke(app, ["clips", "schedule", "--at", "04:00"])
    assert r.exit_code == 1 and "cron" in r.output and "Errno" not in r.output
    r = CliRunner().invoke(app, ["clips", "schedule", "--status"])
    assert r.exit_code == 0 and "off" in r.output and "cron" in r.output


def test_the_page_disables_the_control():
    from pathlib import Path

    page = (Path(jobs.__file__).parent / "web" / "index.html").read_text()
    assert 'sc.systemd === false ? `<span class="hint">${esc(sc.no_systemd)}' in page
    assert "sc.systemd !== false" in page
