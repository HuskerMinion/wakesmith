"""Who's speaking in device clips (rounds.set_speakers and its API): a name per clip, recorded for tools
that tell voices apart, cleared with null or "", kept through relabeling; training doesn't use it."""

import pytest
from fastapi.testclient import TestClient

from wakesmith import project as projects
from wakesmith import rounds


@pytest.fixture
def word(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "data" / "projects"))
    p = projects.create("hey jarvis", "hj")
    clips = [
        {
            "id": f"kitchen/c{i}.wav",
            "device": "kitchen",
            "at": f"2026-11-0{i + 1}T10:00:00Z",
            "model": "hey_jarvis",
            "score": 0.9,
            "kind": "wake",
            "file": "",
            "text": "hey jarvis",
            "suggestion": "wake",
            "label": "wake",
        }
        for i in range(3)
    ]
    rounds._save(p, clips)
    return p


def test_set_clear_and_ignore_unknown(word):
    n = rounds.set_speakers(
        word, {"kitchen/c0.wav": "  Sam   Lee ", "kitchen/c1.wav": "x" * 99, "nope": "A"}
    )
    assert n == 2
    c = {x["id"]: x for x in rounds.load(word)}
    assert c["kitchen/c0.wav"]["speaker"] == "Sam Lee"
    assert c["kitchen/c1.wav"]["speaker"] == "x" * rounds.SPEAKER_MAX
    assert "speaker" not in c["kitchen/c2.wav"]
    rounds.set_speakers(word, {"kitchen/c0.wav": None, "kitchen/c1.wav": ""})
    assert all("speaker" not in x for x in rounds.load(word))


def test_kept_through_labels_and_bad_value(word):
    rounds.set_speakers(word, {"kitchen/c0.wav": "someone else"})
    rounds.label(word, {"kitchen/c0.wav": "not_wake"})
    c = next(x for x in rounds.load(word) if x["id"] == "kitchen/c0.wav")
    assert (c["label"], c["speaker"]) == ("not_wake", "someone else")
    with pytest.raises(ValueError):
        rounds.set_speakers(word, {"kitchen/c0.wav": 5})


def test_speaker_order(word):
    assert rounds.speaker_order(word) == []
    word.path("devices", "speaker_order.txt").write_text(
        "id\tgroup\twhy\nkitchen/c2.wav\tg1\tconfident\n# note\n\nkitchen/c0.wav\nkitchen/c2.wav\n"
    )
    assert rounds.speaker_order(word) == ["kitchen/c2.wav", "kitchen/c0.wav"]


def test_api(word):
    from wakesmith.web import server

    tok = "ui-token-for-the-page-0123"
    with TestClient(server.create_app(tok), base_url="http://localhost") as t:
        t.cookies.set("wakesmith_token", tok)
        r = t.post(
            "/api/projects/hj/devices/speakers", json={"speakers": {"kitchen/c2.wav": "Alex"}}
        )
        assert r.status_code == 200 and r.json() == {"changed": 1}
        assert (
            t.post("/api/projects/hj/devices/speakers", json={"speakers": ["x"]}).status_code == 400
        )
        assert (
            t.post(
                "/api/projects/hj/devices/speakers", json={"speakers": {"kitchen/c2.wav": 3}}
            ).status_code
            == 400
        )
        clips = t.get("/api/projects/hj/devices").json()["clips"]
        assert next(x for x in clips if x["id"] == "kitchen/c2.wav")["speaker"] == "Alex"


def test_audio_level_for_listening(word):
    import io

    import numpy as np
    import soundfile as sf

    from wakesmith.web import server

    f = word.path("devices", "inbox", "kitchen", "c0.wav")
    f.parent.mkdir(parents=True)
    quiet = (0.003 * np.sin(np.arange(16000) / 5)).astype(np.float32)  # about -50 dBFS
    sf.write(f, quiet, 16000, subtype="PCM_16")
    before = f.read_bytes()
    tok = "ui-token-for-the-page-0123"
    with TestClient(server.create_app(tok), base_url="http://localhost") as t:
        t.cookies.set("wakesmith_token", tok)
        url = "/api/projects/hj/devices/audio?id=kitchen/c0.wav"
        raw = sf.read(io.BytesIO(t.get(url).content), dtype="float32")[0]
        up = sf.read(io.BytesIO(t.get(url + "&level=1").content), dtype="float32")[0]
    assert abs(np.abs(raw).max() - 0.003) < 1e-3
    assert (
        0.09 < np.abs(up).max() < 0.1
    )  # +30 dB at most: 0.003 -> ~0.095, not all the way to -3 dBFS
    assert f.read_bytes() == before  # the file itself is never changed


def test_audio_refuses_ids_outside_one_folder_level_and_unreadable_clips(word):
    from wakesmith.web import server

    inbox = word.path("devices", "inbox", "kitchen")
    (inbox / "sub").mkdir(parents=True)
    (inbox / "sub" / "x.json").write_text("{}")
    (inbox / "bad.wav").write_bytes(b"not audio")
    for cid in (
        "kitchen/sub/x.json",
        "kitchen/../kitchen/bad.wav",
        "kitchen/x.json",
        "/etc/passwd",
    ):
        with pytest.raises(ValueError):
            rounds.file(word, cid)
    tok = "ui-token-for-the-page-0123"
    with TestClient(server.create_app(tok), base_url="http://localhost") as t:
        t.cookies.set("wakesmith_token", tok)
        for q in (
            "id=kitchen/sub/x.json",
            "id=kitchen/sub/x.json&level=1",
            "id=kitchen/bad.wav&level=1",
        ):
            assert t.get(f"/api/projects/hj/devices/audio?{q}").status_code == 404


def test_a_legacy_id_without_a_device_can_be_deleted_and_isnt_transcribed(word):
    clips = rounds.load(word)
    clips.append({**clips[0], "id": "/old.wav", "text": None})
    rounds._save(word, clips)

    def whisper(files):
        assert all(f.name != "old.wav" for f in files)
        return ["hey jarvis"] * len(files)

    rounds.transcribe(word, whisper=whisper)
    rounds.delete_clips(word, ["/old.wav"])
    assert "/old.wav" not in {c["id"] for c in rounds.load(word)}


def test_using_the_clips_waits_for_a_running_job(word, monkeypatch):
    from wakesmith.web import server

    monkeypatch.setattr(server.jobs, "busy", lambda p: True)
    tok = "ui-token-for-the-page-0123"
    with TestClient(server.create_app(tok), base_url="http://localhost") as t:
        t.cookies.set("wakesmith_token", tok)
        r = t.post("/api/projects/hj/devices/apply", json={"holdout_from": "2026-11-02"})
    assert r.status_code == 409 and not word.path("devices", "round.json").exists()


def test_the_command_line_apply_waits_for_a_running_job_too(word, monkeypatch):
    from typer.testing import CliRunner

    from wakesmith import cli, jobs

    monkeypatch.setattr(jobs, "busy", lambda p: True)
    r = CliRunner().invoke(cli.app, ["clips", "apply", "hj", "--holdout-from", "2026-11-02"])
    assert r.exit_code == 1 and not word.path("devices", "round.json").exists()


def test_the_training_refresh_leaves_rows_it_did_not_write_alone(word):
    import csv

    rounds.apply(word, "2026-11-02")
    d = word.path("devices", "pos")
    with open(d / "labels.csv", "a", newline="") as f:  # edited by hand
        csv.writer(f).writerow(["../../project.yaml", "", "", "", "", ""])
    (d / "HELDOUT.txt").write_text("# x\nkitchen/c1.wav\n")  # so something changes
    assert rounds.refresh_takes(word)
    assert word.path("project.yaml").exists()
    assert "../../project.yaml" in (d / "labels.csv").read_text()
    assert not list(d.glob("*.part"))
