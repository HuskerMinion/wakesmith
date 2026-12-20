"""The second-stage verifier's window and model plumbing (verifier.py), without training data."""

import numpy as np
import pytest

from wakesmith import devicefront
from wakesmith import verifier as vf


def test_to_int8_matches_device_scaling():
    # the device front end's last step: uint16 log energy -> int8, the same formula
    raw = np.arange(0, 2000, 7, dtype=np.uint16)
    want = np.clip((raw.astype(np.int32) * 256 + 333) // 666 - 128, -128, 127)
    assert np.array_equal(vf.to_int8(raw), want.astype(np.int8))
    assert vf.to_int8(np.array([0], np.uint16))[0] == -128
    assert vf.to_int8(np.array([65535], np.uint16))[0] == 127


def test_zserge_features_are_device_int8():
    audio = (np.random.default_rng(0).normal(0, 3000, 16000)).astype(np.int16)
    f = vf.features(audio, "zserge")
    assert f.dtype == np.int8 and f.shape[1] == vf.CHANNELS
    assert np.array_equal(f, devicefront.features(audio))


def test_smoothed_and_fire_frame():
    probs = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], np.float32)
    s = vf.smoothed(probs)
    assert len(s) == len(probs) - vf.SMOOTH + 1
    assert s[-1] == pytest.approx(1.0)
    # first smoothed score >= 0.6 is index 3 (three ones of five): frames up to first + (3 + 4) * stride
    assert vf.fire_frame(s, 0.6, first=10, stride=3) == 10 + 7 * 3
    assert vf.fire_frame(s, 1.5, first=10, stride=3) is None
    assert len(vf.smoothed(np.zeros(3, np.float32))) == 0


def test_window_pads_before_and_after():
    feats = np.arange(100 * vf.CHANNELS).reshape(100, vf.CHANNELS) % 200 - 100
    feats = feats.astype(np.int8)
    w = vf.window(feats, 50)  # starts before the clip and runs past its end
    assert w.shape == (vf.STORE_FRAMES, vf.CHANNELS)
    end = 50 + vf.STORE_FRAMES - vf.WINDOW_FRAMES
    start = end - vf.STORE_FRAMES
    assert np.array_equal(w[-start], feats[0])  # the clip's first frame where it starts
    assert np.array_equal(w[0], feats[0])  # repeated before it
    late = vf.window(feats, 95)  # runs 15 frames past the clip's end
    quiet = feats[np.argmin(feats.astype(np.int32).sum(1))]
    assert np.array_equal(late[-1], quiet)  # its quietest frame after its end
    assert np.array_equal(late[-16], feats[-1])


def test_device_crop_ends_after_frames_past_the_fire():
    stored = np.zeros((2, vf.STORE_FRAMES, vf.CHANNELS), np.int8)
    # stored row r is frame fire + (r - (STORE - (STORE - WINDOW))) ... mark the fire frame's row
    fire_row = vf.STORE_FRAMES - (vf.STORE_FRAMES - vf.WINDOW_FRAMES)  # rows after it: 0.2 s
    stored[:, fire_row - 1] = 7  # the last frame at the fire
    crop = vf.device_crop(stored)
    assert crop.shape == (2, vf.WINDOW_FRAMES, vf.CHANNELS)
    assert (crop[0, -vf.AFTER_FRAMES - 1] == 7).all()


def test_net_takes_the_device_window():
    torch = pytest.importorskip("torch")
    net = vf.net().eval()
    x = torch.zeros((3, vf.WINDOW_FRAMES, vf.CHANNELS), dtype=torch.int8)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (3,)


def test_test_rejects():
    p = np.array([0.9, 0.8, 0.95, 0.1, 0.85, 0.2])
    y = np.array([1, 1, 1, 0, 0, 0])
    rejected, thr = vf.test_rejects(p, y, keep=1.0)
    assert thr == pytest.approx(0.8)
    assert rejected == pytest.approx(2 / 3)
    assert np.isnan(vf.test_rejects(p, np.zeros(6, int))[0])


@pytest.fixture
def proj(tmp_path, monkeypatch):
    from wakesmith import project

    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "data" / "projects"))
    return project.create("hey jarvis", negatives=["jarvis"])


def _built(p, source: bytes):
    """A built verifier for a wake word model whose bytes are `source` (no training)."""
    import hashlib
    import json

    d = vf.folder(p)
    d.mkdir(parents=True, exist_ok=True)
    (d / "verifier.tflite").write_bytes(b"verifier")
    sha = hashlib.sha256(source).hexdigest()
    (d / "verifier.json").write_text(
        json.dumps({"type": "verifier", "wake_model_sha256": sha, "source_model_sha256": sha})
    )
    (d / "report.json").write_text(json.dumps({"calls_kept_at_half": 0.95, "test_phrase": 20}))


def test_status_says_whether_it_fits(proj, tmp_path):
    model = tmp_path / "model.tflite"
    model.write_bytes(b"model one")
    assert vf.status(proj, model) is None
    _built(proj, b"model one")
    st = vf.status(proj, model)
    assert st["fits"] is True and st["calls_kept_at_half"] == 0.95 and st["bytes"] == 8
    model.write_bytes(b"model two")  # retrained: the verifier no longer fits
    assert vf.status(proj, model)["fits"] is False
    assert vf.status(proj, None)["fits"] is False


def test_export_names_the_exported_model(proj, tmp_path):
    import hashlib
    import json

    src = tmp_path / "trained.tflite"
    src.write_bytes(b"model one")
    out = tmp_path / "export"
    out.mkdir()
    wake = out / "hey_jarvis.tflite"
    wake.write_bytes(b"model one, tagged")  # the export's copy differs from the trained file
    _built(proj, b"model one")
    files = vf.export_to(proj, src, wake, out)
    assert [f.name for f in files] == ["hey_jarvis.verifier.tflite", "hey_jarvis.verifier.json"]
    m = json.loads(files[1].read_text())
    assert m["wake_model_sha256"] == hashlib.sha256(b"model one, tagged").hexdigest()
    assert m["model"] == "hey_jarvis.verifier.tflite" and m["wake_model"] == "hey_jarvis.tflite"
    src.write_bytes(b"model two")  # built for another model: left out
    assert vf.export_to(proj, src, wake, out) == []


def test_page_reports_and_refuses_without_a_model(proj):
    from fastapi.testclient import TestClient

    from wakesmith.web import server

    tok = "ui-token-for-the-page-0123"
    c = TestClient(server.create_app(tok), base_url="http://localhost")
    c.cookies.set("wakesmith_token", tok)
    assert c.get(f"/api/projects/{proj.name}").json()["verifier"] is None
    r = c.post(f"/api/projects/{proj.name}/verifier")
    assert r.status_code == 409 and "train the microWakeWord model first" in r.json()["detail"]


def test_an_exported_verifier_is_not_a_wake_word_model(tmp_path):
    from wakesmith import models

    d = tmp_path / "export" / "microwakeword"
    d.mkdir(parents=True)
    (d / "w.tflite").write_bytes(b"model")
    (d / "w.verifier.tflite").write_bytes(b"verifier")
    found = models._model_files(tmp_path / "export")
    assert [(k, f.name) for k, f in found] == [("mww", "w.tflite")]


def test_a_verifier_for_other_features_does_not_fit(proj, tmp_path):
    import json

    model = tmp_path / "model.tflite"
    model.write_bytes(b"model one")
    _built(proj, b"model one")
    m = json.loads((vf.folder(proj) / "verifier.json").read_text())
    m["frontend"] = "zserge"
    (vf.folder(proj) / "verifier.json").write_text(json.dumps(m))
    assert vf.status(proj, model, "zserge")["fits"] is True
    assert vf.status(proj, model, "tflm")["fits"] is False  # front end changed since training
    out = tmp_path / "out"
    out.mkdir()
    wake = out / "w.tflite"
    wake.write_bytes(b"model one, tagged")
    assert vf.export_to(proj, model, wake, out, "tflm") == []
    assert len(vf.export_to(proj, model, wake, out, "zserge")) == 2


def test_archive_removes_examples_a_stopped_training_left(proj):
    import os
    import time

    from wakesmith import archive

    vf.folder(proj).mkdir(parents=True, exist_ok=True)
    w = vf.folder(proj) / "windows.npz"
    w.write_bytes(b"x" * 100)
    (vf.folder(proj) / "verifier.tflite").write_bytes(b"verifier")
    # a fresh one may belong to a training running from the command line: left alone
    assert "verifier/windows.npz" not in {r["path"] for r in archive.plan(proj)["remove"]}
    old = time.time() - 2 * 86400
    os.utime(w, (old, old))
    got = {r["path"] for r in archive.plan(proj)["remove"]}
    assert "verifier/windows.npz" in got
    assert not any(g.endswith("verifier.tflite") for g in got)


def test_a_broken_manifest_is_left_out_of_the_export(proj, tmp_path):
    src = tmp_path / "trained.tflite"
    src.write_bytes(b"model one")
    _built(proj, b"model one")
    (vf.folder(proj) / "verifier.json").write_text('{"type": "verif')  # cut short
    assert vf.export_to(proj, src, tmp_path / "w.tflite", tmp_path) == []


def test_odd_manifests_and_reports_are_handled(proj, tmp_path):
    import json

    model = tmp_path / "model.tflite"
    model.write_bytes(b"model one")
    _built(proj, b"model one")
    (vf.folder(proj) / "report.json").write_text(json.dumps({"test_phrase": "<b>x</b>"}))
    assert vf.status(proj, model)["test_phrase"] is None  # numbers only reach the page
    (vf.folder(proj) / "verifier.json").write_text("[]")
    assert vf.status(proj, model) is None
    out = tmp_path / "out"
    out.mkdir()
    assert vf.export_to(proj, model, out / "w.tflite", out) == []


def test_page_still_shows_a_verifier_when_the_combined_model_cannot_load(proj, monkeypatch):
    from fastapi.testclient import TestClient

    from wakesmith import export
    from wakesmith.web import server

    def refuse(*a, **k):
        raise ValueError("the combined model has too many operators for a device")

    monkeypatch.setattr(export, "wake_model", refuse)
    monkeypatch.setattr(export, "use_combined", refuse)
    _built(proj, b"model one")
    tok = "ui-token-for-the-page-0123"
    c = TestClient(server.create_app(tok), base_url="http://localhost")
    c.cookies.set("wakesmith_token", tok)
    vf_info = c.get(f"/api/projects/{proj.name}").json()["verifier"]
    assert vf_info["fits"] is False and "too many operators" in vf_info["problem"]


def test_export_refuses_a_file_from_another_training(proj, tmp_path):
    import hashlib
    import json

    src = tmp_path / "trained.tflite"
    src.write_bytes(b"model one")
    _built(proj, b"model one")
    m = json.loads((vf.folder(proj) / "verifier.json").read_text())
    m["verifier_sha256"] = hashlib.sha256(b"an older verifier").hexdigest()
    (vf.folder(proj) / "verifier.json").write_text(json.dumps(m))
    out = tmp_path / "out"
    out.mkdir()
    assert vf.export_to(proj, src, out / "w.tflite", out) == []
    m["verifier_sha256"] = hashlib.sha256(b"verifier").hexdigest()
    m["first_stage_cutoff"] = None
    (vf.folder(proj) / "verifier.json").write_text(json.dumps(m))
    (out / "w.tflite").write_bytes(b"model one, tagged")
    files = vf.export_to(proj, src, out / "w.tflite", out)
    shipped = json.loads(files[1].read_text())
    assert "source_model_sha256" not in shipped and "first_stage_cutoff" not in shipped


def test_huge_numbers_in_a_report_do_not_break_the_page(proj, tmp_path):
    import json

    model = tmp_path / "model.tflite"
    model.write_bytes(b"model one")
    _built(proj, b"model one")
    (vf.folder(proj) / "report.json").write_text('{"test_phrase": ' + "9" * 30 + "}")
    assert vf.status(proj, model)["test_phrase"] == int("9" * 30)
    m = json.loads((vf.folder(proj) / "verifier.json").read_text())
    m.pop("verifier_sha256", None)  # a manifest from before it was recorded
    (vf.folder(proj) / "verifier.json").write_text(json.dumps(m))
    out = tmp_path / "out"
    out.mkdir()
    (out / "w.tflite").write_bytes(b"tagged")
    files = vf.export_to(proj, model, out / "w.tflite", out)
    assert "verifier_sha256" in json.loads(files[1].read_text())
