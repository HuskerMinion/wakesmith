"""0.4.14 device clips: each clip's kind and original file, the deleted-clips list, and removing the
original of a deleted clip from the Device upload folder (opt-in, rounds.delete_clips)."""

import io
import json
import wave
from pathlib import Path

import pytest

from wakesmith import inbox, rounds
from wakesmith import project as projects


def _wav(seconds=0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return buf.getvalue()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "data" / "projects"))
    return tmp_path


def _word(name, source, prefix="hey_jarvis", remove=False):
    p = projects.create("hey jarvis", name)
    p.devices.source, p.devices.model_prefix = str(source), prefix
    p.devices.remove_originals = remove
    p.save()
    return projects.load(p.dir)


def _clip(root: Path, kind="wake", i=0, sidecar_kind=True, model="hey_jarvis") -> Path:
    d = root / "kitchen" / kind
    d.mkdir(parents=True, exist_ok=True)
    name = f"20261118-0352{i:02d}-971-s1-p0.90-c0.85"
    meta = {"name": name, "device": "kitchen", "at": f"2026-11-18T03:52:{i:02d}Z", "model": model,
            "score": 0.9}  # fmt: skip
    if sidecar_kind:
        meta["kind"] = kind
    (d / f"{name}.wav").write_bytes(_wav())
    (d / f"{name}.json").write_text(json.dumps(meta))
    return d / f"{name}.wav"


def test_import_keeps_the_kind_and_the_original(home):
    src = home / "elsewhere"
    a = _clip(src, "wake", 0)
    b = _clip(src, "nearmiss", 1, sidecar_kind=False)  # the folder tells
    p = _word("w", src)
    rounds.import_folder(p, src, "hey_jarvis")
    got = {c["file"]: c["kind"] for c in rounds.load(p)}
    assert got == {str(a.resolve()): "wake", str(b.resolve()): "nearmiss"}


def test_older_entries_get_their_kind_and_original_at_the_next_import(home):
    src = home / "elsewhere"
    a = _clip(src, "noise", 0)
    p = _word("w", src)
    rounds.import_folder(p, src, "hey_jarvis")
    clips = rounds.load(p)
    for c in clips:  # as 0.4.13 wrote them
        c.pop("kind"), c.pop("file")
    rounds._save(p, clips)
    r = rounds.import_folder(p, src, "hey_jarvis")
    assert r["added"] == 0
    (c,) = rounds.load(p)
    assert c["kind"] == "noise" and c["file"] == str(a.resolve())


def test_delete_lists_the_original_and_leaves_another_folder_alone(home):
    src = home / "elsewhere"
    a = _clip(src)
    p = _word("w", src, remove=True)  # asked for, but this isn't the Device upload folder
    rounds.import_folder(p, src, "hey_jarvis")
    cid = rounds.load(p)[0]["id"]
    r = rounds.delete_clips(p, [cid])
    assert r == {"deleted": 1, "removed": 0, "kept": 1}
    assert a.exists() and a.with_suffix(".json").exists()
    (row,) = rounds.deleted_log(p)
    assert row["id"] == cid and row["file"] == str(a.resolve()) and row["removed"] is False
    assert "Device upload" in row["kept"]
    assert cid in rounds.deleted(p)


def test_delete_without_the_setting_leaves_the_upload_original(home):
    up = inbox.folder()
    a = _clip(up)
    p = _word("w", up)
    rounds.import_folder(p, up, "hey_jarvis")
    assert rounds.removable_folder(p) == up.resolve()
    r = rounds.delete_clips(p, [rounds.load(p)[0]["id"]])
    assert r["removed"] == 0 and r["kept"] == 0 and a.exists()
    assert rounds.deleted_log(p)[0]["removed"] is False and "kept" not in rounds.deleted_log(p)[0]


def test_delete_with_the_setting_removes_the_upload_original(home):
    up = inbox.folder()
    a, b = _clip(up, i=0), _clip(up, i=1)
    p = _word("w", up, remove=True)
    rounds.import_folder(p, up, "hey_jarvis")
    cid = next(c["id"] for c in rounds.load(p) if c["file"] == str(a.resolve()))
    assert rounds.delete(p, [cid]) == 1
    assert not a.exists() and not a.with_suffix(".json").exists()
    assert b.exists()  # only the deleted clip's
    assert rounds.deleted_log(p)[0]["removed"] is True
    assert rounds.import_folder(p, up, "hey_jarvis")["added"] == 0


def test_the_original_stays_while_another_word_still_needs_it(home):
    up = inbox.folder()
    a = _clip(up)
    p = _word("w", up, remove=True)
    q = _word("w2", up)  # same folder and filter, not synced yet
    rounds.import_folder(p, up, "hey_jarvis")
    r = rounds.delete_clips(p, [rounds.load(p)[0]["id"]])
    assert r["removed"] == 0 and r["kept"] == 1 and a.exists()
    assert (q.label or q.name) in rounds.deleted_log(p)[0]["kept"]
    # once the other word has it, the next delete there may remove it (q's own setting)
    rounds.import_folder(q, up, "hey_jarvis")
    assert rounds.delete_clips(q, [rounds.load(q)[0]["id"]], remove_originals=True)["removed"] == 1
    assert not a.exists()


def test_a_word_syncing_from_a_device_folder_inside_the_inbox_holds_the_original(home):
    up = inbox.folder()
    a = _clip(up)
    p = _word("w", up, remove=True)
    _word("w2", up / "kitchen")  # syncs from inside the inbox, not synced yet
    rounds.import_folder(p, up, "hey_jarvis")
    r = rounds.delete_clips(p, [rounds.load(p)[0]["id"]])
    assert r["removed"] == 0 and a.exists()
    assert "hasn't brought it in" in rounds.deleted_log(p)[0]["kept"]


def test_a_word_syncing_from_another_device_folder_doesnt_hold_the_original(home):
    up = inbox.folder()
    a = _clip(up)
    p = _word("w", up, remove=True)
    _word("w3", up / "garage")
    rounds.import_folder(p, up, "hey_jarvis")
    assert rounds.delete_clips(p, [rounds.load(p)[0]["id"]])["removed"] == 1
    assert not a.exists()


def test_a_word_whose_filter_doesnt_match_doesnt_hold_the_original(home):
    up = inbox.folder()
    a = _clip(up)
    p = _word("w", up, remove=True)
    _word("other", up, prefix="hey_mycroft")
    rounds.import_folder(p, up, "hey_jarvis")
    assert rounds.delete_clips(p, [rounds.load(p)[0]["id"]])["removed"] == 1
    assert not a.exists()


def test_a_tampered_original_path_is_never_removed(home, tmp_path):
    up = inbox.folder()
    _clip(up)
    outside = tmp_path / "keep" / "20261118-035200-971-s1-p0.90-c0.85.wav"
    outside.parent.mkdir()
    outside.write_bytes(_wav())
    p = _word("w", up, remove=True)
    rounds.import_folder(p, up, "hey_jarvis")
    clips = rounds.load(p)
    clips[0]["file"] = str(outside)
    rounds._save(p, clips)
    r = rounds.delete_clips(p, [clips[0]["id"]])
    assert r["removed"] == 0 and outside.exists()


def test_the_page_shows_and_saves_it(home):
    from fastapi.testclient import TestClient

    from wakesmith.web import server

    up = inbox.folder()
    a = _clip(up)
    p = _word("w", up)
    rounds.import_folder(p, up, "hey_jarvis")
    tok = "ui-token-for-the-page-0123"
    c = TestClient(server.create_app(tok), base_url="http://localhost")
    c.cookies.set("wakesmith_token", tok)
    h = {}
    d = c.get(f"/api/projects/{p.name}/devices", headers=h).json()
    assert d["sync"]["removable"] is True and d["sync"]["remove_originals"] is False
    assert d["clips"][0]["kind"] == "wake" and d["deleted"] == []
    r = c.put(f"/api/projects/{p.name}/devices/sync", headers=h, json={"remove_originals": True})
    assert r.status_code == 200 and r.json()["remove_originals"] is True
    r = c.post(
        f"/api/projects/{p.name}/devices/delete", headers=h, json={"ids": [d["clips"][0]["id"]]}
    )
    assert r.json() == {"deleted": 1, "removed": 1, "kept": 0} and not a.exists()
    d = c.get(f"/api/projects/{p.name}/devices", headers=h).json()
    assert d["deleted"][0]["removed"] is True
