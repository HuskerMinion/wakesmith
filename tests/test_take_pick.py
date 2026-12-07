"""0.4.14: the candidate pick counts calls caught on held-out device takes when there are enough of
them (a take run keeps every call, so its misses count; device clips are only the calls the old model
caught)."""

import io
import json
import types
import wave

import numpy as np
import pytest

from wakesmith import candidates, evaluate, recordings, rounds, takes
from wakesmith import project as projects


def _c(n, caught, false, takes_caught=None, takes_n=10, positives=60, negatives=200, **kw):
    c = {"n": n, "caught": caught, "false": false, "positives": positives,
         "negatives": negatives, "cutoff": 0.85, "validation": 0.9, **kw}  # fmt: skip
    if takes_caught is not None:
        c["takes"] = {"positives": takes_n, "caught": takes_caught}
    return c


def test_without_takes_the_pick_is_as_before():
    cands = [_c(1, 50, 4), _c(2, 40, 4)]
    best, why = candidates.choose(cands)
    assert best["n"] == 1 and "device takes" not in why


def test_too_few_takes_change_nothing():
    cands = [_c(1, 50, 4, takes_caught=3, takes_n=5), _c(2, 40, 4, takes_caught=5, takes_n=5)]
    assert candidates.choose(cands)[0]["n"] == 1


def test_enough_takes_decide_among_the_fewest_false():
    # s1 catches more of the device clips (calls the old model already caught), s2 more takes
    cands = [
        _c(1, 50, 4, takes_caught=5),
        _c(2, 40, 4, takes_caught=9),
        _c(3, 55, 30, takes_caught=10),
    ]
    best, why = candidates.choose(cands, "pick half")
    assert best["n"] == 2
    assert why.startswith("s2: 9/10 held-out device takes caught (40/60 of all held-out positives)")
    assert "compete on device takes caught" in why and "on the pick half" in why


def test_false_triggers_still_come_first():
    cands = [_c(1, 50, 4, takes_caught=7), _c(2, 50, 20, takes_caught=10)]
    assert candidates.choose(cands)[0]["n"] == 1


def test_the_floor_goes_by_takes():
    # s2 has the fewest false triggers but catches under 70% of the best one's takes
    cands = [_c(1, 50, 10, takes_caught=10), _c(2, 50, 2, takes_caught=6)]
    best, why = candidates.choose(cands)
    assert best["n"] == 1 and "1 that caught under 70% of the best one's 10 takes left out" in why


def test_ties_on_takes_go_to_other_positives_then_fewer_false():
    cands = [
        _c(1, 40, 4, takes_caught=9),
        _c(2, 45, 4, takes_caught=9),
        _c(3, 45, 3, takes_caught=9),
    ]
    assert candidates.choose(cands)[0]["n"] == 3


def test_early_candidates_are_still_passed_over():
    cands = [_c(1, 50, 4, takes_caught=10, fires_ms=-20.0), _c(2, 45, 4, takes_caught=9)]
    best, why = candidates.choose(cands)
    assert best["n"] == 2 and "fire before the wake word ends passed over" in why


def test_scored_counts_takes_in_each_half():
    names = [f"rpos__take_{i:03d}.wav" for i in range(40)]
    r = {"pos": {**{n: 0.9 for n in names}, "dpos__x.wav": 0.9}, "neg": {"dneg__y.wav": 0.1}}
    s = candidates.scored(r, 0.85, {"pick": {}, "report": {}}, set(names))
    pick = sum(evaluate.half_of(n) == "pick" for n in names)
    assert s["takes"] == {"positives": pick, "caught": pick}
    assert s["report"]["takes"]["positives"] == 40 - pick
    assert s["full"]["takes"] == {"positives": 40, "caught": 40}
    assert "takes" not in candidates.scored(r, 0.85, None)


# -- which held-out clips are device takes ---------------------------------------------------------
def _wav(seconds=1.2) -> bytes:
    t = np.arange(int(16000 * seconds)) / 16000
    a = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(a.tobytes())
    return buf.getvalue()


@pytest.fixture
def word(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "data" / "projects"))
    return projects.create("hey jarvis", "hey_jarvis")


def test_heldout_names_are_the_held_out_device_takes(word):
    p = word
    a = recordings.add(p, "pos", _wav(), heldout=True, choose=False)["file"]  # a device take, test
    b = recordings.add(p, "pos", _wav(), heldout=False, choose=False)[
        "file"
    ]  # a device take, train
    c = recordings.add(p, "pos", _wav(), heldout=True, choose=False)["file"]  # recorded on the page
    p.path("devices").mkdir(parents=True, exist_ok=True)
    p.path("devices", "takes.json").write_text(
        json.dumps({"kitchen/t1.wav": a, "kitchen/t2.wav": b, "kitchen/t3.wav": ""})
    )
    got = takes.heldout_names(p)
    assert len(got) == 1 and next(iter(got)).endswith(a) and not any(c in n for n in got)
    assert set(evaluate._held_sets(p).values()) >= {"takes"}
    assert sum(v == "takes" for v in evaluate._held_sets(p).values()) == 1


def test_no_takes_no_names(word):
    assert takes.heldout_names(word) == set()


def test_a_deleted_device_take_frees_its_name(word):
    p = word
    a = recordings.add(p, "pos", _wav(), heldout=True, choose=False)["file"]
    p.path("devices").mkdir(parents=True, exist_ok=True)
    p.path("devices", "takes.json").write_text(json.dumps({"kitchen/t1.wav": a}))
    recordings.delete(p, "pos", a)
    assert takes.done(p) == {"kitchen/t1.wav": ""}  # not brought in again
    b = recordings.add(p, "pos", _wav(), heldout=True, choose=False)["file"]  # recorded on the page
    assert b == a  # the name is reused, and it isn't counted as a device take
    assert takes.heldout_names(p) == set()


def test_device_clips_near_a_take_follow_the_take(word, tmp_path):
    p = word
    p.devices.takes = "alternate"  # the first run tests, the next trains
    items = []
    for run, at in (("r1", "2026-11-20T10:00:00Z"), ("r2", "2026-12-05T10:00:00Z")):
        f = tmp_path / f"{run}.wav"
        f.write_bytes(_wav())
        meta = {"name": run, "device": "kitchen", "kind": "take", "word": "hey_jarvis", "run": run,
                "at": at}  # fmt: skip
        items.append((f"kitchen/{run}.wav", "kitchen", f, meta))
    assert takes.add(p, items)[0] == 2
    clips = []
    for i, (dev, at) in enumerate(
        [("kitchen", "2026-11-20T10:00:30Z"),  # by the held-out take: held out, though early
         ("kitchen", "2026-11-20T10:05:00Z"),  # no take near: trains (before the hold-out day)
         ("garage", "2026-11-20T10:00:30Z"),  # another device
         ("kitchen", "2026-12-05T10:00:20Z"),  # by the trained take: trains, though after the day
         ("kitchen", "2026-12-05T11:00:00Z")]  # no take near, after the day: held out
    ):  # fmt: skip
        f = p.path("devices", "inbox", dev, f"c{i}.wav")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(_wav())
        clips.append({"id": f"{dev}/c{i}.wav", "device": dev, "at": at, "model": "hey_jarvis",
                      "score": 0.9, "kind": "wake", "file": "", "text": "", "suggestion": "",
                      "label": "wake"})  # fmt: skip
    rounds._save(p, clips)

    def held():
        rounds.apply(p, "2026-12-01T00:00")
        return {
            x
            for x in p.path("devices", "pos", "HELDOUT.txt").read_text().split("\n")
            if x.endswith(".wav")
        }

    assert held() == {"kitchen/c0.wav", "kitchen/c4.wav"}
    assert rounds.summary(p, "2026-12-01T00:00")["heldout"]["wake"] == 2  # the page's count agrees
    # a take switched to train on the page takes its clips along; a deleted take lets them go
    first = takes.done(p)["kitchen/r1.wav"]
    recordings.set_heldout(p, "pos", first, False)
    assert held() == {"kitchen/c4.wav"}
    recordings.delete(p, "pos", takes.done(p)["kitchen/r2.wav"])
    assert held() == {"kitchen/c3.wav", "kitchen/c4.wav"}


def test_a_take_from_before_its_time_was_recorded_uses_the_time_in_its_name(word):
    p = word
    a = recordings.add(p, "pos", _wav(), heldout=True, choose=False)["file"]
    p.path("devices").mkdir(parents=True, exist_ok=True)
    p.path("devices", "takes.json").write_text(json.dumps({"kitchen/20261120-100000-001.wav": a}))
    roles = takes.take_roles(p)
    assert takes.held_out_clip(roles, "kitchen", "2026-11-20T10:00:40Z", "2026-12-01")
    assert not takes.held_out_clip(roles, "kitchen", "2026-11-20T10:02:00Z", "2026-12-01")


def test_a_take_and_its_entries_go_in_under_the_recordings_lock(word, tmp_path, monkeypatch):
    p = word
    f = tmp_path / "t.wav"
    f.write_bytes(_wav())
    meta = {"name": "t", "device": "kitchen", "kind": "take", "word": "hey_jarvis", "run": "r1",
            "at": "2026-11-20T10:00:00Z"}  # fmt: skip
    key, held = str(p.dir.resolve()), []
    real = takes._write_json
    monkeypatch.setattr(
        takes,
        "_write_json",
        lambda path, data: (
            held.append((path.name, key in getattr(recordings._mine, "keys", set())))
            or real(path, data)
        ),
    )
    assert takes.add(p, [("kitchen/t.wav", "kitchen", f, meta)])[0] == 1
    assert {n for n, _ in held} >= {"takes.json", "take_times.json"}
    assert all(locked for n, locked in held if n in ("takes.json", "take_times.json"))
    assert not p.path("devices", ".takes.lock").exists()  # one lock, in the project folder


def _take_and_clip(p, tmp_path, take_ats, clip_at):
    items = []
    for i, at in enumerate(take_ats):
        f = tmp_path / f"t{i}.wav"
        f.write_bytes(_wav())
        meta = {"name": f"t{i}", "device": "kitchen", "kind": "take", "word": "hey_jarvis",
                "run": f"r{i}", "at": at}  # fmt: skip
        items.append((f"kitchen/t{i}.wav", "kitchen", f, meta))
    assert takes.add(p, items)[0] == len(items)
    f = p.path("devices", "inbox", "kitchen", "c.wav")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(_wav())
    rounds._save(p, [{"id": "kitchen/c.wav", "device": "kitchen", "at": clip_at, "model": "hey_jarvis",
                      "score": 0.9, "kind": "wake", "file": "", "text": "", "suggestion": "",
                      "label": "wake"}])  # fmt: skip


def test_a_clip_between_a_training_take_and_a_test_take_is_left_out(word, tmp_path):
    p = word
    p.devices.takes = "alternate"  # r0 tests, r1 trains
    _take_and_clip(
        p, tmp_path, ["2026-11-20T10:00:50Z", "2026-11-20T10:00:00Z"], "2026-11-20T10:00:25Z"
    )
    stats = rounds.apply(p, "2026-12-01T00:00")
    assert stats["pos"]["between_takes"] == 1 and stats["pos"]["train"] == 0
    assert "kitchen/c.wav" not in p.path("devices", "pos", "labels.csv").read_text()
    assert rounds.summary(p, "2026-12-01T00:00")["between"]["wake"] == 1


def test_a_training_run_redoes_the_device_split_with_the_takes_as_they_are_now(word, tmp_path):
    from wakesmith import pipeline

    p = word
    p.devices.takes = "train"
    _take_and_clip(p, tmp_path, ["2026-11-20T10:00:00Z"], "2026-11-20T10:00:05Z")
    rounds.apply(p, "2026-12-01T00:00")
    heldout = p.path("devices", "pos", "HELDOUT.txt")
    assert "kitchen/c.wav" not in heldout.read_text()  # trains with its take
    recordings.set_heldout(p, "pos", takes.done(p)["kitchen/t0.wav"], True)  # the take now tests
    pipeline._run_stage(p, "real", None, lambda m: None)
    assert "kitchen/c.wav" in heldout.read_text()  # and the clip with it, before any training


def test_another_device_that_heard_a_held_out_take_holds_its_clip_out(word, tmp_path):
    p = word
    p.devices.takes = "test"
    _take_and_clip(p, tmp_path, ["2026-11-20T10:00:00Z"], "2026-11-20T10:00:04Z")
    clips = rounds.load(p)
    f = p.path("devices", "inbox", "garage", "c.wav")
    f.parent.mkdir(parents=True)
    f.write_bytes(_wav())
    clips[0].update(id="garage/c.wav", device="garage")  # the same call, heard in the next room
    far = {**clips[0], "id": "garage/d.wav", "at": "2026-11-20T10:00:30Z"}
    p.path("devices", "inbox", "garage", "d.wav").write_bytes(_wav())
    rounds._save(p, [clips[0], far])
    rounds.apply(p, "2026-12-01T00:00")
    held = p.path("devices", "pos", "HELDOUT.txt").read_text()
    assert "garage/c.wav" in held and "garage/d.wav" not in held


def test_the_training_refresh_brings_in_no_newly_labeled_clip(word, tmp_path):
    from wakesmith import pipeline

    p = word
    p.devices.takes = "train"
    _take_and_clip(p, tmp_path, ["2026-11-20T10:00:00Z"], "2026-11-20T10:00:05Z")
    rounds.apply(p, "2026-12-01T00:00")
    clips = rounds.load(p)
    f = p.path("devices", "inbox", "kitchen", "new.wav")
    f.write_bytes(_wav())
    clips.append(
        {**clips[0], "id": "kitchen/new.wav", "at": "2026-12-05T10:00:00Z"}
    )  # labeled since
    rounds._save(p, clips)
    assert not rounds.refresh_takes(p)  # nothing about the takes changed: nothing to do
    pipeline._run_stage(p, "real", None, lambda m: None)
    assert "kitchen/new.wav" not in p.path("devices", "pos", "labels.csv").read_text()


def _model(p, recordings):
    """A trained microWakeWord model in place, with its recordings record in its own folder."""
    from wakesmith import mww

    m = mww.model_path(p)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_bytes(b"model")
    p.path("mww", "trained", "recipe.json").write_text(json.dumps({"recordings": recordings}))


def _quiet_run(pipeline, monkeypatch, stub):
    monkeypatch.setattr(pipeline, "_run_stage", stub)
    monkeypatch.setattr(pipeline.hardware, "detect", lambda gpu=False: types.SimpleNamespace(
        accel="cpu", gpus=[], cpus=1, ram_free_gb=1, ram_gb=1))  # fmt: skip
    monkeypatch.setattr(
        pipeline.hardware, "detect_safe", lambda: (pipeline.hardware.detect(), None)
    )
    monkeypatch.setattr(pipeline.hardware, "ram_warning", lambda hw: None)
    monkeypatch.setattr(pipeline.hardware, "disk_warning", lambda d: None)
    monkeypatch.setattr(pipeline.eta, "record", lambda *a: None)
    monkeypatch.setattr(pipeline, "rebuild_first", lambda p, stages: [])


def test_what_was_built_from_other_recordings_is_built_again(word, monkeypatch):
    from wakesmith import pipeline
    from wakesmith.real import held_fingerprint

    p = word
    for d in ("train", "test"):
        p.path("real", d).mkdir(parents=True)
    (p.path("real", "train") / "a.wav").write_bytes(_wav())
    fp0 = held_fingerprint(p)
    p.set_state(**{"mww-features": {"status": "done", "split": fp0},
                   "mww-train": {"status": "done", "split": fp0}})  # fmt: skip
    _model(p, fp0)
    ran, moves = [], [True]

    def stub(p, s, hw, say):
        ran.append(s)
        if s == "real" and moves[0]:  # a clip moves from train to test (its take switched to test)
            (p.path("real", "train") / "a.wav").rename(p.path("real", "test") / "a.wav")
        if s == "mww-train":
            _model(p, held_fingerprint(p))

    _quiet_run(pipeline, monkeypatch, stub)
    pipeline.run(p, "real", "real", log=lambda m: None)
    assert ran == ["real", "check-clips", "mww-features", "mww-train"]  # both from the old split
    assert p.state()["mww-train"]["split"] == held_fingerprint(p) != fp0
    ran.clear()
    moves[0] = False
    pipeline.run(p, "real", "real", log=lambda m: None)  # the same recordings again: nothing redone
    assert ran == ["real"]
    p.set_state(**{"mww-train": {"status": "done", "split": fp0}})  # a model from before
    _model(p, fp0)
    ran.clear()
    pipeline.run(p, "test", "test", log=lambda m: None)  # a test-only run trains it again first
    assert ran == ["mww-train", "test"]


def test_the_test_never_scores_a_model_from_other_recordings(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"mww-train": {"status": "done", "split": "older"}})
    _model(p, "older")
    monkeypatch.setattr(pipeline, "RealData", lambda p: True)
    with pytest.raises(ValueError, match="trained beside other recordings"):
        pipeline._run_stage(p, "test", None, lambda m: None)
    with pytest.raises(ValueError, match="trained beside other recordings"):  # wakesmith test too
        evaluate.score(p, "mww")


def test_a_run_heard_on_another_device_takes_that_runs_role(word, tmp_path):
    p = word
    p.devices.takes = "alternate"
    items = []
    for dev, at in (("kitchen", "2026-11-20T10:00:00Z"), ("garage", "2026-11-20T10:00:02Z")):
        f = tmp_path / f"{dev}.wav"
        f.write_bytes(_wav())
        meta = {
            "name": dev,
            "device": dev,
            "kind": "take",
            "word": "hey_jarvis",
            "run": dev,
            "at": at,
        }
        items.append((f"{dev}/{dev}.wav", dev, f, meta))
    assert takes.add(p, items)[0] == 2
    assert set(takes.runs(p).values()) == {"test"}  # not test on one device and train on the other


def test_a_one_candidate_round_puts_the_older_combined_model_aside(word, monkeypatch):
    from wakesmith import candidates, ensemble, mww

    p = word
    f = ensemble.folder(p)
    f.mkdir(parents=True)
    (f / "combined.json").write_text(json.dumps({"candidates": [1, 2, 3]}))
    ensemble.model_path(p).parent.mkdir(parents=True, exist_ok=True)
    ensemble.model_path(p).write_bytes(b"old")
    assert ensemble.info(p)
    p.microwakeword.candidates = 1
    monkeypatch.setattr(mww, "train", lambda *a, **k: None)
    candidates.train(p, p.path("logs", "mww-train.log"), device="cpu", log=lambda m: None)
    assert ensemble.info(p) is None and p.path("mww", "combined.previous").exists()


def test_a_round_json_that_isnt_an_object_doesnt_stop_the_refresh(word, tmp_path):
    p = word
    p.devices.takes = "train"
    _take_and_clip(p, tmp_path, ["2026-11-20T10:00:00Z"], "2026-11-20T10:00:05Z")
    rounds.apply(p, "2026-12-01T00:00")
    meta = p.path("devices", "round.json")
    meta.write_text(json.dumps({"holdout_from": "2026-12-01T00:00", "stats": []}))
    recordings.set_heldout(p, "pos", takes.done(p)["kitchen/t0.wav"], True)
    assert rounds.refresh_takes(p)
    assert json.loads(meta.read_text())["stats"]["pos"]["heldout"] == 1


def test_a_take_of_the_same_call_in_the_other_role_on_another_device_is_refused(word, tmp_path):
    p = word
    p.devices.takes = "alternate"
    items = []
    for dev, run, at in (("kitchen", "a1", "2026-11-20T09:00:00Z"), ("garage", "b1", "2026-11-20T09:30:00Z"),
                         ("kitchen", "a1", "2026-11-20T10:00:00Z"), ("garage", "b1", "2026-11-20T10:00:03Z")):  # fmt: skip
        f = tmp_path / f"{dev}{at[11:13]}{at[17:19]}.wav"
        f.write_bytes(_wav())
        meta = {
            "name": f.stem,
            "device": dev,
            "kind": "take",
            "word": "hey_jarvis",
            "run": run,
            "at": at,
        }
        items.append((f"{dev}/{f.name}", dev, f, meta))
    added, _, refused = takes.add(p, items)
    assert takes.runs(p) == {"kitchen/a1": "test", "garage/b1": "train"}
    assert added == 3 and refused == 1  # garage's 10:00:03 is kitchen's held-out 10:00:00 call


def test_preparing_the_recordings_again_brings_common_voice_takes_back_too(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.commonvoice.enabled, p.commonvoice.train, p.commonvoice.dataset = True, True, "/cv"
    p.set_state(**{"mww-features": {"status": "done"}})
    ran = []
    monkeypatch.setattr(pipeline, "_run_stage", lambda p, s, hw, say: ran.append(s))
    monkeypatch.setattr(pipeline.hardware, "detect", lambda gpu=False: types.SimpleNamespace(
        accel="cpu", gpus=[], cpus=1, ram_free_gb=1, ram_gb=1))  # fmt: skip
    monkeypatch.setattr(pipeline.hardware, "ram_warning", lambda hw: None)
    monkeypatch.setattr(pipeline.hardware, "disk_warning", lambda d: None)
    monkeypatch.setattr(pipeline.eta, "record", lambda *a: None)
    monkeypatch.setattr(pipeline, "rebuild_first", lambda p, stages: [])
    pipeline.run(p, "real", "real", log=lambda m: None)
    assert ran == ["real", "commonvoice"]  # real/ emptied: its Common Voice takes come back


def test_the_redo_after_preparing_works_with_common_voice_off(word, monkeypatch):
    from wakesmith import pipeline
    from wakesmith.real import held_fingerprint

    p = word
    for d in ("train", "test"):
        p.path("real", d).mkdir(parents=True)
    (p.path("real", "train") / "a.wav").write_bytes(_wav())
    fp0 = held_fingerprint(p)
    p.set_state(**{"mww-train": {"status": "done", "split": fp0}})
    _model(p, fp0)
    ran = []

    def stub(p, s, hw, say):
        ran.append(s)
        if s == "real":
            (p.path("real", "train") / "a.wav").rename(p.path("real", "test") / "a.wav")
        if s == "mww-features":
            p.set_state(**{"mww-features": {"status": "done"}})

    _quiet_run(pipeline, monkeypatch, stub)
    assert not p.uses_commonvoice  # commonvoice is in the range but off
    pipeline.run(p, "real", "mww-features", log=lambda m: None)
    assert ran[-1] == "mww-train"  # the model from the old split is trained again


def test_a_stopped_training_keeps_the_record_of_the_model_left_in_place(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"mww-train": {"status": "done", "split": "older"}})

    def stub(p, s, hw, say):
        raise RuntimeError("stopped")

    _quiet_run(pipeline, monkeypatch, stub)
    with pytest.raises(RuntimeError):
        pipeline.run(p, "mww-train", "mww-train", log=lambda m: None)
    assert p.state()["mww-train"]["split"] == "older"  # the model from before is back: still stale


def test_a_model_from_an_older_wakesmith_counts_as_stale_once_recordings_are_prepared(word):

    st = {"real": {"status": "done", "devices": "x"}}
    assert evaluate.built_from_other({"status": "done"}, st, "fp")
    assert not evaluate.built_from_other({"status": "done"}, {"real": {"status": "done"}}, "fp")


def test_features_always_come_with_freshly_prepared_recordings(word, monkeypatch):
    from wakesmith import pipeline

    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(word, "mww-features", "mww-features", log=lambda m: None)
    assert ran.index("real") < ran.index("mww-features")


def test_a_model_never_trained_is_not_called_stale(word):

    st = {"real": {"status": "done", "devices": "x"}}
    assert not evaluate.built_from_other({}, st, "fp")
    assert not evaluate.built_from_other({"status": "failed", "error": "x"}, st, "fp")
    assert evaluate.built_from_other({"status": "failed", "split": "older"}, st, "fp")


def test_a_disabled_features_stage_in_the_range_brings_no_recordings_stage(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.openwakeword.enabled = False
    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(p, "mww-train", "oww-train", log=lambda m: None)
    assert "real" not in ran and "check-clips" not in ran


def test_features_rebuilt_for_a_test_only_run_come_with_the_recordings(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"mww-features": {"status": "done", "split": "older"},
                   "mww-train": {"status": "done", "split": "older"}})  # fmt: skip
    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(p, "test", "test", log=lambda m: None)
    assert (
        ran.index("real") < ran.index("mww-features") < ran.index("mww-train") < ran.index("test")
    )


def test_a_test_run_after_a_failed_training_trains_again_first(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"mww-features": {"status": "done", "split": "older"},
                   "mww-train": {"status": "failed", "split": "older"}})  # fmt: skip
    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(p, "test", "test", log=lambda m: None)
    assert "mww-train" in ran and ran[-1] == "test"


def test_wakesmith_test_says_so_instead_of_a_traceback(word):
    from typer.testing import CliRunner

    from wakesmith import cli

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"mww-train": {"status": "done", "split": "older"}})
    _model(p, "older")
    r = CliRunner().invoke(cli.app, ["test", "hey_jarvis", "--kind", "mww"])
    assert r.exit_code == 1 and "trained beside other recordings" in r.output
    assert not isinstance(r.exception, ValueError)


def test_the_zserge_test_counts_only_the_clips_prepared_as_the_test(word, monkeypatch):
    from wakesmith.real import RealData

    p = word
    p.microwakeword.frontend = "zserge"
    a = recordings.add(p, "pos", _wav(), heldout=False, choose=False)["file"]
    b = recordings.add(p, "pos", _wav(), heldout=True, choose=False)["file"]
    from wakesmith.real import flat_name

    real = RealData(p)
    (src,) = real.of_kind("wake")
    p.path("real", "test").mkdir(parents=True)  # as the real stage prepared it: only b to test
    (p.path("real", "test") / flat_name(src, b)).write_bytes(_wav())
    recordings.set_heldout(p, "pos", a, True)  # held out since: a may have been trained on
    monkeypatch.setattr(evaluate, "mww_scorer", lambda *a, **k: lambda f: 0.5)
    r = evaluate.score(p, "mww", out=p.path("results", "x.json"))
    names = set(r["pos"])
    assert any(b in n for n in names) and not any(a in n for n in names)


def test_a_stopped_features_build_is_built_again_before_training(word, monkeypatch):
    from wakesmith import pipeline

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"mww-features": {"status": "done", "split": "x"}})

    def stop_features(p, s, hw, say):
        if s == "mww-features":
            raise RuntimeError("stopped")

    _quiet_run(pipeline, monkeypatch, stop_features)
    with pytest.raises(RuntimeError):
        pipeline.run(p, "mww-features", "mww-features", log=lambda m: None)
    assert "split" not in p.state()["mww-features"]  # nothing of before is left to vouch for
    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(p, "mww-train", "mww-train", log=lambda m: None)
    assert ran.index("mww-features") < ran.index("mww-train")


def test_a_new_model_left_by_a_stopped_stage_is_judged_by_its_own_record(word, monkeypatch):
    from wakesmith import pipeline
    from wakesmith.real import held_fingerprint

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    now = held_fingerprint(p)
    # stopped after the new model was in place: the stage's record still names the recordings of the
    # model before, the model's own record the ones it learned beside
    p.set_state(**{"mww-train": {"status": "running", "split": now}})
    _model(p, "other")
    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(p, "test", "test", log=lambda m: None)
    assert ran.index("mww-train") < ran.index("test")


def test_a_test_run_trains_again_a_model_from_before_whatever_its_stage_entry_says(
    word, monkeypatch
):
    from wakesmith import pipeline

    p = word
    p.path("real", "test").mkdir(parents=True)
    (p.path("real", "test") / "a.wav").write_bytes(_wav())
    p.set_state(**{"real": {"status": "done", "devices": "x"}, "mww-train": {"status": "failed"}})
    _model(p, None)  # an older wakesmith's model, restored after a stopped first run
    ran = []
    _quiet_run(pipeline, monkeypatch, lambda p, s, hw, say: ran.append(s))
    pipeline.run(p, "test", "test", log=lambda m: None)
    assert ran.index("mww-train") < ran.index("test")


def test_slimmed_candidates_keep_their_recipe(word):
    from wakesmith import candidates

    p = word
    s1 = p.path("mww", "candidates", "s1")
    s1.mkdir(parents=True)
    for n in ("recipe.json", "best_weights.weights.h5", "big_checkpoint.bin"):
        (s1 / n).write_text("x")
    p.path("mww", "candidates", "pick.json").write_text(json.dumps({"picked": 1}))
    candidates.keep_previous(p, log=lambda m: None)
    left = {x.name for x in p.path("mww", "candidates.previous", "s1").iterdir()}
    assert "recipe.json" in left and "big_checkpoint.bin" not in left
