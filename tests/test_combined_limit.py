"""The combined model's operator cap (ensemble.operator_count, DEVICE_MAX_OPERATORS) and its default of the
DEFAULT_CANDIDATES best candidates, with the TensorFlow child replaced by one writing a made-up .tflite."""

import json
import struct
import types
from pathlib import Path

import pytest

from wakesmith import ensemble, project


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "projects"))
    return project.create("hey jarvis", negatives=["jarvis"])


def tflite(ops_per_subgraph: list[int]) -> bytes:
    """A minimal TFLite flatbuffer: a Model whose subgraphs hold this many (empty) operators each."""
    buf = bytearray()

    def put(fmt, *a):
        at = len(buf)
        buf.extend(struct.pack(fmt, *a))
        return at

    def point(at, target):  # a forward offset from `at` to `target`
        struct.pack_into("<I", buf, at, target - at)

    root = put("<I", 0)
    put("4s", b"TFL3")
    vt_op = put("<HH", 4, 4)  # no fields
    vt_sub = put("<6H", 12, 8, 0, 0, 0, 4)  # field 3 (operators) at offset 4
    vt_model = put("<5H", 10, 8, 0, 0, 4)  # field 2 (subgraphs) at offset 4
    model = len(buf)
    put("<i", model - vt_model)
    subs_at = put("<I", 0)
    point(root, model)
    point(subs_at, len(buf))
    put("<I", len(ops_per_subgraph))
    slots = [put("<I", 0) for _ in ops_per_subgraph]
    for slot, n in zip(slots, ops_per_subgraph):
        sub = len(buf)
        put("<i", sub - vt_sub)
        ops_at = put("<I", 0)
        point(slot, sub)
        point(ops_at, len(buf))
        put("<I", n)
        for s in [put("<I", 0) for _ in range(n)]:
            point(s, len(buf))
            put("<i", len(buf) - vt_op)
    return bytes(buf)


def candidates(proj, n=8, picked=5, caught=None):
    root = proj.path("mww", "candidates")
    caught = caught or {i: 50 for i in range(1, n + 1)}
    cands = []
    for i in range(1, n + 1):
        (root / f"s{i}").mkdir(parents=True)
        (root / f"s{i}" / ensemble.WEIGHTS).write_bytes(b"w")
        cands.append({"n": i, "seed": 100 + i, "caught": caught[i], "false": i})
    (root / "pick.json").write_text(json.dumps({"picked": picked, "candidates": cands}))
    proj.path("mww", "training.yaml").write_text("train_dir: trained\n")


def fake_build(monkeypatch, calls, per_candidate=(54, 12)):
    """The child writes a model with per_candidate operators (main, init) for each weights file given."""

    def run(cmd, cwd, stdout, stderr, env, check):
        calls.append(cmd)
        k = len(cmd) - 4
        out = Path(cmd[3]) / ensemble.TFLITE
        out.parent.mkdir(parents=True)
        out.write_bytes(tflite([per_candidate[0] * k + 2, per_candidate[1] * k]))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(ensemble.subprocess, "run", run)


def test_operator_count(tmp_path):
    f = tmp_path / "m.tflite"
    f.write_bytes(tflite([164, 36]))
    assert ensemble.operator_count(f) == 200
    f.write_bytes(tflite([7]))
    assert ensemble.operator_count(f) == 7
    f.write_bytes(b"not a model at all")
    assert ensemble.operator_count(f) is None
    f.write_bytes(tflite([5])[:40])  # cut short
    assert ensemble.operator_count(f) is None


def test_default_takes_the_kept_candidate_and_the_next_best(proj, monkeypatch):
    candidates(proj, picked=5, caught={1: 40, 2: 61, 3: 55, 4: 61, 5: 58, 6: 30, 7: 50, 8: 20})
    calls = []
    fake_build(monkeypatch, calls)
    ensemble.combine(proj, log=lambda m: None)
    info = ensemble.info(proj)
    # s5 is the kept one; then most caught, fewer false triggers first on a tie (s2 has 2, s4 has 4)
    assert info["candidates"] == [2, 4, 5] and info["operators"] == 3 * 66 + 2


def test_with_curves_the_runners_up_are_ranked_as_the_pick_ranks(proj, monkeypatch):
    # at one cutoff s2 and s4 catch the most, but on the matched-false-trigger curves s7 and s1 are
    # strongest: the combined model takes those, as the pick would
    candidates(proj, picked=5, caught={1: 40, 2: 61, 3: 55, 4: 61, 5: 58, 6: 30, 7: 50, 8: 20})
    f = proj.path("mww", "candidates", "pick.json")
    pick = json.loads(f.read_text())
    means = {1: 45, 2: 30, 3: 35, 4: 31, 5: 50, 6: 20, 7: 48, 8: 10}
    for c in pick["candidates"]:
        c["curve"] = {"budgets": [2, 5], "caught": [means[c["n"]]] * 2}
    f.write_text(json.dumps(pick))
    fake_build(monkeypatch, [])
    ensemble.combine(proj, log=lambda m: None)
    assert ensemble.info(proj)["candidates"] == [1, 5, 7]


def test_a_candidate_that_fires_too_early_is_ranked_last(proj, monkeypatch):
    from wakesmith import candidates as cands

    candidates(proj, picked=5, caught={1: 40, 2: 61, 3: 55, 4: 61, 5: 58, 6: 30, 7: 50, 8: 20})
    f = proj.path("mww", "candidates", "pick.json")
    pick = json.loads(f.read_text())
    for c in pick["candidates"]:
        c["fires_ms"] = cands.EARLY_MS - 1 if c["n"] in (2, 4) else cands.EARLY_MS + 100
    f.write_text(json.dumps(pick))
    fake_build(monkeypatch, [])
    ensemble.combine(proj, log=lambda m: None)
    assert ensemble.info(proj)["candidates"] == [3, 5, 7]  # s2 and s4 catch most but fire early


def test_over_the_cap_is_refused_and_the_earlier_model_kept(proj, monkeypatch):
    candidates(proj)
    calls = []
    fake_build(monkeypatch, calls)
    ensemble.combine(proj, [1, 2, 3], log=lambda m: None)
    before = ensemble.model_path(proj).read_bytes()
    with pytest.raises(ValueError, match=r"has 266 operators.*more than 256.*about 3 fit"):
        ensemble.combine(proj, [1, 2, 3, 4], log=lambda m: None)
    assert ensemble.model_path(proj).read_bytes() == before
    assert ensemble.info(proj)["candidates"] == [1, 2, 3]
    assert not list(ensemble.folder(proj).glob(".build-*"))


def test_without_a_pick_the_first_ones_by_number(proj, monkeypatch):
    candidates(proj)
    proj.path("mww", "candidates", "pick.json").unlink()
    calls = []
    fake_build(monkeypatch, calls)
    ensemble.combine(proj, log=lambda m: None)
    assert ensemble.info(proj)["candidates"] == [1, 2, 3]


def test_an_older_combined_model_over_the_cap_isnt_exported(proj):
    from wakesmith import export

    ensemble.model_path(proj).parent.mkdir(parents=True)
    ensemble.model_path(proj).write_bytes(
        tflite([5 * 54 + 2, 5 * 12])
    )  # 5 candidates, before 0.4.14
    (ensemble.folder(proj) / "combined.json").write_text(
        json.dumps({"candidates": [1, 2, 3, 4, 5]})
    )
    assert ensemble.info(proj)
    with pytest.raises(ValueError, match=r"332 operators.*combine"):
        export.use_combined(proj, True)
    proj.microwakeword.combine = True
    with pytest.raises(ValueError):
        export.export(proj)
    assert export.use_combined(proj, False) is None  # the kept candidate still exports


def test_a_training_run_exports_the_kept_candidate_instead(proj, monkeypatch):
    from wakesmith import export, mww, pipeline

    ensemble.model_path(proj).parent.mkdir(parents=True)
    ensemble.model_path(proj).write_bytes(tflite([5 * 54 + 2, 5 * 12]))  # before 0.4.14: too big
    (ensemble.folder(proj) / "combined.json").write_text(
        json.dumps({"candidates": [1, 2, 3, 4, 5]})
    )
    mww.model_path(proj).parent.mkdir(parents=True)
    mww.model_path(proj).write_bytes(tflite([56, 12]))
    proj.microwakeword.combine = True
    tagged, said = [], []
    monkeypatch.setattr(
        export, "tag_frontend", lambda src, dst, fe: tagged.append(src) or dst.write_bytes(b"m")
    )
    out = pipeline._run_stage(proj, "export", None, said.append)
    assert out["files"] and tagged == [mww.model_path(proj)]
    assert any("kept candidate instead" in m for m in said)


def test_the_combined_model_records_and_is_checked_against_its_rounds_recordings(proj, monkeypatch):
    from wakesmith import evaluate
    from wakesmith import real as realmod

    candidates(proj)
    f = proj.path("mww", "candidates", "pick.json")
    pick = json.loads(f.read_text())
    pick.update(recordings="fp1", split={"pick": [], "report": []})  # the halves keep their own key
    f.write_text(json.dumps(pick))
    fake_build(monkeypatch, [])
    ensemble.combine(proj, log=lambda m: None)
    assert ensemble.info(proj)["recordings"] == "fp1"
    said = []
    monkeypatch.setattr(realmod, "held_fingerprint", lambda p: "fp1")
    monkeypatch.setattr(evaluate, "RealData", lambda p: False)
    evaluate.score_combined(proj, log=said.append)
    assert not any("not scored" in m for m in said)
    monkeypatch.setattr(realmod, "held_fingerprint", lambda p: "fp2")
    evaluate.score_combined(proj, log=said.append)
    assert any("not scored" in m for m in said)


def test_a_combined_model_without_a_record_is_not_scored_once_recordings_are_prepared(
    proj, monkeypatch
):
    from wakesmith import evaluate
    from wakesmith import real as realmod

    candidates(proj)  # a pick.json from before: no "recordings"
    fake_build(monkeypatch, [])
    ensemble.combine(proj, log=lambda m: None)
    monkeypatch.setattr(realmod, "held_fingerprint", lambda p: "fp")
    monkeypatch.setattr(evaluate, "RealData", lambda p: False)
    said = []
    evaluate.score_combined(proj, log=said.append)
    assert not any("not scored" in m for m in said)  # recordings not prepared by this version yet
    proj.set_state(real={"status": "done", "devices": "x"})
    evaluate.score_combined(proj, log=said.append)
    assert any("not scored" in m for m in said)


def test_a_combined_model_without_its_combined_json_is_not_scored_on_new_recordings(
    proj, monkeypatch
):
    from wakesmith import evaluate
    from wakesmith import real as realmod

    ensemble.model_path(proj).parent.mkdir(parents=True)
    ensemble.model_path(proj).write_bytes(tflite([56, 12]))  # no combined.json beside it
    proj.set_state(real={"status": "done", "devices": "x"})
    monkeypatch.setattr(realmod, "held_fingerprint", lambda p: "fp")
    monkeypatch.setattr(evaluate, "RealData", lambda p: False)
    said = []
    evaluate.score_combined(proj, log=said.append)
    assert any("not scored" in m for m in said)


def test_the_combined_model_records_the_loudness_range_its_candidates_learned_at(proj, monkeypatch):
    from wakesmith import mww

    candidates(proj)
    fake_build(monkeypatch, [])
    ensemble.combine(proj, log=lambda m: None)
    info = ensemble.info(proj)
    assert info["gain_db"] == list(mww.OLD_GAIN_DB)  # candidates from before the record
    assert mww.trained_gain(proj, info) == mww.OLD_GAIN_DB
    assert mww.trained_gain(proj, {}) == mww.OLD_GAIN_DB  # a combined.json from before 0.4.18
    root = proj.path("mww", "candidates")
    for s in root.glob("s*"):
        (s / "recipe.json").write_text(json.dumps({"gain_db": [-24.0, 6.0]}))
    ensemble.combine(proj, log=lambda m: None)
    assert ensemble.info(proj)["gain_db"] == [-24.0, 6.0]
    assert mww.trained_gain(proj, ensemble.info(proj)) == (-24.0, 6.0)
