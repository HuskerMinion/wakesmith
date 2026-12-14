"""`wakesmith bench`: models compared at a baseline's false-wake level, scored by a device engine."""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from wakesmith import bench, engine, export
from wakesmith.cli import app

# A stand-in for the device engine: the same environment variables; each clip's peak is its loudness
# (times FAKE_STRENGTH). It logs the front end, the lead-in and whether the model it got was tagged.
FAKE = textwrap.dedent(
    """\
    #!{py}
    import json, os, sys, wave
    import numpy as np
    d = os.environ["VPWAKE_DIR"]; mid = os.environ["VPWAKE_ID"]
    man = json.load(open(os.path.join(d, mid + ".json")))
    model = open(os.path.join(d, man["model"]), "rb").read()
    log = os.environ.get("FAKE_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps({{"front": os.environ["VPWAKE_HA"], "tagged": b"mww_feature_frontend" in model,
                                 "prime": os.environ["VPWAKE_PRIME"]}}) + "\\n")
    k = float(os.environ.get("FAKE_STRENGTH", "1"))
    with open(os.environ["VPWAKE_OUT"], "w") as out:
        out.write("# fake\\n")
        for line in open(os.environ["VPWAKE_LIST"]):
            name, path = line.rstrip("\\n").split("\\t")
            with wave.open(path) as w:
                a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            peak = min(1.0, k * float(np.abs(a.astype(np.float64)).max()) / 32767)
            out.write(f"{{name}}\\t{{peak:.4f}}\\t0\\t0\\t-1\\t0\\n")
    """
)


def _wav(path, level):
    a = np.full(1600, int(level * 32767), np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(a.tobytes())


def _tiny_tflite() -> bytes:
    import tensorflow as tf

    m = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(1)])
    return tf.lite.TFLiteConverter.from_keras_model(m).convert()


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    exe = tmp_path / "fake_engine"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.jsonl"))
    return exe


def _clip_list(tmp_path, rows):
    lines = []
    for name, level, label, *group in rows:
        p = tmp_path / f"{name.replace('|', '_')}.wav"
        _wav(p, level)
        lines.append("\t".join([name, str(p), label, *group]))
    f = tmp_path / "clips.tsv"
    f.write_text("# test\n" + "\n".join(lines) + "\n")
    return f


def test_load_clips_groups_by_column_or_name_prefix(tmp_path):
    f = _clip_list(
        tmp_path, [("h3|a", 0.5, "call"), ("b", 0.5, "false"), ("c", 0.5, "miss", "new")]
    )
    got = {c.name: c.group for c in bench.load_clips(f)}
    assert got == {"h3|a": "h3", "b": "all", "c": "new"}


@pytest.mark.parametrize("bad", ["x\t/p\tlong", "x\t/p"])
def test_load_clips_rejects_bad_lines(tmp_path, bad):
    f = tmp_path / "c.tsv"
    f.write_text(bad + "\n")
    with pytest.raises(ValueError):
        bench.load_clips(f)


def _clips(spec):
    return [bench.Clip(n, None, lab, g) for n, lab, g in spec]


def test_compare_matches_each_model_to_the_baselines_false_count():
    clips = _clips(
        [
            ("c1", "call", "h"),
            ("c2", "miss", "h"),
            ("f1", "false", "h"),
            ("f2", "false", "g"),
            ("p1", "call", "playing"),
            ("pf", "false", "playing"),
        ]
    )
    base = {"c1": 0.9, "c2": 0.7, "f1": 0.8, "f2": 0.5, "p1": 0.8, "pf": 0.6}
    other = {"c1": 0.95, "c2": 0.9, "f1": 0.92, "f2": 0.85, "p1": 0.9, "pf": 0.9}
    r = bench.compare({"base": base, "new": other}, clips, "base", 0.79, {"playing": 0.75})
    assert r["budget"] == 1  # f1 >= 0.79
    rows = {x["model"]: x for x in r["rows"]}
    assert rows["base"]["calls"] == {"h": 1}
    # new: false at 0.85 is 2 (0.92, 0.85 >= 0.85), at 0.851 it is 1 -> cutoff 0.851, both calls >= it
    assert (
        rows["new"]["cutoff"] == 0.851
        and rows["new"]["false"] == 1
        and rows["new"]["calls"] == {"h": 2}
    )
    # playing: baseline 0 false at 0.75 -> new needs > 0.9: cutoff 0.901, p1 (0.9) no longer counts
    assert rows["new"]["separate"]["playing"] == {"cutoff": 0.901, "false": 0, "calls": 0}
    assert "playing" not in r["groups"]  # separate groups stay out of the main budget
    assert "| new | 0.851 | 1 | 2 |" in bench.format_table(r)


def test_untagged_copy_drops_only_the_frontend_tag(tmp_path):
    src = tmp_path / "m.tflite"
    src.write_bytes(_tiny_tflite())
    tagged = tmp_path / "t.tflite"
    export.tag_frontend(src, tagged, "zserge")
    out = tmp_path / "u.tflite"
    engine.untagged_copy(tagged, out)
    assert export.model_frontend(tagged) == "zserge" and export.model_frontend(out) is None
    from tensorflow.lite.tools import flatbuffer_utils as fu

    def names(f):
        return [m.name for m in fu.read_model(str(f)).metadata or []]

    assert names(out) == names(src)


def test_engine_scores_an_untagged_copy_at_the_asked_gain(tmp_path, fake_engine):
    src = tmp_path / "m.tflite"
    src.write_bytes(_tiny_tflite())
    tagged = tmp_path / "t.tflite"
    export.tag_frontend(src, tagged, "zserge")
    w = tmp_path / "a.wav"
    _wav(w, 0.5)
    s0 = engine.score(fake_engine, tagged, [("a", w)], front="exact")
    s12 = engine.score(fake_engine, tagged, [("a", w)], front="exact", gain_db=-12)
    assert s0["a"] == pytest.approx(0.5, abs=1e-3)
    assert s12["a"] == pytest.approx(0.5 * 10 ** (-12 / 20), abs=1e-3)
    log = [json.loads(x) for x in Path(os.environ["FAKE_LOG"]).read_text().splitlines()]
    assert all(x["front"] == "1" and not x["tagged"] and x["prime"] == "3" for x in log)


def test_engine_path_needs_an_engine(monkeypatch, tmp_path):
    monkeypatch.delenv(engine.ENV, raising=False)
    with pytest.raises(ValueError, match="WAKESMITH_DEVICE_ENGINE"):
        engine.engine_path()
    with pytest.raises(ValueError, match="not an executable"):
        engine.engine_path(tmp_path / "missing")


def test_bench_command_prints_the_matched_table_and_caches(tmp_path, fake_engine, monkeypatch):
    f = _clip_list(
        tmp_path,
        [
            ("h|c1", 0.9, "call"),
            ("h|c2", 0.6, "call"),
            ("h|f1", 0.7, "false"),
            ("h|f2", 0.3, "false"),
        ],
    )
    m = tmp_path / "m.tflite"
    m.write_bytes(_tiny_tflite())
    m2 = tmp_path / "m2.tflite"
    export.tag_frontend(m, m2, "zserge")  # a different file, same weights
    monkeypatch.setenv(engine.ENV, str(fake_engine))
    args = [
        "bench",
        str(f),
        f"base={m}",
        f"new={m2}",
        "--baseline",
        "base",
        "--cutoff",
        "0.79",
        "--save",
        str(tmp_path / "out.json"),
    ]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0, res.output
    assert "matched to base @0.790: 0 false" in res.output
    assert "| new | 0.701 | 0 | 1 |" in res.output
    n_runs = len(Path(os.environ["FAKE_LOG"]).read_text().splitlines())
    assert CliRunner().invoke(app, args).exit_code == 0
    assert (
        len(Path(os.environ["FAKE_LOG"]).read_text().splitlines()) == n_runs
    )  # cached: no new engine runs
    assert json.loads((tmp_path / "out.json").read_text())["zserge 0 dB"]["budget"] == 0


def test_a_changed_clip_or_engine_scores_again(tmp_path):
    f = _clip_list(tmp_path, [("h|c1", 0.9, "call"), ("h|f1", 0.3, "false")])
    clips = bench.load_clips(f)
    m = tmp_path / "m.tflite"
    m.write_bytes(b"model")
    calls = []

    def scorer(tflite, pairs, fe, g):
        calls.append(1)
        return {n: 0.5 for n, _ in pairs}

    cache = tmp_path / "cache"
    bench.cached_scores(cache, m, clips, "zserge", 0, scorer, "engine-a")
    bench.cached_scores(cache, m, clips, "zserge", 0, scorer, "engine-a")
    assert len(calls) == 1
    bench.cached_scores(cache, m, clips, "zserge", 0, scorer, "engine-b")  # a rebuilt engine
    assert len(calls) == 2
    _wav(clips[0].path, 0.4)  # recorded again at the same path
    os.utime(clips[0].path, ns=(1, 1))
    bench.cached_scores(cache, m, clips, "zserge", 0, scorer, "engine-b")
    assert len(calls) == 3
    assert not list(cache.glob("*.tmp"))  # written whole


def test_engine_output_it_cant_read_is_an_error(tmp_path):
    f = tmp_path / "scores.tsv"
    f.write_text("# x\nonly-a-name\n")
    with pytest.raises(RuntimeError, match="unreadable"):
        engine.read_scores(f)


def test_a_wav_the_engine_cant_take_is_refused_at_every_gain(tmp_path, fake_engine):
    import soundfile as sf

    m = tmp_path / "m.tflite"
    m.write_bytes(_tiny_tflite())
    w = tmp_path / "stereo.wav"
    sf.write(str(w), np.zeros((1600, 2), np.int16), 16000, subtype="PCM_16")
    for g in (0, -12):
        with pytest.raises(ValueError, match="want 16 kHz mono"):
            engine.score(fake_engine, m, [("a", w)], gain_db=g)


def test_a_hung_engine_is_stopped(tmp_path, monkeypatch):
    exe = tmp_path / "slow"
    exe.write_text(f"#!{sys.executable}\nimport time; time.sleep(30)\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(engine, "TIMEOUT_S", 0)
    m = tmp_path / "m.tflite"
    m.write_bytes(_tiny_tflite())
    w = tmp_path / "a.wav"
    _wav(w, 0.5)
    with pytest.raises(RuntimeError, match="still running"):
        engine.score(exe, m, [("a", w)])


def test_the_untagged_copy_keeps_no_trace_of_the_tag(tmp_path):
    src = tmp_path / "m.tflite"
    src.write_bytes(_tiny_tflite())
    tagged = tmp_path / "t.tflite"
    export.tag_frontend(src, tagged, "zserge")
    out = tmp_path / "u.tflite"
    engine.untagged_copy(tagged, out)
    assert b"zserge" not in out.read_bytes()


@pytest.mark.parametrize(
    "models, msg",
    [(["a={m}", "a={m}"], "given twice"), (["={m}"], "want NAME")],
)
def test_bench_refuses_unclear_model_names(tmp_path, fake_engine, monkeypatch, models, msg):
    f = _clip_list(tmp_path, [("h|c1", 0.9, "call")])
    m = tmp_path / "m.tflite"
    m.write_bytes(_tiny_tflite())
    monkeypatch.setenv(engine.ENV, str(fake_engine))
    args = ["bench", str(f), *[x.format(m=m) for x in models], "--baseline", "a", "--cutoff", "0.8"]
    res = CliRunner().invoke(app, args)
    assert res.exit_code != 0 and msg in res.output


def test_bench_says_why_it_cant_start_and_takes_tflm_for_exact(tmp_path, fake_engine, monkeypatch):
    f = _clip_list(tmp_path, [("h|c1", 0.9, "call"), ("h|f1", 0.3, "false")])
    m = tmp_path / "m.tflite"
    m.write_bytes(_tiny_tflite())
    monkeypatch.delenv(engine.ENV, raising=False)
    args = ["bench", str(f), f"a={m}", "--baseline", "a", "--cutoff", "0.8"]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 1 and "error: no device engine" in res.output
    res = CliRunner().invoke(app, [*args, "--engine", str(fake_engine), "--front", "tflm"])
    assert res.exit_code == 0 and "## exact 0 dB" in res.output
    assert json.loads(Path(os.environ["FAKE_LOG"]).read_text().splitlines()[-1])["front"] == "1"


def test_a_damaged_or_foreign_cache_scores_again(tmp_path):
    f = _clip_list(tmp_path, [("h|c1", 0.9, "call")])
    clips = bench.load_clips(f)
    m = tmp_path / "m.tflite"
    m.write_bytes(b"model")
    calls = []

    def scorer(tflite, pairs, fe, g):
        calls.append(1)
        return {n: 0.5 for n, _ in pairs}

    cache = tmp_path / "cache"
    bench.cached_scores(cache, m, clips, "zserge", 0, scorer)
    (cached,) = cache.glob("*.json")
    for bad in ("[1, 2]", "{}", "not json"):
        cached.write_text(bad)
        assert bench.cached_scores(cache, m, clips, "zserge", 0, scorer) == {"h|c1": 0.5}
    assert len(calls) == 4


def test_only_a_wav_file_goes_to_the_engine(tmp_path):
    import soundfile as sf

    f = tmp_path / "a.flac"
    sf.write(str(f), np.zeros(1600, np.int16), 16000, subtype="PCM_16", format="FLAC")
    with pytest.raises(ValueError, match="FLAC"):
        engine.check_wav(f)
