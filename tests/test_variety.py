"""0.4.14: samples.variety "wide": slower speeds and punctuated readings of every synthetic text."""

import pytest

from wakesmith import project, synth
from wakesmith.tts import generate as G


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "projects"))
    return project.create("hey jarvis", negatives=["jarvis"])


def test_punctuated_reads_each_text_several_ways():
    got = G.punctuated(["hey jarvis", "computer"])
    assert got[:6] == [
        "hey jarvis", "hey jarvis.", "hey jarvis?", "hey jarvis!", "hey, jarvis", "hey... jarvis",
    ]  # fmt: skip
    assert got[6:] == ["computer", "computer.", "computer?", "computer!"]  # one word: no comma
    assert G.punctuated(["hey jarvis", "hey jarvis"]) == G.punctuated(["hey jarvis"])


def test_wide_speeds_reach_slower_than_standard():
    assert max(G.WIDE_LENGTH_SCALES) > max(G.VoiceSettings().length_scales)
    assert set(G.VoiceSettings().length_scales) <= set(G.WIDE_LENGTH_SCALES)


def _run(proj, monkeypatch):
    calls = []
    monkeypatch.setattr(synth.assets, "fetch", lambda a, **k: a.local)
    monkeypatch.setattr(
        synth,
        "generate",
        lambda texts, *a, **k: calls.append((texts, k)) or {"written": 0, "failed": 0},
    )
    synth.run_part(proj, "positive", "cpu", 8)
    return calls


def test_run_part_uses_wide_texts_and_speeds(proj, monkeypatch):
    calls = _run(proj, monkeypatch)
    assert (
        calls
        and calls[0][1]["settings"] is None
        and calls[0][0] == synth.phrases_for(proj, "positive")
    )
    proj.samples.variety = "wide"
    calls = _run(proj, monkeypatch)
    texts, kw = calls[0]
    assert texts == G.punctuated(synth.phrases_for(proj, "positive"))
    assert tuple(kw["settings"].length_scales) == G.WIDE_LENGTH_SCALES
    proj.samples.variety = "loud"
    with pytest.raises(ValueError, match="samples.variety"):
        _run(proj, monkeypatch)


def test_clear_trims_the_ends_but_keeps_the_pause_inside_the_phrase():
    import numpy as np

    from wakesmith import mww

    rng = np.random.default_rng(0)
    t = np.arange(8000) / 16000
    word = (0.3 * np.sin(2 * np.pi * 150 * t) * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))
            + 0.05 * rng.standard_normal(8000)).astype(np.float32)  # fmt: skip
    quiet = lambda n: np.zeros(n, np.float32)
    a = np.concatenate([quiet(8000), word, quiet(6400), word, quiet(8000)])  # "hey ... jarvis"
    b = mww.trim_ends(a)
    assert len(b) < len(a) - 12000  # most of the quiet before and after is gone
    silent = np.flatnonzero(np.abs(b) > 0)
    assert np.diff(silent).max() >= 6000  # the pause between the words is still there
