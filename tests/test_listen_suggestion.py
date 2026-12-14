"""Whisper listens again to the unclear clips: a suggestion a person accepts with one key, never a label."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from wakesmith import project, rounds

UI_TOKEN = "t" * 22


class _Whisper:
    """Writes a transcript and listens for the phrase, from tables by clip name."""

    def __init__(self, said: dict[str, str], heard: dict[str, float]):
        self.said, self.heard, self.listened = said, heard, []

    def __call__(self, paths):
        return [self.said[p.name] for p in paths]

    def heard_phrase(self, paths, forms):
        assert forms == ["hey jarvis"]
        self.listened += [p.name for p in paths]
        return [self.heard[p.name] for p in paths]


class _Plain:
    """A stand-in that only transcribes."""

    def __call__(self, paths):
        return ["hey" for _ in paths]


def _clip(i, text=None, suggestion=None, label=None, score=0.99):
    """score 0.99: the model fired (above the word's cutoff); 0.2: it didn't."""
    return {
        "id": f"den/{i}.wav",
        "device": "den",
        "at": f"2026-12-0{i + 1}T10:00:00Z",
        "score": score,
        "text": text,
        "suggestion": suggestion,
        "label": label,
    }


def _put(p, clips):
    """Save the clips' index and put a file in the inbox for each (Whisper only reads clips that are there)."""
    rounds._save(p, clips)
    for c in clips:
        f = rounds.file(p, c["id"])
        f.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(f), np.zeros(1600, np.int16), 16000, subtype="PCM_16")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "data" / "projects"))
    return tmp_path


@pytest.fixture
def proj(home):
    return project.create("hey jarvis", negatives=["jarvis"])


def test_sounds_like_leaves_the_middle_to_a_person():
    assert rounds.sounds_like(None) is None
    assert rounds.sounds_like(-0.4) == "wake"
    assert rounds.sounds_like(rounds.SOUNDS_WAKE - 0.1) is None
    assert rounds.sounds_like(-12.0) is None
    assert rounds.sounds_like(rounds.SOUNDS_NOT - 0.1) == "not_wake"


def test_only_unlabeled_unclear_clips_are_listened_to_and_none_is_labeled(proj):
    _put(proj, [_clip(i, score=0.2 if i == 2 else 0.99) for i in range(4)])
    w = _Whisper(
        {"0.wav": "Hey Jarvis.", "1.wav": "hey there", "2.wav": "the news", "3.wav": "hey"},
        {"1.wav": -1.2, "3.wav": -24.0},
    )
    r = rounds.transcribe(proj, whisper=w)
    assert r == {"transcribed": 4, "listened": 2}
    got = {c["id"]: c for c in rounds.load(proj)}
    assert sorted(w.listened) == ["1.wav", "3.wav"]
    assert got["den/1.wav"]["heard"] == -1.2 and got["den/3.wav"]["heard"] == -24.0
    assert "heard" not in got["den/0.wav"] and "heard" not in got["den/2.wav"]
    assert all(c["label"] is None for c in got.values())


def test_clips_from_before_are_listened_to_once(proj):
    _put(
        proj,
        [
            _clip(0, "Yeah.", "unclear"),
            _clip(1, "hey", "unclear", label="not_wake"),  # a person already decided
        ],
    )
    w = _Whisper({}, {"0.wav": -3.0})
    assert rounds.transcribe(proj, whisper=w) == {"transcribed": 0, "listened": 1}
    assert rounds.transcribe(proj, whisper=w) == {"transcribed": 0}
    assert w.listened == ["0.wav"]


def test_a_stand_in_without_listening_only_transcribes(proj):
    _put(proj, [_clip(0)])
    assert rounds.transcribe(proj, whisper=_Plain()) == {"transcribed": 1, "listened": 0}
    (c,) = rounds.load(proj)
    assert c["suggestion"] == "unclear" and "heard" not in c


def test_the_page_gets_the_suggestion_until_a_person_labels(proj):
    from fastapi.testclient import TestClient

    from wakesmith.web.server import create_app

    rounds._save(
        proj,
        [
            {**_clip(0, "Yeah.", "unclear"), "heard": -1.0},
            {**_clip(1, "hey", "unclear"), "heard": -10.0},
            {**_clip(2, "hey", "unclear"), "heard": -30.0},
        ],
    )
    c = TestClient(create_app(UI_TOKEN, {"host": "127.0.0.1", "port": 8765, "https": False}))

    def sounds():
        r = c.get(f"/api/projects/{proj.name}/devices?token={UI_TOKEN}")
        assert r.status_code == 200
        return {x["id"]: x.get("sounds") for x in r.json()["clips"]}

    assert sounds() == {"den/0.wav": "wake", "den/1.wav": None, "den/2.wav": "not_wake"}
    rounds.label(proj, {"den/0.wav": "not_wake"})  # the person heard otherwise
    assert sounds()["den/0.wav"] is None
    assert "sounds" not in rounds.load(proj)[0]  # shown on the page, never stored as a label


def test_a_fired_clip_with_none_of_the_words_waits_for_whisper_and_a_person(proj):
    """ "Yeah." on a clip the model fired on is often a call: not labeled "not the phrase" by itself
    unless Whisper, listening again, clearly hears no call. A near miss with none of the words still is."""
    _put(proj, [_clip(0), _clip(1), _clip(2), _clip(3, score=0.2)])
    w = _Whisper(
        {"0.wav": "Yeah.", "1.wav": "Okay.", "2.wav": "Thank you.", "3.wav": "the news"},
        {"0.wav": -2.0, "1.wav": -11.0, "2.wav": -26.0},
    )
    assert rounds.transcribe(proj, whisper=w) == {"transcribed": 4, "listened": 3}
    assert rounds.accept_suggestions(proj) == 2
    got = {c["id"]: c for c in rounds.load(proj)}
    assert got["den/0.wav"]["label"] is None  # sounds like a call: a person accepts with Enter
    assert got["den/1.wav"]["label"] is None  # Whisper isn't sure: a person listens
    assert got["den/2.wav"]["label"] == "not_wake" and got["den/2.wav"]["auto"]  # found again later
    assert got["den/3.wav"]["label"] == "not_wake"  # the model didn't fire: as before
    assert rounds.to_check(rounds.load(proj)) == 2
    assert set(rounds.check_order(rounds.load(proj), 0.9)) == {"den/0.wav", "den/1.wav"}


def test_fired_follows_the_kind_or_the_cutoff_in_the_name():
    assert rounds.fired({"id": "a/1.wav", "kind": "wake", "score": 0.1}, 0.9)
    assert not rounds.fired({"id": "a/1.wav", "kind": "nearmiss", "score": 0.99}, 0.9)
    assert rounds.fired({"id": "a/1.wav", "kind": "gated", "score": 0.1}, 0.9)  # the gate held it
    assert rounds.fired({"id": "a/1.wav", "kind": "mistake"}, 0.9)
    assert rounds.fired({"id": "a/1-s1-p0.80-c0.75.wav", "score": 0.8}, 0.9)
    assert not rounds.fired({"id": "a/1.wav", "score": 0.8}, 0.9)


def test_a_clip_whose_file_is_gone_doesnt_stop_the_sync(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear")])
    rounds.file(proj, "den/0.wav").unlink()  # removed by hand

    class Reads(_Whisper):
        def heard_phrase(self, paths, forms):
            for p in paths:
                p.read_bytes()  # a missing file raises, as soundfile would
            return super().heard_phrase(paths, forms)

    w = Reads({}, {"1.wav": -2.0})
    assert rounds.transcribe(proj, whisper=w) == {"transcribed": 0, "listened": 1}
    assert w.listened == ["1.wav"]


def test_a_damaged_clip_is_not_tried_again(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear")])
    rounds.file(proj, "den/0.wav").write_bytes(b"not a wav")
    w = _Whisper({}, {"1.wav": -2.0})
    assert rounds.transcribe(proj, whisper=w)["listened"] == 2
    got = {c["id"]: c for c in rounds.load(proj)}
    assert got["den/0.wav"]["heard"] is None and got["den/1.wav"]["heard"] == -2.0
    assert w.listened == ["1.wav"]
    assert rounds.transcribe(proj, whisper=w) == {"transcribed": 0}  # not tried again


def test_when_whisper_itself_fails_the_clips_stay_to_listen_to(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear")])

    class Offline(_Whisper):
        def heard_phrase(self, paths, forms):
            raise OSError("can't download the model")

    r = rounds.transcribe(proj, whisper=Offline({}, {}))
    assert r["listened"] == 0 and "download" in r["listen_error"]
    assert "heard" not in rounds.load(proj)[0]  # tried again next time


def test_a_sync_goes_on_when_listening_again_runs_out_of_memory(proj, tmp_path):
    from wakesmith import clipsync

    clips = [
        {**_clip(0, "Yeah.", "unclear"), "model": "hey_jarvis"},
        {**_clip(1, "the news", "not_wake", score=0.2), "model": "hey_jarvis"},
    ]
    _put(proj, clips)
    src = tmp_path / "incoming"
    src.mkdir()

    class OutOfMemory(_Whisper):
        def heard_phrase(self, paths, forms):
            raise RuntimeError("CUDA out of memory")

    r = clipsync.sync(proj, str(src), "hey_jarvis", "cpu", whisper=OutOfMemory({}, {}))
    assert "out of memory" in r["listen_error"] and "listening again failed" in clipsync.describe(r)
    got = {c["id"]: c for c in rounds.load(proj)}
    assert got["den/1.wav"]["label"] == "not_wake"  # the sync still labeled the clear clip
    assert "heard" not in got["den/0.wav"]


def test_a_new_version_still_trains_when_the_sync_fails(proj, monkeypatch):
    from wakesmith import clipsync, versions

    proj.devices.source = "/nonexistent"

    def boom(*a, **k):
        raise RuntimeError("transcribing needs Whisper")

    monkeypatch.setattr(clipsync, "sync", boom)
    out = versions.prepare(proj, log=lambda m: None)
    assert "Whisper" in out["sync_error"]


def test_nothing_listened_for_is_no_suggestion(tmp_path):
    import contextlib
    from types import SimpleNamespace as NS

    f = tmp_path / "a.wav"
    sf.write(str(f), np.zeros(1600, np.int16), 16000, subtype="PCM_16")
    w = object.__new__(rounds._Whisper)
    feats = NS(to=lambda *a: None)
    w.fw, w.device, w.dtype, w.language = None, "cpu", None, "en"
    w.torch = NS(inference_mode=contextlib.nullcontext)
    w.proc = lambda *a, **k: NS(input_features=feats)
    w.proc.tokenizer = NS(convert_tokens_to_ids=lambda t: [0] * len(t), encode=lambda *a, **k: [1])
    w.model = NS(model=NS(encoder=lambda x: NS(last_hidden_state=None)))
    assert w.heard_phrase([f], ["123"]) == [None]  # a form with no words to listen for
    assert rounds.sounds_like(None) is None


def test_the_count_for_a_person_leaves_out_what_a_sync_labels_by_itself(proj):
    clear_no = {**_clip(0, "Yeah.", "unclear"), "heard": -30.0}  # fired, clearly no call
    call = _clip(1, "Hey Jarvis.", "wake")
    _put(proj, [clear_no, call])
    clips = rounds.load(proj)
    assert rounds.to_check(clips) == 2  # without the word: as before
    assert rounds.to_check(clips, proj) == 1  # the call waits: the setting is off
    proj.devices.auto_label_phrase = True
    assert rounds.to_check(clips, proj) == 0
    assert rounds.accept_suggestions(proj) == 2  # the same rule labels both


def test_listening_stays_within_the_clips_asked_for(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear"), _clip(2)])
    w = _Whisper({"2.wav": "Hey Jarvis."}, {"0.wav": -2.0, "1.wav": -3.0})
    rounds.transcribe(proj, whisper=w, ids={"den/0.wav", "den/2.wav"})
    assert w.listened == ["0.wav"]


def test_whisper_isnt_loaded_for_clips_it_cant_reach(proj):
    rounds._save(proj, [_clip(0, "Yeah.", "unclear")])  # no file in the inbox
    built = []
    orig = rounds._Whisper
    try:
        rounds._Whisper = lambda *a, **k: built.append(1)
        assert rounds.transcribe(proj) == {"transcribed": 0}
    finally:
        rounds._Whisper = orig
    assert built == []


def test_a_sync_listens_again_to_unclear_clips_left_from_before(proj, tmp_path):
    from wakesmith import clipsync

    # transcribed by an earlier sync (or an earlier wakesmith), never listened to again
    old = {**_clip(0, "Yeah.", "unclear"), "model": "hey_jarvis"}
    other = {**_clip(1, "Yeah.", "unclear"), "model": "okay_nabu"}  # another word's clip
    _put(proj, [old, other])
    src = tmp_path / "incoming"
    src.mkdir()
    w = _Whisper({}, {"0.wav": -24.0, "1.wav": -24.0})
    r = clipsync.sync(proj, str(src), "hey_jarvis", "cpu", whisper=w)
    assert w.listened == ["0.wav"] and r["listened"] == 1 and r["transcribed"] == 0
    got = {c["id"]: c for c in rounds.load(proj)}
    assert got["den/0.wav"]["label"] == "not_wake" and got["den/0.wav"]["auto"]
    assert got["den/1.wav"]["label"] is None
    w.listened.clear()
    clipsync.sync(proj, str(src), "hey_jarvis", "cpu", whisper=w)
    assert w.listened == []  # once only


def test_transcribe_on_the_command_line_labels_the_clear_clips(proj, monkeypatch):
    from typer.testing import CliRunner

    from wakesmith.cli import app

    _put(proj, [_clip(0, "the news", "not_wake", score=0.2)])
    monkeypatch.setattr(rounds, "transcribe", lambda *a, **k: {"transcribed": 0})
    res = CliRunner().invoke(app, ["clips", "transcribe", str(proj.dir), "--device", "cpu"])
    assert res.exit_code == 0, res.output
    assert "1 labeled by themselves" in res.output
    assert rounds.load(proj)[0]["label"] == "not_wake"


def test_a_label_a_person_cleared_is_not_set_again_by_itself(proj):
    proj.devices.auto_label_phrase = True
    _put(proj, [_clip(0, "Hey Jarvis.", "wake"), {**_clip(1, "Yeah.", "unclear"), "heard": -30.0}])
    assert rounds.accept_suggestions(proj) == 2
    rounds.label(proj, {"den/0.wav": None, "den/1.wav": None})  # a person takes them back
    assert rounds.accept_suggestions(proj) == 0
    clips = rounds.load(proj)
    assert all(c["label"] is None for c in clips)
    # they wait for that person: counted, listed and ordered alike
    assert rounds.to_check(clips, proj) == 2
    assert all(rounds.needs_person(c, proj) for c in clips)
    assert set(rounds.check_order(clips, 0.9, proj)) == {"den/0.wav", "den/1.wav"}


def test_the_list_and_its_count_agree_on_what_a_sync_labels(proj):
    proj.devices.auto_label_phrase = True
    _put(proj, [_clip(0, "Hey Jarvis.", "wake"), _clip(1, "hey there", "unclear")])
    clips = rounds.load(proj)
    assert rounds.to_check(clips, proj) == 1
    assert rounds.check_order(clips, 0.9, proj) == ["den/1.wav"]


def test_the_sync_line_says_what_listening_again_did():
    from wakesmith import clipsync

    r = {
        "new": 0,
        "transcribed": 0,
        "listened": 3,
        "auto_labelled": 2,
        "to_check": 1,
        "wake": 0,
        "not_wake": 0,
        "unclear": 0,
        "device": "cpu",
    }
    line = clipsync.describe(r)
    assert (
        "Whisper listened again to 3 unclear clip(s)" in line and "2 labeled by themselves" in line
    )
    old = {k: v for k, v in r.items() if k not in ("listened", "auto_labelled")}  # an older record
    assert "listened" not in clipsync.describe(old)


def test_the_page_can_ask_for_the_listen_a_sync_would_do(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear", label="wake")])
    assert rounds.summary(proj)["to_listen"] == 1
    rounds.transcribe(proj, whisper=_Whisper({}, {"0.wav": -3.0}))
    assert rounds.summary(proj)["to_listen"] == 0


def test_no_whisper_installed_doesnt_stop_a_listen_only_run(proj, monkeypatch):
    _put(proj, [_clip(0, "Yeah.", "unclear")])

    def missing(*a, **k):
        raise ImportError("No module named 'transformers'")

    monkeypatch.setattr(rounds, "_Whisper", missing)
    r = rounds.transcribe(proj)
    assert r["listened"] == 0 and "transformers" in r["listen_error"]


def test_transcribe_on_the_command_line_fails_when_listening_again_fails(proj, monkeypatch):
    from typer.testing import CliRunner

    from wakesmith.cli import app

    _put(proj, [_clip(0, "the news", "not_wake", score=0.2)])
    monkeypatch.setattr(
        rounds, "transcribe", lambda *a, **k: {"transcribed": 0, "listen_error": "out of memory"}
    )
    res = CliRunner().invoke(app, ["clips", "transcribe", str(proj.dir), "--device", "cpu"])
    assert res.exit_code == 1 and "out of memory" in res.output
    assert rounds.load(proj)[0]["label"] == "not_wake"  # the clear clip was still labeled


def test_a_cleared_clip_comes_before_untranscribed_ones(proj):
    _put(proj, [_clip(0, "the news", "not_wake", score=0.2), _clip(1)])
    rounds.label(proj, {"den/0.wav": "not_wake"})
    rounds.label(proj, {"den/0.wav": None})  # a person took it back
    assert rounds.check_order(rounds.load(proj), 0.9, proj) == ["den/0.wav", "den/1.wav"]


def test_a_fired_clip_waiting_from_an_older_version_gets_the_second_listen(proj):
    old = {**_clip(0, "Yeah.", "not_wake"), "kind": "wake"}  # suggested by 0.4.14, not labeled yet
    done = {**_clip(1, "Yeah.", "not_wake", label="not_wake"), "kind": "wake"}  # labeled: kept
    _put(proj, [old, done])
    assert rounds.accept_suggestions(proj) == 0
    got = {c["id"]: c for c in rounds.load(proj)}
    assert got["den/0.wav"]["label"] is None and got["den/0.wav"]["suggestion"] == "unclear"
    assert got["den/1.wav"]["label"] == "not_wake"
    w = _Whisper({}, {"0.wav": -30.0})
    rounds.transcribe(proj, whisper=w)
    assert rounds.accept_suggestions(proj) == 1 and rounds.load(proj)[0]["auto"]


def test_a_nan_score_is_listened_to_again_a_few_times(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear")])
    w = _Whisper({}, {"0.wav": float("nan"), "1.wav": float("nan")})
    rounds.transcribe(proj, whisper=w)
    assert "heard" not in rounds.load(proj)[0]  # a glitch: tried again
    w.heard["1.wav"] = -2.0
    rounds.transcribe(proj, whisper=w)
    got = {c["id"]: c for c in rounds.load(proj)}
    assert got["den/1.wav"]["heard"] == -2.0 and "nan_tries" not in got["den/1.wav"]
    rounds.transcribe(proj, whisper=w)  # the third NaN in a row: kept as listened to
    assert rounds.load(proj)[0]["heard"] is None
    assert rounds.summary(proj)["to_listen"] == 0
    w.listened.clear()
    assert rounds.transcribe(proj, whisper=w) == {"transcribed": 0}
    assert w.listened == []


def test_a_listen_that_fails_partway_counts_what_it_kept(proj):
    _put(proj, [_clip(i, "Yeah.", "unclear") for i in range(3)])

    class FailsSecond(_Whisper):
        def heard_phrase(self, paths, forms):
            if any(p.name == "2.wav" for p in paths):
                raise RuntimeError("CUDA out of memory")
            return super().heard_phrase(paths, forms)

    w = FailsSecond({}, {"0.wav": -2.0, "1.wav": -3.0})
    with pytest.raises(RuntimeError) as e:
        rounds.listen(proj, w, batch=2)
    assert e.value.listened == 2  # the first batch was kept
    assert rounds._listen_again(proj, w, None)["listen_error"]  # and reported, not raised


def test_the_transcribe_count_leaves_out_clips_whose_file_is_gone(proj):
    _put(proj, [_clip(0), _clip(1)])
    rounds.file(proj, "den/0.wav").unlink()
    assert rounds.summary(proj)["to_transcribe"] == 1


def test_an_infinite_score_keeps_the_index_loadable(proj):
    import json

    from fastapi.testclient import TestClient

    from wakesmith.web import server

    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear")])
    w = _Whisper({}, {"0.wav": float("-inf"), "1.wav": float("inf")})
    assert rounds.transcribe(proj, whisper=w)["listened"] == 2

    def refuse(x):
        raise ValueError(x)

    clips = json.loads(rounds._index_path(proj).read_text(), parse_constant=refuse)
    assert [c["heard"] for c in clips] == [-1e6, 0.0]
    assert rounds.sounds_like(clips[0]["heard"]) == "not_wake"
    client = TestClient(
        server.create_app(UI_TOKEN, {"host": "127.0.0.1", "port": 8765, "https": False})
    )
    assert client.get(f"/api/projects/{proj.name}/devices?token={UI_TOKEN}").status_code == 200


def test_a_nan_retry_isnt_counted_as_listened_to(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear"), _clip(1, "hey", "unclear")])
    w = _Whisper({}, {"0.wav": float("nan"), "1.wav": -2.0})
    assert rounds.transcribe(proj, whisper=w)["listened"] == 1


def test_the_last_nan_try_counts_as_listened_to(proj):
    _put(proj, [_clip(0, "Yeah.", "unclear")])
    w = _Whisper({}, {"0.wav": float("nan")})
    got = [rounds.transcribe(proj, whisper=w)["listened"] for _ in range(rounds.NAN_TRIES)]
    assert got == [0] * (rounds.NAN_TRIES - 1) + [1]  # the last one keeps it (heard: None)
