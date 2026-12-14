"""Clear calls labeled by themselves, when the word's setting says so."""

from __future__ import annotations

import pytest

from wakesmith import project, rounds


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "projects"))
    p = project.create("hey jarvis", negatives=["jarvis"])
    clips = [
        {
            "id": f"den/{i}.wav",
            "device": "den",
            "at": f"2026-12-0{i + 1}T10:00:00Z",
            "score": 0.9,
            "kind": "wake" if s != "not_wake" else "nearmiss",  # a fired one would be listened to
            "text": t,
            "suggestion": s,
            "label": None,
        }
        for i, (t, s) in enumerate(
            [("Hey Jarvis.", "wake"), ("hey", "unclear"), ("the news at nine", "not_wake")]
        )
    ]
    rounds._save(p, clips)
    return p


def labels(p):
    return {c["id"]: (c["label"], c.get("auto", False)) for c in rounds.load(p)}


def test_off_by_default_only_clear_false_alarms_are_labeled(proj):
    assert proj.devices.auto_label_phrase is False
    assert rounds.accept_suggestions(proj) == 1
    assert labels(proj) == {
        "den/0.wav": (None, False),
        "den/1.wav": (None, False),
        "den/2.wav": ("not_wake", False),
    }


def test_on_clear_calls_are_labeled_and_marked(proj):
    proj.devices.auto_label_phrase = True
    assert rounds.accept_suggestions(proj) == 2
    got = labels(proj)
    assert got["den/0.wav"] == ("wake", True)
    assert got["den/1.wav"] == (None, False)  # only part of the phrase: a person listens
    assert rounds.to_check(rounds.load(proj)) == 1


def test_a_persons_label_clears_the_mark(proj):
    rounds.accept_suggestions(proj, ("not_wake", "wake"))
    rounds.label(proj, {"den/0.wav": "not_wake"})
    assert labels(proj)["den/0.wav"] == ("not_wake", False)


def test_the_setting_is_saved_with_the_word(proj):
    proj.devices.auto_label_phrase = True
    proj.save()
    assert project.load(proj.name).devices.auto_label_phrase is True
