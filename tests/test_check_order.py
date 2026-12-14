"""The clips a person needs to hear, the most useful first."""

from __future__ import annotations

from wakesmith import rounds


def clip(i, at, sug, kind="wake", score=0.9, device="den", label=None):
    return {
        "id": f"{device}/{i}-c0.85.wav",
        "device": device,
        "at": at,
        "kind": kind,
        "score": score,
        "suggestion": sug,
        "label": label,
    }


def test_disagreements_lead_and_clear_or_labeled_clips_are_left_out():
    clips = [
        clip("plain", "2026-12-01T10:00:00Z", "wake", score=0.99),
        clip("almost", "2026-12-01T11:00:00Z", "wake", kind="nearmiss", score=0.6),
        clip("part", "2026-12-01T12:00:00Z", "unclear", score=0.97),
        clip("none", "2026-12-01T13:00:00Z", "not_wake"),
        clip("done", "2026-12-01T14:00:00Z", "wake", label="wake"),
        clip("notx", "2026-12-01T15:00:00Z", None),
    ]
    order = [i.split("/")[1].split("-")[0] for i in rounds.check_order(clips, 0.85)]
    assert order[:2] == ["part", "almost"] or order[:2] == ["almost", "part"]
    assert order[2:] == ["plain", "notx"]


def test_nearest_the_cutoff_first_within_a_tier():
    clips = [
        clip("far", "2026-12-01T10:00:00Z", "wake", score=0.99),
        clip("near", "2026-12-01T09:00:00Z", "wake", score=0.86),
    ]
    assert rounds.check_order(clips, 0.85)[0].startswith("den/near")


def test_the_clips_own_cutoff_counts():
    # a was saved at 0.99, so 0.97 is 0.02 from its cutoff; b at 0.90 is 0.05 from 0.85
    a = clip("a", "2026-12-01T10:00:00Z", "wake", score=0.97)
    a["id"] = "den/a-c0.99.wav"
    b = clip("b", "2026-12-01T10:05:00Z", "wake", score=0.90)
    assert rounds.check_order([a, b], 0.85)[0] == "den/a-c0.99.wav"


def test_one_sound_on_two_devices_goes_last_after_its_first():
    clips = [
        clip("x", "2026-12-01T10:00:00Z", "wake", score=0.99, device="den"),
        clip("y", "2026-12-01T10:00:02Z", "wake", score=0.88, device="hall"),
        clip("z", "2026-12-01T11:00:00Z", "wake", score=0.95, device="hall"),
    ]
    order = rounds.check_order(clips, 0.85)
    assert order[-1] == "hall/y-c0.85.wav" and order[0] in ("den/x-c0.85.wav", "hall/z-c0.85.wav")


def test_two_takes_on_one_device_are_not_one_sound():
    clips = [
        clip("x", "2026-12-01T10:00:00Z", "wake", score=0.99),
        clip("y", "2026-12-01T10:00:02Z", "wake", score=0.88),
    ]
    assert (
        rounds.check_order(clips, 0.85)[0] == "den/y-c0.85.wav"
    )  # nearer the cutoff, not moved last


def test_fired_is_judged_at_the_cutoff_the_clip_was_saved_at():
    # saved at 0.70 with score 0.75: the model fired, though the word's cutoff is now 0.85, so
    # Whisper hearing only part of the phrase is a disagreement and leads
    a = {
        "id": "d1/a-c0.70.wav",
        "device": "d1",
        "at": "2026-12-01T10:00:00Z",
        "score": 0.75,
        "suggestion": "unclear",
        "label": None,
    }
    b = {
        "id": "d2/b-c0.85.wav",
        "device": "d2",
        "at": "2026-12-01T11:00:00Z",
        "score": 0.86,
        "suggestion": "wake",
        "label": None,
    }
    assert rounds.check_order([b, a], 0.85)[0] == "d1/a-c0.70.wav"
