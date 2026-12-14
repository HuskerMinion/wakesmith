"""How sure a verdict is: the test clips drawn again, both models on the same draws."""

from __future__ import annotations

from wakesmith import verdict


def _clips(n_pos, caught_new, caught_live, n_neg=400, false_new=2, false_live=2):
    pos = {f"p{i}": 0.99 if i < caught_new else 0.1 for i in range(n_pos)}
    live_pos = {f"p{i}": 0.99 if i < caught_live else 0.1 for i in range(n_pos)}
    neg = {f"n{i}": 0.99 if i < false_new else 0.1 for i in range(n_neg)}
    live_neg = {f"n{i}": 0.99 if i < false_live else 0.1 for i in range(n_neg)}
    return pos, neg, live_pos, live_neg


def test_a_clear_win_is_sure():
    s = verdict.sure(*_clips(100, 95, 70), live_cut=0.85)
    assert s["better_share"] > 0.99
    lo, hi = s["caught_diff"]
    assert 15 <= lo <= 25 <= hi <= 35


def test_two_calls_apart_is_not_sure():
    # each catches calls the other misses (new: 8 the live one doesn't, live: 6), two more in all
    pos, neg, live_pos, live_neg = _clips(100, 0, 0)
    for i in range(100):
        pos[f"p{i}"] = 0.99 if i < 72 else 0.1
        live_pos[f"p{i}"] = 0.99 if i < 64 or 72 <= i < 78 else 0.1
    s = verdict.sure(pos, neg, live_pos, live_neg, live_cut=0.85)
    assert 0.4 < s["better_share"] < verdict.CLOSE


def test_two_more_and_none_lost_is_fairly_sure():
    # paired: only the two clips the models disagree on matter; both drawn 0 times is the only loss
    s = verdict.sure(*_clips(100, 72, 70), live_cut=0.85)
    assert 0.8 < s["better_share"] < 0.95


def test_the_same_draws_every_time():
    c = _clips(60, 50, 48)
    assert verdict.sure(*c, live_cut=0.85) == verdict.sure(*c, live_cut=0.85)


def test_more_false_triggers_at_every_cutoff_is_never_better():
    pos, neg, live_pos, live_neg = _clips(50, 50, 40, false_new=0, false_live=0)
    neg = {k: 0.99 for k in neg}  # fires on every not-the-phrase clip, the live model on none
    assert verdict.sure(pos, neg, live_pos, live_neg, live_cut=0.85)["better_share"] == 0


def test_no_shared_takes_means_no_answer():
    assert verdict.sure({}, {"n": 0.1}, {}, {"n": 0.1}, live_cut=0.85) is None


def test_the_sentence_says_when_it_is_too_close():
    v = {
        "positives": 100,
        "negatives": 400,
        "device_negatives": 0,
        "live": {"title": "v7", "caught": 70, "false": 2},
        "best": {"cutoff": 0.85, "caught": 72, "false": 2},
        "better": True,
        "sure": {"resamples": 1000, "better_share": 0.62},
    }

    class P:
        title = "v8"

    s = verdict.sentence(P, v)
    assert "too close to call" in s and "62%" in s
    v["sure"]["better_share"] = 0.97
    s = verdict.sentence(P, v)
    assert "better than what's on your devices" in s and "97%" in s
    assert "too close" not in s
