"""0.4.14: the candidate pick compares candidates at matched false triggers (each at its own cutoff for a
few false-trigger budgets), not at one fixed cutoff, where the quietest seed always has the fewest."""

from wakesmith import candidates, evaluate


def test_curve_counts_positives_at_each_false_trigger_budget():
    neg = [i / 1000 for i in range(500)]  # 0.000 .. 0.499: the top b negatives are the last b
    pos = [0.1, 0.3, 0.492, 0.497, 0.6, 0.9]
    c = candidates.curve(pos, neg)
    assert c["budgets"] == [2, 5, 10, 20]  # 0.4%, 1%, 2%, 4% of 500
    # 2 false triggers allowed: the cutoff must be over 0.497 (the 3rd highest negative)
    assert c["caught"] == [2, 3, 4, 4]
    assert "takes" not in c
    assert candidates.curve([0.5], [])["caught"] == [1]  # no negatives: one budget, nothing to pass
    assert candidates.curve(pos, neg, [0.6, 0.1])["takes"] == [1, 1, 1, 1]


def _c(n, curve, caught=50, false=5, takes=None, **kw):
    c = {"n": n, "caught": caught, "false": false, "positives": 60, "negatives": 500,
         "cutoff": 0.9, "validation": 0.9, "curve": {"budgets": [2, 5, 10, 20], "caught": curve}, **kw}  # fmt: skip
    if takes is not None:
        c["takes"] = {"positives": 10, "caught": takes[-1]}
        c["curve"]["takes"] = takes
    return c


def test_the_quiet_seed_no_longer_wins_on_fewest_false_at_the_cutoff():
    # s1 scores low overall: fewest false at 0.9, but at any matched number of false triggers s2
    # catches more (the swapP round: the old rule kept s1, which caught 60 of 97 test calls at 10 false
    # wakes; s5 caught 85)
    cands = [
        _c(1, [30, 35, 40, 44], caught=40, false=2),
        _c(2, [40, 46, 50, 55], caught=55, false=9),
    ]
    best, why = candidates.choose(cands, "pick half")
    assert best["n"] == 2
    assert why.startswith(
        "s2: most caught at matched false triggers, 47.8 of 60 held-out positives"
    )
    assert "at 2/5/10/20 false triggers of 500" in why and "on the pick half" in why
    assert "at 0.90: 55/60 caught, 9 false" in why


def test_ties_on_the_curve_go_to_caught_at_the_cutoff_then_fewer_false():
    same = [40, 45, 50, 55]
    assert candidates.choose([_c(1, same, caught=50), _c(2, same, caught=52)])[0]["n"] == 2
    assert candidates.choose([_c(1, same, false=7), _c(2, same, false=4)])[0]["n"] == 2


def test_with_enough_takes_the_curve_counts_takes():
    cands = [
        _c(1, [50, 52, 55, 58], takes=[5, 6, 6, 7]),
        _c(2, [40, 42, 45, 48], takes=[8, 9, 9, 10]),
    ]
    best, why = candidates.choose(cands)
    assert best["n"] == 2 and "of 10 held-out device takes" in why


def test_early_candidates_are_passed_over_on_the_curve_too():
    cands = [_c(1, [50, 52, 55, 58], fires_ms=-30.0), _c(2, [40, 42, 45, 48], fires_ms=40.0)]
    best, why = candidates.choose(cands)
    assert best["n"] == 2 and "1 that fire before the wake word ends passed over" in why
    every = [{**c, "fires_ms": -5.0} for c in cands]
    assert candidates.choose(every)[0]["n"] == 1


def test_a_pick_json_without_curves_keeps_the_old_rule():
    old = [{k: v for k, v in _c(n, [0, 0, 0, 0], caught=c, false=f).items() if k != "curve"}
           for n, c, f in [(1, 45, 3), (2, 48, 22)]]  # fmt: skip
    best, why = candidates.choose(old)
    assert best["n"] == 1 and "the fewest was 3" in why


def test_scored_has_a_curve_on_the_pick_half_only():
    pos = {f"dpos__{i:03d}.wav": i / 100 for i in range(100)}
    neg = {f"dneg__{i:03d}.wav": i / 200 for i in range(200)}
    s = candidates.scored({"pos": pos, "neg": neg}, 0.5, {"pick": {}, "report": {}})
    pick = evaluate.half({"pos": pos, "neg": neg}, "pick")
    assert s["curve"] == candidates.curve(list(pick["pos"].values()), list(pick["neg"].values()))
    assert "curve" not in s["report"] and "curve" not in s["full"]
    whole = candidates.scored({"pos": pos, "neg": neg}, 0.5, None)
    assert whole["curve"] == candidates.curve(list(pos.values()), list(neg.values()))


def _q(n, curve, quiet, **kw):
    return _c(n, curve, quiet={"db": -12.0, "budgets": [2, 5, 10, 20], "false": quiet}, **kw)


def test_quiet_check_marks_candidates_clearly_louder_on_quiet_audio():
    # each has 2+5+10+20 = 37 false triggers at normal level: limit 1.25 x 37 = 46.25
    cands = [_q(1, [50, 52, 55, 58], [4, 8, 14, 26]), _q(2, [48, 50, 53, 56], [1, 3, 6, 12]),
             _q(3, [45, 48, 50, 54], [2, 6, 12, 26]), {"n": 4, "failed": "x"}]  # fmt: skip
    assert candidates.mark_quiet(cands) == 1  # s1: 52; s3: 46 is within; s2 far below is no reason
    assert [c.get("quiet_loud", False) for c in cands] == [True, False, False, False]
    best, why = candidates.choose(cands)
    assert best["n"] == 2
    assert why.endswith("; 1 that woke by mistake clearly more on audio 12 dB quieter passed over")
    rank = sorted([c for c in cands if "curve" in c], key=candidates.strength(cands[:3]))
    assert [c["n"] for c in rank] == [2, 3, 1]  # combining takes the loud one last


def test_firing_early_outranks_the_quiet_check_in_pick_and_ranking():
    # s1 wakes clearly more on quiet audio but fires on time; s2 is calm but fires early
    loud = {**_q(1, [60, 62, 65, 68], [9, 9, 9, 9]), "quiet_loud": True}
    calm_early = {**_q(2, [40, 42, 45, 48], [1, 1, 1, 1]), "fires_ms": candidates.EARLY_MS - 50}
    cands = [loud, calm_early]
    assert candidates.choose(cands)[0]["n"] == 1
    assert [c["n"] for c in sorted(cands, key=candidates.strength(cands))] == [1, 2]
    calm = _q(3, [30, 32, 35, 38], [1, 1, 1, 1])  # a calm one on time: the loud one goes
    cands = [loud, calm_early, calm]
    assert candidates.choose(cands)[0]["n"] == 3
    assert [c["n"] for c in sorted(cands, key=candidates.strength(cands))] == [3, 1, 2]
    both_early = [{**loud, "fires_ms": -10.0}, calm_early]  # all early: the quiet check decides
    assert candidates.choose(both_early)[0]["n"] == 2
    assert [c["n"] for c in sorted(both_early, key=candidates.strength(both_early))] == [2, 1]


def test_quiet_limit_uses_the_real_normal_level_count_when_scores_tie():
    # budgets 1+2+5+10 = 18, but ties at 0 leave only 1+2+3+3 = 9 over those cutoffs
    c = {"quiet": {"budgets": [1, 2, 5, 10], "normal": [1, 2, 3, 3], "false": [1, 2, 8, 8]}}
    assert candidates.quiet_limit(c) == 12 and candidates.quiet_false(c) > 12
    old = {"quiet": {"budgets": [1, 2, 5, 10], "false": [1, 2, 8, 8]}}  # older pick.json
    assert candidates.quiet_limit(old) == 22.5


def test_quiet_check_needs_a_clear_gap_and_never_leaves_nothing():
    small = [{**_q(1, [50, 52, 55, 58], [1, 1, 2, 3]), "quiet": {"budgets": [0, 1, 1, 2], "false": [1, 1, 2, 3]}},
             {**_q(2, [40, 42, 45, 48], [0, 0, 1, 1]), "quiet": {"budgets": [0, 1, 1, 2], "false": [0, 0, 1, 1]}}]  # fmt: skip
    assert candidates.mark_quiet(small) == 0  # 7 vs 4 at normal level: within the 3 extra
    one = [_q(1, [50, 52, 55, 58], [9, 9, 9, 9])]
    assert candidates.mark_quiet(one) == 0
    loud = [{**c, "quiet_loud": True} for c in small]
    assert candidates.choose(loud)[0]["n"] == 1  # all marked: chosen as without the check
    assert candidates.mark_quiet([_c(1, [1, 1, 1, 1]), _c(2, [1, 1, 1, 1])]) == 0  # not scored


def test_quiet_counts_pick_half_negatives_at_the_normal_level_cutoffs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    proj = SimpleNamespace(
        microwakeword=SimpleNamespace(frontend="zserge"), path=lambda *a: tmp_path.joinpath(*a)
    )
    names = [f"n{i}.wav" for i in range(500)]
    r = {"pos": {"p.wav": 0.9}, "neg": {n: i / 1000 for i, n in enumerate(names)}}
    got = {}

    def scorer(model, frontend="tflm", gain_db=0.0):
        got.update(frontend=frontend, gain_db=gain_db)
        return lambda path: r["neg"][path.name] + 0.004  # quieter audio scores a little higher

    monkeypatch.setattr(evaluate, "mww_scorer", scorer)
    q = candidates.quiet(proj, proj.path("m.tflite"), r, None)
    assert got == {"frontend": proj.microwakeword.frontend, "gain_db": -12.0}
    assert q["budgets"] == [2, 5, 10, 20]
    # cutoffs over the 3rd/6th/11th/21st highest normal score; each quiet score is 4 steps higher
    assert q["false"] == [6, 9, 14, 24]
    assert q["normal"] == [2, 5, 10, 20]  # no ties: the normal-level count is the budget
