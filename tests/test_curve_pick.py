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
