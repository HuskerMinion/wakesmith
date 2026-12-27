"""Best of N: train several microWakeWord candidates and keep the one that does best on held-out real
recordings.

Runs of one recipe on the same data differ as much as a change of data does (in one house's rounds, three
seeds fired on 3, 22 and 18 of the same 124 unseen device clips), so picking among a few is worth more than
most tuning. Each candidate is kept in mww/candidates/s<N>/ with its seed, its own validation score and its
held-out scores; mww/candidates/pick.json says which one was chosen and why, and that one becomes the
project's model (mww/trained/).

The pick, at matched false triggers: for each of a few false-trigger budgets (BUDGET_SHARES: 0.4%, 1%, 2%
and 4% of the held-out real negatives), each candidate's held-out positives caught at its own cutoff for
that budget; the most caught on average wins, then the most caught at the project's cutoff, fewer false
triggers there, and microWakeWord's validation score. Seeds of one recipe differ in how high they score
overall, so at one fixed cutoff the quietest seed always has the fewest false triggers; in one house's
seven 8-seed rounds the old rule (fewest false triggers at the cutoff, among seeds catching 70% of the
best one's positives) kept seeds that caught 56 of 97 test calls at 10 false wakes on average, the
median seed 64, and this one 69 (scored with the devices' front end, microwakeword.frontend: the pick
scores with it, so a project for zserge devices should say so). Without held-out recordings it falls back
to the validation score alone. A pick.json from before 0.4.14 has no curves: rescoring one uses the old
rule (MIN_CAUGHT_SHARE).

Device takes: when the pick half holds at least MIN_TAKES takes from a held-out device take run (a run
recorded on purpose keeps every call, so its misses count), "caught" for the floor and for the choice is
counted on those takes alone, and the other held-out positives only break ties. Device clips saved when
a model fired are only the calls the old model caught, so they say little about a new model's misses
(v6: the pick on 61 such calls kept s1, while s6 caught far more on a full test).

The pick sees only the "pick" half of the held-out recordings (evaluate.split); the test stage reports the
kept model on the other half, so its numbers aren't flattered by the choice. pick.json records every
candidate on both halves and on the whole set. Too few held-out clips to split: the whole set, as before.

With several GPUs, candidates train side by side, one per GPU (each in mww/candidates/s<N>.part/, renamed
to s<N> once it has finished, so an s<N> folder is always a whole candidate; with its own log,
logs/mww-train-s<N>.log, appended to logs/mww-train.log when it ends); logs/mww-candidates.json says
which are done and which are training, for the progress bar. One GPU or the CPU: one after another.

A new best-of-N run never deletes the last round: mww/candidates moves to mww/candidates.previous (each
candidate slimmed to KEEP_CANDIDATE, a few hundred KB) and mww/combined to mww/combined.previous, replacing
any older .previous, as mww/trained.previous works for the model. A round stopped before its pick doesn't
replace a finished round kept there (it is dropped, with a combined model built from it), and one with no
finished candidate is dropped too; with no finished round kept, a stopped round's finished candidates are
kept as before. A combined model always stays with the round it was built from (combine --previous builds
one from candidates.previous: it leaves when that round does). `wakesmith combine --previous` averages
the previous round's candidates.
"""

from __future__ import annotations

import json
import os
import queue
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import evaluate, mww, takes
from .project import Project
from .real import RealData

KEEP_RECORD = (
    "recipe.json"  # a candidate's record of its features (license note, recordings): kept too
)
KEEP_CANDIDATE = {  # a few hundred KB per candidate: enough to average or rescore it later
    "best_weights.weights.h5",
    "last_weights.weights.h5",
    "stream_state_internal",
    "tflite_stream_state_internal_quant",
}
# a candidate catching under this share of the most positives any candidate caught can't be kept
MIN_CAUGHT_SHARE = 0.7
# timing: a candidate that, on the synthetic test clips, typically fires before the wake word has
# ended (median below EARLY_MS) cuts the start of the command and is passed over when another isn't
EARLY_MS = 0.0
TIMING_CLIPS = 150
MIN_FIRES = 10  # a median from fewer fires says little: no timing then
# held-out device takes in what the pick sees needed before it counts calls caught on them alone
MIN_TAKES = 8
# the pick's false-trigger budgets, as shares of the held-out negatives it sees: each candidate is
# judged on the positives it catches at its own cutoff for each budget (its curve), not at one fixed
# cutoff, where the quietest seed always has the fewest false triggers
BUDGET_SHARES = (0.004, 0.01, 0.02, 0.04)
# quiet check (microwakeword.quiet_check): each candidate's held-out negatives are scored again this
# much quieter, at its own cutoff for each budget (from the normal-level scores). Runs of one recipe
# differ most here: three that caught the same calls woke by mistake 77, 95 and 116 times on a house's
# room audio 12 dB down, against 76 at normal level. At normal level a candidate has exactly its budgets'
# false triggers; one whose quiet false triggers are above QUIET_SLACK times that (and at least
# QUIET_MIN_EXTRA more) wakes more easily on quiet sound, and is passed over, for keeping and for
# combining, while another is left
QUIET_DB = -12.0
QUIET_SLACK = 1.25
QUIET_MIN_EXTRA = 3
_BEST = re.compile(r"^best: step (\d+), (\S+) = ([\d.]+)", re.MULTILINE)


def _validation(text: str) -> float | None:
    """The validation score a candidate's training log ends with."""
    m = _BEST.findall(text)
    return float(m[-1][2]) if m else None


def timing(p: Project, model: Path, cutoff: float) -> float | None:
    """Median ms from the end of the wake word to the candidate firing, on up to TIMING_CLIPS of the
    synthetic test clips (the same ones for every candidate); None without them or without a fire."""
    clips = sorted(p.path("clips", "positive_test").glob("*.wav"))
    if not clips:
        return None
    step = max(1, len(clips) // TIMING_CLIPS)
    try:
        d = [
            x
            for x in evaluate.fire_delays(
                model, clips[::step][:TIMING_CLIPS], cutoff, frontend=p.microwakeword.frontend
            )
            if x is not None
        ]
    except (OSError, RuntimeError, ValueError):
        return None
    return float(np.median(d)) if len(d) >= MIN_FIRES else None


def early(c: dict) -> bool:
    return c.get("fires_ms") is not None and c["fires_ms"] < EARLY_MS


def _on_takes(c: dict) -> bool:
    return (c.get("takes") or {}).get("positives", 0) >= MIN_TAKES


def quiet_false(c: dict) -> int | None:
    """A candidate's false triggers over the budgets with its held-out negatives QUIET_DB quieter."""
    q = c.get("quiet")
    return sum(q["false"]) if q else None


def quiet_limit(c: dict) -> float:
    """The most quiet false triggers a candidate may have: its normal-level ones at the same cutoffs
    (fewer than the budgets when scores tie at a cutoff; the budgets' sum in an older pick.json) times
    QUIET_SLACK, and at least QUIET_MIN_EXTRA over them."""
    q = c["quiet"]
    normal = sum(q["normal"]) if "normal" in q else sum(q["budgets"])
    return max(normal * QUIET_SLACK, normal + QUIET_MIN_EXTRA)


def mark_quiet(cands: list[dict]) -> int:
    """Set "quiet_loud" on each scored candidate that wakes clearly more on the quiet negatives than
    at normal level (quiet_limit); the number marked. Nothing is marked with fewer than 2 scored."""
    have = [c for c in cands if not c.get("failed") and quiet_false(c) is not None]
    for c in cands:
        c.pop("quiet_loud", None)
    if len(have) < 2:
        return 0
    loud = [c for c in have if quiet_false(c) > quiet_limit(c)]
    for c in loud:
        c["quiet_loud"] = True
    return len(loud)


def choose(cands: list[dict], on: str = "") -> tuple[dict, str]:
    """The candidate to keep and a one-line reason. on: which held-out clips the numbers are from.
    Candidates that fire before the wake word ends are passed over while any other is left; then those
    that wake by mistake clearly more on quiet audio (quiet_loud), while a calm one that fires on time
    is left. With enough held-out device takes (every
    candidate's "takes"), calls caught are counted on them."""
    ok = [c for c in cands if not c.get("failed")]
    if not ok:
        raise RuntimeError("every microWakeWord candidate failed to train")
    calm = [c for c in ok if not c.get("quiet_loud")]
    # firing early is the stronger guard: a quiet-loud candidate is only passed over while a calm one
    # that fires on time is left, or when every one fires early anyway
    timely_calm = any(not early(c) for c in calm) or all(early(c) for c in ok)
    if calm and len(calm) < len(ok) and timely_calm:
        best, why = choose(calm, on)
        loud = len(ok) - len(calm)
        return best, (
            f"{why}; {loud} that woke by mistake clearly more on audio {-QUIET_DB:g} dB quieter"
            " passed over"
        )
    val = lambda c: c.get("validation") or 0.0
    if all("curve" in c for c in ok):
        return _choose_on_curve(ok, on, val)
    if all("false" in c for c in ok):
        if all(_on_takes(c) for c in ok):
            return _choose_on_takes(ok, on, val)
        floor = MIN_CAUGHT_SHARE * max(c["caught"] for c in ok)  # measured on every candidate
        able = [c for c in ok if c["caught"] >= floor]  # never empty: the best one is in it
        timely = [c for c in able if not early(c)]
        skipped = len(able) - len(timely) if timely else 0
        able = timely or able
        fmin = min(c["false"] for c in able)
        slack = max(1, round(0.25 * fmin))
        tied = [c for c in able if c["false"] <= fmin + slack]
        best = max(tied, key=lambda c: (c["caught"], -c["false"], val(c)))
        out = len(ok) - len(able) - skipped
        return best, (
            f"s{best['n']}: {best['caught']}/{best['positives']} held-out positives caught, "
            f"{best['false']}/{best['negatives']} false triggers at {best['cutoff']:.2f}"
            + (f" on the {on}" if on else "")
            + f" (the fewest was {fmin}; candidates within {slack} of it compete on positives caught"
            + (
                f"; {out} that caught under {round(100 * MIN_CAUGHT_SHARE)}% of the best one's"
                f" {max(c['caught'] for c in ok)} left out"
                if out
                else ""
            )
            + (f"; {skipped} that fire before the wake word ends passed over" if skipped else "")
            + ")"
        )
    timely = [c for c in ok if not early(c)]
    if timely and len(timely) < len(ok):
        best = max(timely, key=val)
        return best, (
            f"s{best['n']}: best validation score ({val(best):.4f}; no held-out recordings);"
            f" {len(ok) - len(timely)} that fire before the wake word ends passed over"
        )
    best = max(ok, key=val)
    return best, f"s{best['n']}: best validation score ({val(best):.4f}; no held-out recordings)"


def strength(cands: list[dict]):
    """A sort key, strongest first, on the same terms choose() uses: one that fires before the wake word
    ends after every one that doesn't, then one passed over by the quiet check, then the matched-false-trigger curve
    (device takes caught when every candidate has enough), else positives caught at the cutoff, fewer
    false triggers, then the validation score. For ranking the runners-up (the combined model)."""
    val = lambda c: c.get("validation") or 0.0
    if cands and all("curve" in c for c in cands):
        on_takes = all(_on_takes(c) for c in cands)
        key = "takes" if on_takes else "caught"
        mean = lambda c: sum(c["curve"][key]) / max(1, len(c["curve"][key]))
        tk = lambda c: c["takes"]["caught"] if on_takes else c.get("caught", 0)
        return lambda c: (
            early(c),
            bool(c.get("quiet_loud")),
            -round(mean(c), 6),
            -tk(c),
            c.get("false", 0),
            -val(c),
        )
    return lambda c: (
        early(c),
        bool(c.get("quiet_loud")),
        -(c.get("caught") or 0),
        c.get("false") or 0,
        -val(c),
    )


def _choose_on_curve(ok: list[dict], on: str, val) -> tuple[dict, str]:
    """choose() on each candidate's curve (scored): the most positives caught on average over the
    false-trigger budgets, each at the candidate's own cutoff for that budget (device takes caught
    instead, when every candidate has enough of them); then positives caught at the project's cutoff,
    fewer false triggers there, and the validation score break ties."""
    on_takes = all(_on_takes(c) for c in ok)
    key = "takes" if on_takes else "caught"
    mean = lambda c: sum(c["curve"][key]) / len(c["curve"][key])
    timely = [c for c in ok if not early(c)]
    skipped = len(ok) - len(timely) if timely else 0
    able = timely or ok
    tk = lambda c: c["takes"]["caught"] if on_takes else c["caught"]
    best = max(able, key=lambda c: (round(mean(c), 6), tk(c), -c["false"], val(c)))
    cv = best["curve"]
    what = (
        f"{best['takes']['positives']} held-out device takes" if on_takes
        else f"{best['positives']} held-out positives"
    )  # fmt: skip
    return best, (
        f"s{best['n']}: most caught at matched false triggers, {mean(best):.1f} of {what} on average"
        f" at {'/'.join(str(b) for b in cv['budgets'])} false triggers of {best['negatives']}"
        " (each candidate at its own cutoff for each)"
        + (f" on the {on}" if on else "")
        + f"; at {best['cutoff']:.2f}: {best['caught']}/{best['positives']} caught, "
        f"{best['false']} false"
        + (f"; {skipped} that fire before the wake word ends passed over" if skipped else "")
    )


def curve(pos: list[float], neg: list[float], take_pos: list[float] | None = None) -> dict:
    """Positives caught (and device takes caught) at each BUDGET_SHARES false-trigger budget: at the
    lowest cutoff that lets no more than that many held-out negatives through."""
    ns = sorted(neg, reverse=True)
    budgets = sorted({max(0, round(s * len(ns))) for s in BUDGET_SHARES})
    # a clip fires at score >= cutoff: a cutoff just above the (b+1)th highest negative lets b through
    edge = [ns[b] if b < len(ns) else float("-inf") for b in budgets]
    out = {"budgets": budgets, "caught": [sum(v > e for v in pos) for e in edge]}
    if take_pos is not None:
        out["takes"] = [sum(v > e for v in take_pos) for e in edge]
    return out


def _choose_on_takes(ok: list[dict], on: str, val) -> tuple[dict, str]:
    """choose() with calls caught counted on held-out device takes: the floor and the choice among
    the fewest false triggers go by takes caught; other held-out positives caught, then fewer false
    triggers, then the validation score break ties."""
    tk = lambda c: c["takes"]["caught"]
    top = max(tk(c) for c in ok)
    able = [c for c in ok if tk(c) >= MIN_CAUGHT_SHARE * top]  # never empty: the best one is in it
    timely = [c for c in able if not early(c)]
    skipped = len(able) - len(timely) if timely else 0
    able = timely or able
    fmin = min(c["false"] for c in able)
    slack = max(1, round(0.25 * fmin))
    tied = [c for c in able if c["false"] <= fmin + slack]
    best = max(tied, key=lambda c: (tk(c), c["caught"], -c["false"], val(c)))
    out = len(ok) - len(able) - skipped
    t = best["takes"]
    return best, (
        f"s{best['n']}: {t['caught']}/{t['positives']} held-out device takes caught"
        f" ({best['caught']}/{best['positives']} of all held-out positives),"
        f" {best['false']}/{best['negatives']} false triggers at {best['cutoff']:.2f}"
        + (f" on the {on}" if on else "")
        + f" (the fewest was {fmin}; candidates within {slack} of it compete on device takes caught"
        + (
            f"; {out} that caught under {round(100 * MIN_CAUGHT_SHARE)}% of the best one's"
            f" {top} takes left out"
            if out
            else ""
        )
        + (f"; {skipped} that fire before the wake word ends passed over" if skipped else "")
        + ")"
    )


def progress_path(p: Project) -> Path:
    return p.path("logs", "mww-candidates.json")


def train(p: Project, log_file: Path, device: str | list[str], log=print) -> dict | None:
    """Best of N on `device`: one device, or a list of GPUs that each train one candidate at a time."""
    devices = [device] if isinstance(device, str) else list(device) or ["cpu"]
    if os.environ.get("WAKESMITH_MWW_TRAINER") == "tf":  # microWakeWord's own trainer: CPU only
        devices = devices[:1]
    n = max(1, p.microwakeword.candidates)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    progress_path(p).parent.mkdir(parents=True, exist_ok=True)
    for f in (progress_path(p), progress_path(p).with_name(progress_path(p).name + ".part")):
        f.unlink(missing_ok=True)  # left by a run that was killed
    for f in p.path("logs").glob("mww-train-s*.log"):
        f.unlink(missing_ok=True)
    for f in [*p.path("mww").glob("training-s*.yaml"), *p.path("mww").glob(".training*.tmp")]:
        f.unlink(missing_ok=True)
    for d in p.path("mww", "candidates").glob("s*.part"):  # a killed run's half-trained candidates
        shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(p.path("mww", "trained.part"), ignore_errors=True)  # a killed run's half copy
    restore_model(p)  # a killed run moved the model aside: it's the model
    if n == 1:
        try:
            mww.train(p, log_file, device=devices[0])
        except BaseException:  # failed or stopped: the model from before is the model again
            restore_model(p)
            raise
        # the round's candidates and combined model came before this model: kept aside as *.previous
        # (else export and test would take an older combined model for this one)
        keep_previous(p, log)
        return None
    out = p.path("mww", "candidates")
    keep_previous(p, log)
    out.mkdir(parents=True)
    trained = p.path(
        "mww", "trained"
    )  # the last model stays as trained.previous, as with one candidate
    if mww.model_path(p).exists():
        shutil.rmtree(p.path("mww", "trained.previous"), ignore_errors=True)
        trained.rename(p.path("mww", "trained.previous"))
    else:  # no model in it (restore_model left nothing better): never put it over the previous one
        shutil.rmtree(trained, ignore_errors=True)
    held = bool(RealData(p)) and any(p.path("real_neg", "test").glob("*.wav"))
    take_names = takes.heldout_names(p) if held else set()
    cutoff = p.microwakeword.cutoff
    slots = min(len(devices), n)
    seeds = {i: random.SystemRandom().randrange(2**31) for i in range(1, n + 1)}
    free: queue.Queue[str] = queue.Queue()
    for d in devices[:slots]:
        free.put(d)
    lock = threading.Lock()
    stop = threading.Event()  # set when the run ends early: candidates not started yet don't start
    state = {"n": n, "slots": slots, "done": [], "running": {}}

    def note() -> None:  # under `lock`; after the run ended nothing writes it again
        if stop.is_set():
            return
        state["time"] = time.time()
        path = progress_path(p)
        tmp = path.with_name(path.name + ".part")
        try:
            tmp.write_text(json.dumps(state))
            tmp.replace(path)  # the page never reads half a file
        except OSError:
            pass

    def one(i: int) -> tuple[int, str | None, str]:
        dev = free.get()
        clog = p.path("logs", f"mww-train-s{i}.log")
        err, text = None, ""
        try:  # from here on the device always goes back, whatever fails
            if stop.is_set():
                return i, "not started: the run ended", ""
            clog.unlink(missing_ok=True)
            with lock:
                log(
                    f"mww candidate {i} of {n} (seed {seeds[i]})"
                    + (f" on {dev}" if slots > 1 else "")
                )
                state["running"][str(i)] = clog.name
                note()
            part = out / f"s{i}.part"  # becomes s<N> only once the candidate is whole
            try:
                mww.train(
                    p,
                    clog,
                    device=dev,
                    seed=seeds[i],
                    train_dir=f"candidates/{part.name}",
                    share=slots,
                    stop=stop,
                )
                part.rename(out / f"s{i}")
            except RuntimeError as e:
                err = str(e).replace(str(clog), str(log_file))
                shutil.rmtree(part, ignore_errors=True)
            except BaseException:  # anything else ends the run: no other candidate starts after it
                stop.set()
                raise
            with lock:
                text = clog.read_text("utf-8", "replace") if clog.exists() else ""
                with open(log_file, "a") as f:
                    f.write(f"\n===== candidate s{i}\n{text}")
                state["running"].pop(str(i), None)
                state["done"].append(i)
                note()
            return i, err, text
        finally:
            free.put(dev)

    cands: list[dict] = []
    halves: dict | None = None
    split_note: str | None = None
    pool = ThreadPoolExecutor(slots)
    try:
        for fut in as_completed([pool.submit(one, i) for i in range(1, n + 1)]):
            i, err, text = fut.result()
            c: dict = {"n": i, "seed": seeds[i]}
            if err:
                shutil.rmtree(out / f"s{i}", ignore_errors=True)  # a half-written candidate
                p.path("logs", f"mww-train-s{i}.log").unlink(missing_ok=True)  # in the main log
                log(f"mww candidate {i} failed: {err}")
                cands.append({**c, "failed": err})
                continue
            p.path("logs", f"mww-train-s{i}.log").unlink(missing_ok=True)
            d = out / f"s{i}"
            c["validation"] = _validation(text)
            model = d / mww.model_path(p).relative_to(p.path("mww", "trained"))
            fires = timing(p, model, cutoff)
            if fires is not None:
                c["fires_ms"] = fires
            if held:
                r = evaluate.score(p, "mww", model=model, tag=f"s{i}")
                if split_note is None:
                    halves, split_note = evaluate.split(r["pos"], r["neg"])
                    log(f"mww: candidates {split_note}")
                c.update(scored(r, cutoff, halves, take_names))
                if p.microwakeword.quiet_check:
                    c["quiet"] = quiet(p, model, r, halves)
            log(
                f"mww candidate {i}: validation {c['validation']}"
                + (
                    f", held-out{' (pick half)' if halves else ''} {c['caught']}/{c['positives']}"
                    f" caught, {c['false']} false"
                    + (
                        f", device takes {c['takes']['caught']}/{c['takes']['positives']}"
                        if "takes" in c
                        else ""
                    )
                    if held
                    else ""
                )
                + (f", fires {c['fires_ms']:+.0f} ms after the phrase" if "fires_ms" in c else "")
            )
            cands.append(c)
    except (
        BaseException
    ):  # Ctrl-C, a candidate's OSError, an error while scoring: the waiting ones don't
        # start and the running ones are ended (mww.train watches `stop`, within seconds)
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        _abandon(p, trained)
        raise
    else:
        pool.shutdown()
    finally:
        with (
            lock
        ):  # a candidate still finishing can't write it back (note() checks stop under the lock)
            stop.set()
            progress_path(p).unlink(missing_ok=True)
            progress_path(p).with_name(progress_path(p).name + ".part").unlink(missing_ok=True)
    cands.sort(key=lambda c: c["n"])
    if any("quiet" in c for c in cands):
        loud = mark_quiet(cands)
        log(
            "mww: quiet check (held-out negatives "
            f"{-QUIET_DB:g} dB quieter, false triggers over the budgets): "
            + ", ".join(f"s{c['n']} {quiet_false(c)}" for c in cands if "quiet" in c)
            + (f"; {loud} passed over" if loud else "")
        )
    try:
        best, why = choose(
            cands, "half of the held-out recordings used for choosing" if halves else ""
        )
    except RuntimeError:  # every candidate failed
        _abandon(p, trained)
        raise
    part = p.path("mww", "trained.part")  # copied whole, then put in place: never half a model
    shutil.rmtree(part, ignore_errors=True)
    try:
        shutil.copytree(out / f"s{best['n']}", part)
        shutil.rmtree(trained, ignore_errors=True)
        part.rename(trained)
    except BaseException:  # a full disk, Ctrl-C: the model from before stays the model
        shutil.rmtree(part, ignore_errors=True)
        _abandon(p, trained)
        raise
    # the front end the candidates were scored and timed on: the export tags the model with it
    recs = (p.state().get("mww-features") or {}).get("split")  # the recordings the features hold
    pick = {
        "picked": best["n"],
        "why": why,
        "candidates": cands,
        "frontend": p.microwakeword.frontend,
        "recordings": recs,
    }
    if held:
        pick.update(split=halves, split_note=split_note)
    (out / "pick.json").write_text(json.dumps(pick, indent=1))
    log(f"mww: kept candidate {why}")
    return {"candidates": n, "picked": best["n"], "why": why, "slots": slots}


def restore_model(p: Project) -> None:
    """mww/trained.previous back as mww/trained when mww/trained has no model (missing, or half
    written by a run that was stopped or killed)."""
    trained, prev = p.path("mww", "trained"), p.path("mww", "trained.previous")
    if prev.exists() and not mww.model_path(p).exists():
        shutil.rmtree(trained, ignore_errors=True)
        prev.rename(trained)


def _abandon(p: Project, trained: Path) -> None:
    """A round that didn't finish: the model from before it is the model again, and the candidates'
    own logs go (their text is in the main log), as do the candidates stopped half way; the ones that
    finished stay, as after a stop in older versions (combine can still use them)."""
    for f in p.path("logs").glob("mww-train-s*.log"):
        f.unlink(missing_ok=True)
    for d in p.path("mww", "candidates").glob("s*.part"):  # stopped half way
        shutil.rmtree(d, ignore_errors=True)
    restore_model(p)


def _takes_at(r: dict, names: set[str], cutoff: float) -> dict:
    pos = [v for n, v in r["pos"].items() if n in names]
    return {"positives": len(pos), "caught": sum(v >= cutoff for v in pos)}


def quiet(p: Project, model: Path, r: dict, halves: dict | None) -> dict:
    """The quiet check of one candidate: its held-out negatives that the pick sees (the pick half, or
    all) scored again QUIET_DB quieter, and how many fire at its own cutoff for each budget, the cutoff
    set on their normal-level scores in `r` (as curve())."""
    part = evaluate.half(r, "pick") if halves else r
    normal = sorted(part["neg"].values(), reverse=True)
    budgets = sorted({max(0, round(s * len(normal))) for s in BUDGET_SHARES})
    edge = [normal[b] if b < len(normal) else float("-inf") for b in budgets]
    peak = evaluate.mww_scorer(model, frontend=p.microwakeword.frontend, gain_db=QUIET_DB)
    low = [peak(p.path("real_neg", "test", n)) for n in part["neg"]]
    return {
        "db": QUIET_DB,
        "budgets": budgets,
        "normal": [sum(v > e for v in normal) for e in edge],
        "false": [sum(v > e for v in low) for e in edge],
    }


def scored(r: dict, cutoff: float, halves: dict | None, take_names: set[str] | None = None) -> dict:
    """A candidate's held-out numbers at the cutoff: caught/false/positives/negatives on what the pick
    may see (the pick half, or everything without a split), plus "report" (the other half) and "full".
    take_names (takes.heldout_names): "takes" (positives, caught) on those of them in each part as well."""
    full = evaluate.at(r, cutoff)
    if take_names:
        full["takes"] = _takes_at(r, take_names, cutoff)

    def cv(part: dict) -> dict:
        t = [v for n, v in part["pos"].items() if n in take_names] if take_names else None
        return curve(list(part["pos"].values()), list(part["neg"].values()), t)

    if not halves:
        return {"cutoff": cutoff, **full, "curve": cv(r)}
    pick, report = evaluate.half(r, "pick"), evaluate.half(r, "report")
    out = {
        "cutoff": cutoff,
        **evaluate.at(pick, cutoff),
        "curve": cv(pick),
        "report": evaluate.at(report, cutoff),
        "full": full,
    }
    if take_names:
        out["takes"] = _takes_at(pick, take_names, cutoff)
        out["report"]["takes"] = _takes_at(report, take_names, cutoff)
    return out


def _drop(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _whole(cands: Path) -> bool:
    """Any finished candidate in the folder (s<N>; one still training is s<N>.part)?"""
    return any(d.is_dir() and d.name[1:].isdigit() for d in cands.glob("s*"))


def keep_previous(p: Project, log=print) -> None:
    """Move the last round's candidates (and its combined model) aside as *.previous, replacing older
    ones, and slim the candidates to their weights and models (KEEP_CANDIDATE)."""
    root = p.path("mww")
    cands, combined = root / "candidates", root / "combined"
    moved = []
    try:  # built with combine --previous: it belongs to the round kept in candidates.previous
        of_previous = bool(json.loads((combined / "combined.json").read_text()).get("previous"))
    except (OSError, ValueError, AttributeError):
        of_previous = False
    stopped = (
        os.path.lexists(cands) and not cands.is_symlink() and not (cands / "pick.json").exists()
    )
    if stopped and (not _whole(cands) or (root / "candidates.previous" / "pick.json").exists()):
        # a round stopped before its pick: it doesn't replace a round that finished (kept as
        # candidates.previous, with its combined model), and with no finished candidate there is
        # nothing in it to keep; otherwise it's kept as before, for combine --previous
        _drop(cands)
        if os.path.lexists(combined) and not of_previous:
            _drop(combined)  # built from the dropped round: it goes with it
    if os.path.lexists(cands):
        prev = root / "candidates.previous"
        _drop(prev)
        cands.rename(prev)
        for d in prev.glob("s*"):
            if d.is_dir() and not d.is_symlink():
                for x in d.iterdir():
                    if x.name not in KEEP_CANDIDATE and x.name != KEEP_RECORD:
                        _drop(x)
        moved.append("candidates")
        if os.path.lexists(combined) and of_previous:
            _drop(combined)  # built from the round just replaced: it goes with that round
        if not os.path.lexists(combined):  # an older combined model belongs to older candidates
            _drop(root / "combined.previous")
    if os.path.lexists(combined):
        _drop(root / "combined.previous")
        combined.rename(root / "combined.previous")
        moved.append("combined model")
    if moved:
        log(f"mww: kept the previous round's {' and '.join(moved)} in mww/*.previous")
