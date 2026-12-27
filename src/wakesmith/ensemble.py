"""Combined model: one microWakeWord file that averages the best-of-N candidates' probabilities.

Candidates trained from different seeds make different mistakes, while real calls score high in all of
them, so their mean fires less on noise without missing calls. On one house's held-out sets, at the same
budget of 5 false triggers, the mean of 3 candidates caught 21 calls / 144 far-away calls / 186 calls over
TV, against 18 / 123 / 163 for the best single candidate. The file is about N times the size of one model
and needs N times its tensor arena, and uses only the operator types a single model uses.

Device runtimes can cap how many operators a model has, counted over all its subgraphs (one caps it at
DEVICE_MAX_OPERATORS, 256, and refuses a bigger file at load). Each candidate adds about 66 (54 in the
main graph, 12 in the one that sets up its state), so 3 candidates fit and 4 don't: by default the kept
candidate and the next 2 best by the pick (DEFAULT_CANDIDATES) are combined, and any build over the cap is
refused, leaving an earlier combined model as it was.

<project>/mww/combined/
  tflite_stream_state_internal_quant/stream_state_internal_quant.tflite   the model
  combined.json   the candidates used, their seeds, when, the tensor arena for the manifest
  combine.log     TensorFlow's output of the builds

A new best-of-N run moves it to mww/combined.previous with its candidates (mww/candidates.previous);
combine(previous=True) builds mww/combined from those previous candidates. TensorFlow runs in a child
process (ensemble_build.py) with cwd = <project>/mww, off the GPU; a failed build leaves an earlier
combined model as it was.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import mww
from .project import Project

TFLITE = Path("tflite_stream_state_internal_quant", "stream_state_internal_quant.tflite")
WEIGHTS = "best_weights.weights.h5"
# microWakeWord's usual tensor arena for one model of this architecture (export.py); a combined model
# holds one copy of every candidate's state and activations
ARENA_PER_MODEL = 30000
DEVICE_MAX_OPERATORS = 256  # operators over all subgraphs some device runtimes load at most
DEFAULT_CANDIDATES = 3  # combined when none are named: about 200 operators


def operator_count(path: Path) -> int | None:
    """Operators in a .tflite file, over all its subgraphs (read from the flatbuffer, no TensorFlow);
    None when the file isn't a TFLite model."""
    b = Path(path).read_bytes()
    if b[4:8] != b"TFL3":
        return None

    def num(i: int, size: int, signed: bool = False) -> int:
        if i < 0 or i + size > len(b):
            raise IndexError(i)
        return int.from_bytes(b[i : i + size], "little", signed=signed)

    def u32(i: int) -> int:
        return num(i, 4)

    def field(table: int, n: int) -> int | None:  # where field n of a table is, None when unset
        vt = table - num(table, 4, signed=True)
        if 4 + 2 * n >= num(vt, 2):
            return None
        off = num(vt + 4 + 2 * n, 2)
        return table + off if off else None

    def vector(at: int | None) -> list[int]:  # a vector of tables: where each table is
        if at is None:
            return []
        v = at + u32(at)
        if 4 + 4 * u32(v) > len(b) - v:
            raise IndexError(v)
        return [v + 4 + 4 * i + u32(v + 4 + 4 * i) for i in range(u32(v))]

    try:
        model = u32(0)
        return sum(
            len(vector(field(g, 3))) for g in vector(field(model, 2))
        )  # subgraphs' operators
    except (IndexError, ValueError):
        return None


def folder(p: Project) -> Path:
    return p.path("mww", "combined")


def model_path(p: Project) -> Path:
    return folder(p) / TFLITE


def info(p: Project) -> dict | None:
    """combined.json of the built model, or None when there is none."""
    f = folder(p) / "combined.json"
    if not (f.exists() and model_path(p).exists()):
        return None
    try:
        return json.loads(f.read_text())
    except ValueError:
        return None


def note(i: dict) -> str:
    names = ",".join(f"s{n}" for n in i["candidates"])
    return (
        f"combined from the previous round's {names}"
        if i.get("previous")
        else f"combined from {names}"
    )


def candidates_dir(p: Project, previous: bool = False) -> Path:
    return p.path("mww", "candidates.previous" if previous else "candidates")


def previous(p: Project) -> dict | None:
    """The previous round kept in mww/candidates.previous: {"candidates": N with weights, "picked",
    "combined": whether its combined model was kept too}, or None."""
    have = available(p, previous=True)
    if not have:
        return None
    try:
        picked = json.loads((candidates_dir(p, True) / "pick.json").read_text()).get("picked")
    except (OSError, ValueError):
        picked = None
    return {
        "candidates": len(have),
        "numbers": [c["n"] for c in have],
        "picked": picked,
        "combined": (p.path("mww", "combined.previous") / TFLITE).exists(),
    }


def available(p: Project, previous: bool = False) -> list[dict]:
    """The candidates that finished with weights: {"n", "seed", "weights"} each, by number. pick.json
    lists them when the pick ran; otherwise (a run stopped before the pick) the s<N> folders do.
    previous: the previous round's (mww/candidates.previous)."""
    root = candidates_dir(p, previous)
    pick = root / "pick.json"
    listed: list[dict] = []
    if pick.exists():
        try:
            listed = json.loads(pick.read_text()).get("candidates", [])
        except ValueError:
            listed = []
    if not listed:
        listed = [
            {"n": int(d.name[1:])} for d in root.glob("s*") if d.is_dir() and d.name[1:].isdigit()
        ]
    out = []
    for c in sorted(listed, key=lambda c: c["n"]):
        w = root / f"s{c['n']}" / WEIGHTS
        if not c.get("failed") and w.is_file():
            out.append({"n": c["n"], "seed": c.get("seed"), "weights": w})
    return out


def combine(
    p: Project, candidates: list[int] | None = None, log=print, previous: bool = False
) -> Path:
    """Build the combined model from `candidates` (numbers; default: the DEFAULT_CANDIDATES best) and return
    its path. previous: from the previous round's candidates (mww/candidates.previous). Never touches
    mww/trained or the candidates."""
    have = {c["n"]: c for c in available(p, previous)}
    which = "the previous round's " if previous else ""
    if candidates:
        missing = [n for n in candidates if n not in have]
        if missing:
            raise ValueError(
                f"no trained weights for {which}candidate(s) {', '.join(f's{n}' for n in missing)}"
                f" (have: {', '.join(f's{n}' for n in have) or 'none'})"
            )
        use = [have[n] for n in dict.fromkeys(candidates)]
    else:
        use = sorted(
            _best(p, list(have.values()), previous)[:DEFAULT_CANDIDATES], key=lambda c: c["n"]
        )
    if len(use) < 2:
        raise ValueError(
            f"combining needs at least 2 trained candidates; {p.name} has {len(have)}"
            + (
                " in its previous round"
                if previous
                else " (set microwakeword.candidates to 3 and train)"
            )
        )
    cfg = p.path("mww", "training.yaml")
    if not cfg.exists():
        raise ValueError(f"{cfg} is missing: train microWakeWord first")
    out = folder(p)
    out.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix=".build-", dir=out))
    log_file = out / "combine.log"
    names = ",".join(f"s{c['n']}" for c in use)
    log(f"mww: combining {which}candidates {names} into one model")
    mww.more_open_files()
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "-1",
        "TF_CPP_MIN_LOG_LEVEL": "2",
    }
    cmd = [sys.executable, "-m", "wakesmith.ensemble_build", str(build)]
    cmd += [str(c["weights"]) for c in use]
    t0 = time.time()
    try:
        with open(log_file, "a") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} combine {which}{names}\n")
            f.flush()
            rc = subprocess.run(
                cmd, cwd=p.path("mww"), stdout=f, stderr=subprocess.STDOUT, env=env, check=False
            ).returncode
        built = build / TFLITE
        if rc != 0 or not built.exists():
            raise RuntimeError(f"combining the candidates failed (exit {rc}): see {log_file}")
        ops = operator_count(built)
        if ops is not None and ops > DEVICE_MAX_OPERATORS:
            raise ValueError(
                f"the combined model of {len(use)} candidates has {ops} operators; device runtimes"
                f" may refuse more than {DEVICE_MAX_OPERATORS}: combine fewer (about"
                f" {DEVICE_MAX_OPERATORS * len(use) // ops} fit)"
            )
        shutil.rmtree(out / TFLITE.parent, ignore_errors=True)
        (out / TFLITE.parent).mkdir()
        os.replace(built, out / TFLITE)
        meta = {
            "candidates": [c["n"] for c in use],
            "seeds": [c["seed"] for c in use],
            "created": time.time(),
            "seconds": round(time.time() - t0, 1),
            "bytes": (out / TFLITE).stat().st_size,
            "tensor_arena_size": ARENA_PER_MODEL * len(use),
            "operators": ops,
            "previous": previous,
            "recordings": _round_recordings(p, previous),
            # FLEURS as background in any candidate's features (their recipe records): for the
            # combined model's license note
            "speech_background": any(_used_speech(p, c["n"], previous) for c in use),
            # the loudness range the candidates learned at (one round's share its features): for
            # the verifier, which trains at the range its wake word model did
            "gain_db": list(_gain(p, use[0]["n"], previous)),
        }
        (out / "combined.json").write_text(json.dumps(meta, indent=1))
    finally:
        shutil.rmtree(build, ignore_errors=True)
    log(f"mww: combined model of {names}: {meta['bytes'] / 1024:.0f} KB in {meta['seconds']:.0f} s")
    return out / TFLITE


def _best(p: Project, cands: list[dict], previous: bool) -> list[dict]:
    """The candidates best first: the kept one, then on the terms the pick chose by (candidates.strength:
    the matched-false-trigger curve, or calls caught at the cutoff for an older pick.json); in number
    order when there is no pick to go by."""
    from .candidates import strength

    try:
        pick = json.loads((candidates_dir(p, previous) / "pick.json").read_text())
    except (OSError, ValueError):
        return cands
    seen = {
        c.get("n"): c
        for c in pick.get("candidates", [])
        if isinstance(c, dict) and not c.get("failed")
    }
    key = strength(list(seen.values()))

    def rank(c: dict):
        s = seen.get(c["n"])
        return (c["n"] != pick.get("picked"), s is None, key(s) if s else (), c["n"])

    return sorted(cands, key=rank)


def _round_recordings(p: Project, previous: bool) -> str | None:
    """The fingerprint of the recordings the candidates of that round were trained beside (pick.json
    "recordings", real.held_fingerprint), if recorded."""
    try:
        return json.loads((candidates_dir(p, previous) / "pick.json").read_text()).get("recordings")
    except (OSError, ValueError, AttributeError):
        return None


def _used_speech(p: Project, n: int, previous: bool) -> bool:
    try:
        f = candidates_dir(p, previous) / f"s{n}" / "recipe.json"
        return bool(json.loads(f.read_text()).get("speech_background"))
    except (OSError, ValueError, AttributeError):
        return False  # a candidate from before the record: built without it


def _gain(p: Project, n: int, previous: bool) -> tuple[float, float]:
    try:
        rec = json.loads((candidates_dir(p, previous) / f"s{n}" / "recipe.json").read_text())
    except (OSError, ValueError, RecursionError):
        rec = None  # a candidate from before the record: microWakeWord's range
    return mww.recipe_gain(rec)


def remove(p: Project) -> None:
    """Drop the combined model (its candidates are being replaced)."""
    shutil.rmtree(folder(p), ignore_errors=True)
