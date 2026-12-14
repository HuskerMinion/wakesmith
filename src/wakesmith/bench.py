"""Compare models on a clip list at the same false-wake level as a baseline model (`wakesmith bench`).

Clip list: one clip per line, `name TAB path TAB label [TAB group]`; label is call, miss (a call the
device missed) or false; the group is the 4th column, else the part of the name before "|", else
"all". Lines starting with # are skipped.

The baseline's false wakes at its cutoff set the budget. Every model is scored at its matched cutoff:
the lowest cutoff (in 0.001 steps) that keeps its false wakes within the budget, so the rows compare
calls caught at an equal false-wake level. Separate groups (e.g. clips recorded while something
was playing, which devices judge with their own threshold) are matched on their own budget at their
own baseline cutoff. A score counts at a cutoff when it is >= the cutoff, as on the devices.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

LABELS = ("call", "miss", "false")
CALL = ("call", "miss")
STEPS = [c / 1000 for c in range(500, 1000)]


@dataclass(frozen=True)
class Clip:
    name: str
    path: Path
    label: str
    group: str


def load_clips(path: Path) -> list[Clip]:
    clips: list[Clip] = []
    seen: set[str] = set()
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) < 3:
            raise ValueError(f"{path}:{n}: want name, path and label, tab-separated")
        name, wav, label = parts[0], parts[1], parts[2]
        if label not in LABELS:
            raise ValueError(f"{path}:{n}: label {label!r} (want one of {', '.join(LABELS)})")
        if name in seen:
            raise ValueError(f"{path}:{n}: clip name {name!r} twice")
        seen.add(name)
        group = (
            parts[3]
            if len(parts) > 3 and parts[3]
            else name.split("|", 1)[0]
            if "|" in name
            else "all"
        )
        clips.append(Clip(name, Path(wav).expanduser(), label, group))
    if not clips:
        raise ValueError(f"{path}: no clips")
    return clips


def false_at(scores: dict[str, float], clips: Sequence[Clip], cutoff: float) -> int:
    return sum(scores[c.name] >= cutoff for c in clips if c.label == "false")


def calls_at(scores: dict[str, float], clips: Sequence[Clip], cutoff: float) -> int:
    return sum(scores[c.name] >= cutoff for c in clips if c.label in CALL)


def matched_cutoff(scores: dict[str, float], clips: Sequence[Clip], budget: int) -> float | None:
    return next((c for c in STEPS if false_at(scores, clips, c) <= budget), None)


def compare(
    scores: dict[str, dict[str, float]],
    clips: Sequence[Clip],
    baseline: str,
    cutoff: float,
    separate: dict[str, float] | None = None,
) -> dict:
    """scores: model -> clip name -> peak. Returns the matched table as data (see format_table)."""
    separate = separate or {}
    main = [c for c in clips if c.group not in separate]
    groups = sorted({c.group for c in main if c.label in CALL})
    budget = false_at(scores[baseline], main, cutoff)
    sep_budget = {
        g: false_at(scores[baseline], [c for c in clips if c.group == g], t)
        for g, t in separate.items()
    }
    rows = []
    for m, s in scores.items():
        t = cutoff if m == baseline else matched_cutoff(s, main, budget)
        row: dict = {"model": m, "cutoff": t, "false": None, "calls": {}, "separate": {}}
        if t is not None:
            row["false"] = false_at(s, main, t)
            for g in groups:
                row["calls"][g] = calls_at(s, [c for c in main if c.group == g], t)
        for g, gt in separate.items():
            sub = [c for c in clips if c.group == g]
            st = gt if m == baseline else matched_cutoff(s, sub, sep_budget[g])
            row["separate"][g] = {
                "cutoff": st,
                "false": None if st is None else false_at(s, sub, st),
                "calls": None if st is None else calls_at(s, sub, st),
            }
        rows.append(row)
    sizes = {g: sum(c.group == g and c.label in CALL for c in main) for g in groups}
    return {
        "baseline": baseline,
        "cutoff": cutoff,
        "budget": budget,
        "groups": groups,
        "sizes": sizes,
        "separate": {g: {"cutoff": separate[g], "budget": sep_budget[g]} for g in separate},
        "rows": rows,
    }


def format_table(r: dict, title: str = "") -> str:
    def num(v) -> str:
        return "-" if v is None else str(v)

    head = ["model", "cutoff", "false"] + [f"{g} calls/{r['sizes'][g]}" for g in r["groups"]]
    for g in r["separate"]:
        head += [f"{g} cutoff", f"{g} false", f"{g} calls"]
    lines = []
    if title:
        lines.append(f"## {title}")
    lines.append(
        f"matched to {r['baseline']} @{r['cutoff']:.3f}: {r['budget']} false"
        + "".join(
            f"; {g} @{v['cutoff']:.3f}: {v['budget']} false" for g, v in r["separate"].items()
        )
    )
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for row in r["rows"]:
        cells = [
            row["model"],
            "-" if row["cutoff"] is None else f"{row['cutoff']:.3f}",
            num(row["false"]),
        ]
        cells += [num(row["calls"].get(g)) for g in r["groups"]]
        for g in r["separate"]:
            v = row["separate"][g]
            cells += [
                "-" if v["cutoff"] is None else f"{v['cutoff']:.3f}",
                num(v["false"]),
                num(v["calls"]),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def list_digest(clips: Sequence[Clip], engine_id: str = "") -> str:
    """The clip list as scored: names, paths, and each file's size and time, so a clip recorded again
    at the same path (or another engine build, engine_id) scores again."""
    h = hashlib.sha256(engine_id.encode())
    for c in clips:
        try:
            st = c.path.stat()
            stamp = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            stamp = "missing"
        h.update(f"{c.name}\t{c.path}\t{stamp}\n".encode())
    return h.hexdigest()[:12]


def engine_id(path: Path) -> str:
    """An engine build's identity for the cache: size and modification time."""
    st = path.stat()
    return f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def cached_scores(
    cache: Path,
    tflite: Path,
    clips: Sequence[Clip],
    front: str,
    gain_db: float,
    scorer: Callable[[Path, Sequence[tuple[str, Path]], str, float], dict[str, float]],
    engine: str = "",
) -> dict[str, float]:
    """scorer(tflite, [(name, path)], front, gain_db) -> peaks, kept in `cache` by model checksum, clip
    list (with each file's size and time), engine build, front end and gain: a change to any scores
    again."""
    sha = hashlib.sha256(tflite.read_bytes()).hexdigest()[:8]
    gain = f"{gain_db:g}"
    f = cache / f"{sha}-{front}-g{gain}-{list_digest(clips, engine)}.json"
    if f.exists():
        try:
            got = json.loads(f.read_text())
        except (OSError, ValueError):
            got = None
        if isinstance(got, dict) and all(isinstance(got.get(c.name), (int, float)) for c in clips):
            return got
        # damaged or not this clip list's scores: score again
    s = scorer(tflite, [(c.name, c.path) for c in clips], front, gain_db)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(s))
    tmp.replace(f)  # whole or not at all, also with two benches at once
    return s
