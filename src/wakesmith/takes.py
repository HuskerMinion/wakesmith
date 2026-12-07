"""Takes recorded on a device: a person starts a counted run on the device (N captures, a beep before
each), and the device sends each capture through the device upload as a clip of kind "take". They are
takes of the phrase by definition, so no one needs to listen: the import (rounds.import_folder) puts them
straight into the wake word's recordings (recordings/pos, as if recorded on the page), where they are
trained on and can be held out, renamed to a speaker or deleted like any other take.

A take's sidecar carries "word" (the wake word / model id; matched against devices.model_prefix like a
clip's "model"), "run" (one id per run), "index" (the capture's number in it) and "frame"/"front" (which
audio the device recorded). devices/takes.json remembers which ones came in, so each comes in once.

A run is trained on or held out as a test set as a whole (devices.takes): a run recorded on purpose
keeps every capture with speech in it (silent ones are refused), so a held-out run counts misses
honestly, which clips saved when a model fired cannot. Each run's role is set when its first take comes in (devices/take_runs.json) and stays.
"""

from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from . import recordings
from .project import Project
from .real import SR, RealData, flat_name, read_16k_mono

KIND = "take"


def _index(p: Project) -> Path:
    return p.path("devices", "takes.json")


def heldout_names(p: Project) -> set[str]:
    """The prepared names (real.flat_name) of the held-out takes from device take runs: the clips a
    test or pick can count misses on, since a run recorded on purpose keeps every call."""
    files = {f for f in done(p).values() if f}
    if not files:
        return set()
    try:
        real = RealData(p)
        rec = p.path("recordings", "pos").resolve()
        return {
            flat_name(s, f)
            for s in real.of_kind("wake")
            if real.sources[s].resolve() == rec
            for f in real.heldout(s)
            if f in files
        }
    except (OSError, ValueError):
        return set()


def done(p: Project) -> dict[str, str]:
    """{take id (device/name.wav): the recordings file it became, "" for one refused}."""
    f = _index(p)
    try:
        d = json.loads(f.read_text()) if f.exists() else {}
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _takes_locked(p: Project):
    """takes.json and take_times.json change under recordings' lock (re-entrant in a thread): a take
    is a recording and its entries together."""
    return recordings.locked(p)


def forget_file(p: Project, name: str) -> None:
    """A recording deleted from recordings/pos: a device take that became it now names no file ("",
    so it isn't brought in again), and a page take given that name later isn't counted as one."""
    with _takes_locked(p):
        seen = done(p)
        hit = [k for k, v in seen.items() if v == name]
        if hit:
            seen.update(dict.fromkeys(hit, ""))
            _write_json(_index(p), seen)


MODES = ("alternate", "train", "test")


def _runs_path(p: Project) -> Path:
    return p.path("devices", "take_runs.json")


def runs(p: Project) -> dict[str, str]:
    """{run key: "train" | "test"}, in the order the runs came in."""
    f = _runs_path(p)
    try:
        d = json.loads(f.read_text()) if f.exists() else {}
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


SESSION_GAP_S = (
    600  # takes without a run id: a new run after this long since the device's last take
)


def _sessions_path(p: Project) -> Path:
    return p.path("devices", "take_sessions.json")


def _load(f: Path) -> dict:
    try:
        d = json.loads(f.read_text()) if f.exists() else {}
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _secs(at: str) -> float | None:
    try:
        return datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


KEEP_SPANS = 20  # recent runs without an id remembered per device (a late take finds its own)


def _spans(sessions: dict, device: str) -> list[dict]:
    s = sessions.get(device)
    if isinstance(s, dict):  # one span, as the first 0.4.13 builds wrote it
        s = [s]
    return [x for x in s if isinstance(x, dict)] if isinstance(s, list) else []


def run_key(device: str, meta: dict, at: str = "", sessions: dict | None = None) -> str:
    """A run's key: the device's run id; with none sent, the device and the time its run began, a run
    going on while its takes come no more than SESSION_GAP_S apart (sessions: {device: [{"key",
    "first", "last"}, ...]}, the device's recent runs; read only: note() records a take once it is in).
    A take that arrives late or out of order joins the run whose span it falls in."""
    run = str(meta.get("run") or "").strip()[:64]  # a device's id; never an unbounded key
    if run:
        return f"{device}/{run}"
    at = at or str(meta.get("at") or "")
    now = _secs(at)
    if now is not None:
        for s in reversed(_spans(sessions or {}, device)):  # the newest run first
            first, last = _secs(str(s.get("first") or s.get("last"))), _secs(str(s.get("last")))
            if (
                first is not None
                and last is not None
                and first - SESSION_GAP_S <= now <= last + SESSION_GAP_S
            ):
                return str(s.get("key"))
    return f"{device}/{at[:16]}"


def note(sessions: dict, device: str, key: str, at: str) -> None:
    """Record a take without a run id that came in (added or refused): its run's span grows to it, a
    new run is added; other runs stay as they were."""
    spans = _spans(sessions, device)
    s = next((x for x in spans if x.get("key") == key), None)
    if s is None:
        s = {"key": key, "first": at, "last": at}
        spans.append(s)
    else:
        now = _secs(at)
        if now is not None:
            if now < (_secs(str(s.get("first") or s.get("last"))) or now):
                s["first"] = at
            if now > (_secs(str(s.get("last"))) or now):
                s["last"] = at
    # the most recent runs, and always the one just noted (a late, older run stays whole)
    spans.sort(key=lambda x: _secs(str(x.get("last"))) or 0.0)
    keep = [x for x in spans if x is not s][-(KEEP_SPANS - 1) :] + [s]
    sessions[device] = sorted(keep, key=lambda x: _secs(str(x.get("last"))) or 0.0)


def next_role(p: Project, known: dict[str, str]) -> str:
    """The role a new run gets: in "alternate", the first run is the test and then the opposite of the
    last run given a role; otherwise the mode itself."""
    mode = p.devices.takes if p.devices.takes in MODES else "alternate"
    if mode != "alternate":
        return mode
    last = next(reversed(known.values()), None) if known else None
    return "train" if last == "test" else "test"


def take_time(wav: Path, meta: dict) -> str:
    """When the take was recorded: its sidecar's "at", else the file's time (as a clip's import does)."""
    at = str(meta.get("at") or "")
    if at:
        return at
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wav.stat().st_mtime))
    except OSError:
        return ""


def is_take(meta: dict, rel: Path) -> bool:
    """A take by its sidecar, or (no sidecar kind) by the inbox's <device>/take/ folder."""
    kind = meta.get("kind")
    return kind == KIND if kind else KIND in rel.parts[:-1]


def word(meta: dict) -> str:
    return str(meta.get("model") or meta.get("word") or "")


def condition(device: str, meta: dict) -> str:
    """What the recordings list shows for the take: the device, and run and capture when given."""
    bits = [f"device take: {device}"]
    if meta.get("run"):
        bits.append(f"run {str(meta['run'])[:24]}")
    if isinstance(meta.get("index"), int) and not isinstance(meta.get("index"), bool):
        bits.append(f"#{meta['index']}")
    frame = meta.get("frame") or meta.get("front")
    if frame:
        bits.append(str(frame)[:12])
    return ", ".join(bits)


def add(p: Project, items: list[tuple[str, str, Path, dict]]) -> tuple[int, int, int]:
    """Bring in takes, [(id, device, wav, meta)], oldest first. Returns (added, unreadable, refused): a
    WAV that can't be read is counted and tried again next time; one recordings refuses (silent, too
    short or long) is counted once and remembered (as "") so it isn't tried again."""
    seen, roles, sessions = done(p), runs(p), _load(_sessions_path(p))
    added = unreadable = refused = 0
    for cid, device, wav, meta in items:
        # the recording, its time and its takes.json entry in one step: a new version copying the
        # project, or a delete on the page, sees all of them or none (recordings' lock, re-entrant)
        with recordings.locked(p):
            if cid in seen:
                continue
            at = take_time(wav, meta)
            key = run_key(device, meta, at, sessions)
            # a run gets its role with its first take in
            role = roles.get(key) or _role_heard_elsewhere(p, device, at) or next_role(p, roles)
            if _heard_elsewhere_as_other(p, device, at, role):
                # the same call, recorded on another device in the other role: trained on there and
                # tested here (or the reverse) it would leak; that device's take stands for it
                seen[cid] = ""
                refused += 1
                _in_run(
                    p, sessions, device, key, at, meta
                )  # still part of its run, as a refused one
                with _takes_locked(p):
                    cur = done(p)
                    cur[cid] = ""
                    _write_json(_index(p), cur)
                continue
            try:
                a = read_16k_mono(wav)
                buf = io.BytesIO()
                sf.write(
                    buf,
                    np.clip(np.round(a * 32768), -32768, 32767).astype(np.int16),  # 16 kHz: exact
                    SR,
                    format="WAV",
                    subtype="PCM_16",
                )
                r = recordings.add(
                    p,
                    "pos",
                    buf.getvalue(),
                    condition=condition(device, meta),
                    heldout=role == "test",
                    choose=False,
                )
            except recordings.LabelsError:  # recordings' labels.csv needs a person: try again after
                unreadable += 1
                continue
            except ValueError:  # silent, too short or long, an odd rate: the same next time
                seen[cid] = ""
                refused += 1
                _in_run(p, sessions, device, key, at, meta)
            except (RuntimeError, OSError):  # unreadable, maybe still being written: next time
                unreadable += 1
                continue
            else:
                seen[cid] = r["file"]
                added += 1
                if at:  # device clips saved around it follow its role (rounds.apply)
                    with _takes_locked(p):
                        times = _load(_times_path(p))
                        times[cid] = at
                        _write_json(_times_path(p), times)
                _in_run(p, sessions, device, key, at, meta)
                if key not in roles:
                    roles[key] = role
                    _write_json(_runs_path(p), roles)
            # after each one: interrupted, at most the take being added comes in twice. Merged into the
            # file as it is now: a take deleted meanwhile (forget_file) stays forgotten
            with _takes_locked(p):
                cur = done(p)
                cur[cid] = seen[cid]
                _write_json(_index(p), cur)
    return added, unreadable, refused


NEAR_TAKE_S = 60  # a device clip this close to a take from the same device may be the same call
NEAR_OTHER_S = 10  # from another device (which heard the call too), clocks a little apart


def _times_path(p: Project) -> Path:
    return p.path("devices", "take_times.json")


_NAME_TIME = re.compile(r"(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})")


def take_roles(p: Project) -> dict[str, list[tuple[float, bool]]]:
    """{device: [(time, held out), ...]} of the device takes in recordings now (deleted ones gone; a
    take's train/test as it is set now). A take from before 0.4.14 has no time recorded: the one in
    its name is used when there is one (UTC, as TECHO5 names its clips)."""
    times = _load(_times_path(p))
    try:
        held = recordings._held(recordings.folder(p, "pos"))
    except (OSError, ValueError):
        held = set()
    out: dict[str, list[tuple[float, bool]]] = {}
    for cid, f in done(p).items():
        if not f or "/" not in cid:
            continue
        at = str(times.get(cid) or "")
        if not at and (m := _NAME_TIME.search(cid.split("/", 1)[1])):
            at = "{}-{}-{}T{}:{}:{}Z".format(*m.groups())
        t = _secs(at)
        if t is not None:
            out.setdefault(cid.split("/", 1)[0], []).append((t, f in held))
    return out


BOTH = "both"  # near_take: takes of both roles that close (the clip is left out of both)


def near_take(roles: dict, device: str, at: str) -> bool | str | None:
    """For a device clip: True when the takes near it are held out (the clip is held out with them),
    False when they train (the clip trains with them, never tests their own call), BOTH when there are
    both, None when no take is that close. Near: within NEAR_TAKE_S on the clip's own device, within
    NEAR_OTHER_S on another one (which may have heard the same call)."""
    now = _secs(at)
    if now is None:
        return None
    near = {
        h
        for dev, ts in roles.items()
        for t, h in ts
        if abs(t - now) <= (NEAR_TAKE_S if dev == device else NEAR_OTHER_S)
    }
    return BOTH if len(near) == 2 else next(iter(near), None)


def _role_heard_elsewhere(p: Project, device: str, at: str) -> str:
    """A new run's role when another device recorded a take of the same call (within NEAR_OTHER_S):
    that take's, so one call isn't trained on from one device and tested from another; "" otherwise."""
    now = _secs(at)
    if now is None:
        return ""
    near = {
        h
        for dev, ts in take_roles(p).items()
        if dev != device
        for t, h in ts
        if abs(t - now) <= NEAR_OTHER_S
    }
    return ("test" if near == {True} else "train") if len(near) == 1 else ""


def _heard_elsewhere_as_other(p: Project, device: str, at: str, role: str) -> bool:
    """Whether a take of the same call (within NEAR_OTHER_S) on another device has the other role."""
    now = _secs(at)
    if now is None:
        return False
    return any(
        h != (role == "test")
        for dev, ts in take_roles(p).items()
        if dev != device
        for t, h in ts
        if abs(t - now) <= NEAR_OTHER_S
    )


def held_out_clip(roles: dict, device: str, at: str, holdout_from: str) -> bool:
    """Whether rounds.apply holds a device clip out: as the take it may be the same call as, else from
    holdout_from on."""
    r = near_take(roles, device, at)
    return at >= holdout_from if r is None else r is True  # BOTH: apply leaves it out


def _in_run(p: Project, sessions: dict, device: str, key: str, at: str, meta: dict) -> None:
    if not str(meta.get("run") or "").strip():  # only runs without an id are tracked by time
        note(sessions, device, key, at)
        _write_json(_sessions_path(p), sessions)


def _write_json(f: Path, data: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(f)
