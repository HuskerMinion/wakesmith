"""Device clips: the clips your devices saved (false wakes and real calls), labeled into the next round.

The loop that makes a wake word good in a real home: devices save a clip whenever the model fires (or
nearly fires); those clips are the best negatives there are, and the real calls among them the best
positives. This module brings them in and turns them into training data:

1. import_folder: copy clips from a folder (any layout; a puller's <device>/.../clip.wav works) into
   <project>/devices/inbox/<device>/. A sidecar <clip>.json with "at" (ISO time), "model" and "score"
   is read when present (its "device" names the device, else the first folder below the one imported),
   else the file time is used. Copies, because device clip folders are often
   pruned after a while.
2. transcribe: Whisper on every clip not transcribed yet (Hugging Face
   transformers on the GPU, or faster-whisper when installed, the engine Home Assistant uses).
3. suggest: "wake" when the transcript says the phrase, "not_wake" when it has none of the phrase's
   words, "unclear" otherwise. You confirm or change labels (label(), the Device clips page).
4. apply: labeled clips go to <project>/devices/pos and devices/neg with labels.csv, and the newest
   ones (on or after `holdout_from`, a time) into HELDOUT.txt, so the test is on days the model never
   trained on (a random split flatters it: clips of one day share voices and noise). real.py reads both
   folders as extra sources ("dpos", "dneg").
"""

from __future__ import annotations

import csv
import fcntl
import functools
import json
import math
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import soundfile as sf

from . import project as projects
from . import takes
from .project import Project
from .real import SR, copy_as_16k_mono, read_16k_mono

LABELS = ("wake", "not_wake", "skip")
# what a device saved the clip as (inbox.KINDS without "take", which goes to recordings, and
# "ambient", which is never imported)
KINDS = ("wake", "nearmiss", "mistake", "noise", "gated")
AMBIENT = "ambient"  # room audio a device recorded on purpose (inbox.AMBIENT): never imported
MIN_TRIM_S = 0.3  # the shortest part of a clip a trim may keep


def _inbox(p: Project) -> Path:
    return p.path("devices", "inbox")


_mine = threading.local()  # per thread: the projects whose lock it holds
_fallbacks: dict[str, threading.Lock] = {}
_fallbacks_lock = threading.Lock()


def _fallback(key: str) -> threading.Lock:
    with _fallbacks_lock:
        return _fallbacks.setdefault(key, threading.Lock())


@contextmanager
def index_lock(p: Project):
    """One change to a project's device clip index (clips.json, deleted.json, takes.json, devices/pos
    and neg) at a time, across processes: a sync, the page and the command line each read the index,
    change it and write it back.
    Nested use in one thread takes the lock once."""
    key = str(p.dir.resolve())
    held = getattr(_mine, "keys", set())
    if key in held:
        yield
        return
    with open(p.dir / ".devices.lock", "a") as fd:  # in the project folder: no folder made for it
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            fallback = None
        except OSError:  # a network share without flock: this process's threads, at least
            fallback = _fallback(key)
            fallback.acquire()
        _mine.keys = held | {key}
        try:
            yield
        finally:
            _mine.keys = held
            if fallback is None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:
                fallback.release()


def _serial(fn):
    @functools.wraps(fn)
    def run(p: Project, *a, **kw):
        with index_lock(p):
            return fn(p, *a, **kw)

    return run


def _index_path(p: Project) -> Path:
    return p.path("devices", "clips.json")


def load(p: Project) -> list[dict]:
    f = _index_path(p)
    clips = json.loads(f.read_text()) if f.exists() else []
    for c in clips:  # waiting since an older wakesmith: as _merge_text suggests now
        if (
            c.get("label") is None
            and c.get("suggestion") == "not_wake"
            and not c.get("person")
            and fired(c, p.microwakeword.cutoff)
        ):
            c["suggestion"] = "unclear"
    return clips


def _save(p: Project, clips: list[dict]) -> None:
    f = _index_path(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(clips, indent=1))
    tmp.replace(f)


def _deleted_path(p: Project) -> Path:
    return p.path("devices", "deleted.json")


def deleted(p: Project) -> set[str]:
    """Ids of clips a person deleted: an import never brings them in again."""
    f = _deleted_path(p)
    try:
        return set(json.loads(f.read_text())) if f.exists() else set()
    except (json.JSONDecodeError, OSError, TypeError):
        return set()


def _deleted_log_path(p: Project) -> Path:
    return p.path("devices", "deleted_log.json")


def deleted_log(p: Project) -> list[dict]:
    """The clips a person deleted, newest first: {"id", "file" (the original's path, "" when not
    known), "kind", "at" (the clip's time), "deleted" (when), "removed" (the original went too),
    "kept" (why it stayed, when removal was asked for)}. Clips deleted before 0.4.14 aren't in it."""
    f = _deleted_log_path(p)
    try:
        rows = json.loads(f.read_text()) if f.exists() else []
    except (json.JSONDecodeError, OSError):
        return []
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def removable_folder(p: Project) -> Path | None:
    """The folder whose originals a delete may remove: the Device upload inbox (wakesmith wrote those
    files), and only when it is this word's sync folder. Any other folder is only read."""
    if not p.devices.source:
        return None
    from . import inbox

    try:
        up = inbox.folder().resolve()
        return up if Path(p.devices.source).expanduser().resolve() == up else None
    except OSError:
        return None


def _wanted_elsewhere(p: Project, c: dict, root: Path) -> str:
    """The name of another wake word that syncs from `root` (or a folder in or above it holding the clip),
    would take clip c and hasn't brought it in yet ("" for none): removing the original would lose it
    there."""
    me = p.dir.resolve()
    for pf in projects.project_files():
        try:
            q = projects.load(pf.parent)
        except (OSError, ValueError, TypeError):
            continue
        if q.dir.resolve() == me or not q.devices.source:
            continue
        try:  # a word syncing from the inbox, a folder inside it or one above it (as arrival.takers)
            src = Path(q.devices.source).expanduser().resolve()
            orig = Path(c["file"]).resolve() if c.get("file") else None
            if not (
                orig.is_relative_to(src)
                if orig
                else (root.is_relative_to(src) or src.is_relative_to(root))
            ):
                continue
        except OSError:
            continue
        if q.devices.model_prefix and not str(c.get("model", "")).startswith(
            q.devices.model_prefix
        ):
            continue
        if q.devices.since and str(c.get("at", "")) < q.devices.since:
            continue
        if c["id"] not in {x["id"] for x in load(q)} | deleted(q):
            return q.label or q.name
    return ""


def _remove_original(p: Project, c: dict, root: Path | None) -> tuple[bool, str]:
    """Remove a deleted clip's original (wav + json) from the Device upload inbox; (removed, why
    not)."""
    if root is None:
        return False, "the sync folder isn't the Device upload folder"
    src = c.get("file") or ""
    if not src:
        return False, "where the original is isn't known"
    try:
        wav = Path(src).resolve()
    except OSError:
        return False, "the original can't be read"
    if (
        root not in wav.parents
        or wav.suffix.lower() != ".wav"
        or wav.name != c["id"].split("/")[-1]
    ):
        return False, "the original isn't in the Device upload folder"
    if not wav.is_file():
        return True, ""  # gone already
    other = _wanted_elsewhere(p, c, root)
    if other:
        return False, f"{other} hasn't brought it in yet"
    wav.with_suffix(".json").unlink(missing_ok=True)
    wav.unlink(missing_ok=True)
    return True, ""


@_serial
def delete(p: Project, ids: list[str], remove_originals: bool | None = None) -> int:
    """Delete clips: the copy here and the index entry go, and the id is remembered so the next import
    or sync skips the clip. It also leaves devices/pos and devices/neg, so training never meets a clip
    that is gone. The original stays where the device put it, unless `remove_originals` (default: the
    word's devices.remove_originals) and it is in the Device upload folder (removable_folder) and no
    other wake word syncing from there still needs it. Returns how many; deleted_log() has the rest."""
    return delete_clips(p, ids, remove_originals)["deleted"]


@_serial
def delete_clips(p: Project, ids: list[str], remove_originals: bool | None = None) -> dict:
    """delete(), returning {"deleted", "removed" (originals removed), "kept" (originals asked to go
    that stayed)}."""
    want = set(ids)
    if remove_originals is None:
        remove_originals = p.devices.remove_originals
    root = removable_folder(p) if remove_originals else None
    clips = load(p)
    gone = [c for c in clips if c["id"] in want]
    for c in gone:  # every id checked first: a bad one deletes nothing
        if not (_addressable(c["id"]) or _legacy(c["id"])):
            raise ValueError(f"bad clip id: {c['id']}")
    for c in gone:
        if _addressable(c["id"]):  # a legacy id ("/x.wav") has no file to reach
            file(p, c["id"]).unlink(missing_ok=True)
    f = _deleted_path(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(sorted(deleted(p) | {c["id"] for c in gone})))
    tmp.replace(f)
    _save(p, [c for c in clips if c["id"] not in want])
    for c in gone:
        _drop_used(p, c["id"])
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows, removed, kept = [], 0, 0
    for c in gone:
        row = {
            "id": c["id"],
            "file": c.get("file") or "",
            "kind": c.get("kind") or "",
            "at": c.get("at") or "",
            "deleted": when,
            "removed": False,
        }
        if remove_originals:
            try:
                ok, why = _remove_original(p, c, root)
            except OSError as e:  # the clip is deleted here all the same
                ok, why = False, f"couldn't remove it ({e.strerror or e})"
            row["removed"] = ok
            if why:
                row["kept"] = why
            removed += ok
            kept += not ok
        rows.append(row)
    if rows:
        lf = _deleted_log_path(p)
        old = [r for r in deleted_log(p) if r.get("id") not in want]
        tmp = lf.with_suffix(".part")
        tmp.write_text(json.dumps(rows + old, indent=1))
        tmp.replace(lf)
    return {"deleted": len(gone), "removed": removed, "kept": kept}


def _inside(cid: str) -> bool:
    """A clip id that names a file under a folder: no absolute path, no "..", no empty part ("." as
    the folder, from an older import, is the inbox itself and safe)."""
    parts = cid.split("/")
    return len(parts) == 2 and parts[0] not in ("", "..") and parts[1] not in ("", ".", "..")


def _drop_used(p: Project, cid: str) -> None:
    """Take a deleted clip out of devices/pos and devices/neg (its labels.csv row, HELDOUT.txt line and
    link or trimmed copy), and nothing else: the other labels stay as they were last used. The lists
    are replaced whole (a reader never sees half of one) before the file goes."""
    if not _inside(cid):
        return
    for sub in ("pos", "neg"):
        d = p.path("devices", sub)
        lab = d / "labels.csv"
        if lab.exists():
            with open(lab, newline="", encoding="utf-8") as fd:
                rows = list(csv.reader(fd))
            keep = [r for r in rows if not r or r[0] != cid]
            if len(keep) != len(rows):
                tmp = lab.with_suffix(".part")
                with open(tmp, "w", newline="", encoding="utf-8") as fd:
                    csv.writer(fd).writerows(keep)
                tmp.replace(lab)
        held = d / "HELDOUT.txt"
        if held.exists():
            lines = held.read_text(encoding="utf-8").splitlines(keepends=True)
            keep_l = [x for x in lines if x.strip() != cid]
            if len(keep_l) != len(lines):
                tmp = held.with_suffix(".part")
                tmp.write_text("".join(keep_l), encoding="utf-8")
                tmp.replace(held)
        f = d / cid
        if f.is_symlink() or f.exists():
            f.unlink()


@_serial
def set_trim(p: Project, cid: str, start: float | None, end: float | None = None) -> dict | None:
    """Keep only start..end (seconds) of a clip when it goes into training or the test (apply()); the
    clip's own file stays whole. start None clears the trim. Returns the clip's index entry."""
    clips = load(p)
    c = next((c for c in clips if c["id"] == cid), None)
    if c is None:
        raise KeyError(cid)
    if start is None:
        c.pop("trim", None)
    else:
        dur = sf.info(str(file(p, cid))).duration
        s, e = round(float(start), 3), round(float(dur if end is None else end), 3)
        if not (0 <= s < e <= dur + 0.001):
            raise ValueError(f"trim must be within the clip (0-{dur:.2f} s), start before end")
        if e - s < MIN_TRIM_S:
            raise ValueError(f"a trim keeps at least {MIN_TRIM_S} s")
        c["trim"] = [s, min(e, round(dur, 3))]
    _save(p, clips)
    return c


def _write_trimmed(src: Path, dst: Path, trim: list[float]) -> None:
    a = read_16k_mono(src)
    s, e = round(trim[0] * SR), round(trim[1] * SR)
    sf.write(str(dst), a[s:e], SR, subtype="PCM_16", format="WAV")


def _meta(wav: Path) -> dict:
    side = wav.with_suffix(".json")
    if side.exists():
        try:
            meta = json.loads(side.read_text())
            return meta if isinstance(meta, dict) else {}
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _kind(meta: dict, rel: Path) -> str:
    """What the device saved the clip as: the sidecar's "kind", else the <device>/<kind>/ folder it
    is in; "" when neither says."""
    k = str(meta.get("kind") or "")
    if k in KINDS:
        return k
    return next((d for d in reversed(rel.parts[:-1]) if d in KINDS), "")


@_serial
def import_folder(
    p: Project,
    folder: str | Path,
    model_prefix: str = "",
    since: str = "",
    limit: int = 0,
) -> dict:
    """Copy new clips in; returns {"added", "known", "skipped", "unreadable", "left", "ids", "takes"}.
    Takes recorded on a device (kind "take") go into the word's recordings instead (takes.py), whatever
    their time; "takes" counts them.

    With `model_prefix`, only clips whose sidecar "model" starts with it (the word's model on the
    devices: a puller folder holds every word's fires; slot numbers move, the model name doesn't);
    clips without a sidecar are skipped then. With `since` (ISO time), only clips from then on. With
    `limit`, at most that many new clips, oldest first ("left" counts the rest for the next run).
    A WAV that can't be read or converted is left out and counted in "unreadable"; it is tried
    again next time (it may still have been being written)."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError(f"not a folder: {root}")
    clips = load(p)
    by_id = {c["id"]: c for c in clips}
    known = set(by_id) | deleted(p)
    took = takes.done(p)
    new, skipped, new_takes = [], 0, []
    for wav in sorted(root.rglob("*.wav")):
        rel = wav.relative_to(root)
        meta = _meta(wav)
        if meta.get("kind") == AMBIENT or AMBIENT in rel.parts[:-1]:  # minutes of room audio
            continue  # never a clip, and not "skipped" either (it has no model)
        if model_prefix and not takes.word(meta).startswith(model_prefix):
            skipped += 1
            continue
        device = re.sub(
            r"[^A-Za-z0-9_.-]",
            "_",
            str(meta.get("device") or (rel.parts[0] if len(rel.parts) > 1 else root.name)),
        )
        # never the inbox itself, the folder above it, or an absolute id (importing "." or "/"
        # gives an empty name); ".x" stays as 0.4.11 had it
        old_id = f"{device}/{wav.name}"  # the id an older wakesmith gave it
        if device in ("", ".", ".."):
            device = "_" * max(1, len(device))
        cid = f"{device}/{wav.name}"
        if takes.is_take(meta, rel):  # recorded on the device as the phrase: into recordings
            if cid not in took and old_id not in took:
                new_takes.append((takes.take_time(wav, meta), cid, device, wav, meta))
            continue
        if cid in known or old_id in known:  # in already, perhaps under its old id
            c = by_id.get(cid) or by_id.get(old_id)
            if c is not None and ("kind" not in c or not c.get("file")):
                c.setdefault("kind", _kind(meta, rel))
                c["file"] = c.get("file") or str(wav.resolve())
            continue
        at = meta.get("at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wav.stat().st_mtime))
        if since and str(at) < since:
            skipped += 1
            continue
        known.add(cid)
        new.append((str(at), cid, device, wav, meta))
    new.sort(key=lambda x: x[0])
    added, unreadable, left = [], 0, 0
    for k, (at, cid, device, wav, meta) in enumerate(new):
        if limit and len(added) >= limit:  # the limit counts clips that came in, not broken ones
            left = len(new) - k
            break
        dst = _inbox(p) / device / wav.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            copy_as_16k_mono(wav, dst)  # a 44.1 kHz or stereo recorder's clips come in converted
        except (RuntimeError, ValueError, OSError):  # a broken or odd WAV: the rest still come in
            dst.unlink(missing_ok=True)  # e.g. half copied when the disk filled
            unreadable += 1
            continue
        added.append(cid)
        clips.append(
            {
                "id": cid,
                "device": device,
                "at": at,
                "model": meta.get("model", ""),
                "score": meta.get("score"),
                "kind": _kind(meta, wav.relative_to(root)),
                "file": str(wav.resolve()),
                "text": None,
                "suggestion": None,
                "label": None,
            }
        )
    clips.sort(key=lambda c: c["at"])
    _save(p, clips)
    new_takes.sort(key=lambda x: (x[0], x[1]))
    took_n, bad_takes, refused = takes.add(
        p, [(cid, dev, wav, meta) for _, cid, dev, wav, meta in new_takes]
    )
    return {
        "takes": took_n,
        "takes_refused": refused,
        "added": len(added),
        "known": len(clips) - len(added),
        "skipped": skipped,
        "unreadable": unreadable + bad_takes,
        "left": left,
        "ids": added,
    }


def _addressable(cid: str) -> bool:
    """A clip id file() takes: <device>/<name>.wav (an older wakesmith made "/x.wav" from an empty
    device name; those clips stay listed and can be deleted, but have no file to reach)."""
    return _inside(cid) and cid.endswith(".wav")


def _legacy(cid: str) -> bool:
    """An id an older wakesmith made from an empty device name: "/<name>.wav", no file to reach."""
    name = cid[1:]
    return cid.startswith("/") and name.endswith(".wav") and len(name) > 4 and "/" not in name


def file(p: Project, cid: str) -> Path:
    """The clip's wav in the inbox: ids are <device>/<name>.wav (one folder level, no "..")."""
    if not _addressable(cid):
        raise ValueError("bad clip id")
    device, name = cid.split("/", 1)
    f = (_inbox(p) / device / name).resolve()
    if _inbox(p).resolve() not in f.parents:
        raise ValueError("bad clip id")
    return f


# -- transcripts and suggestions ------------------------------------------------------------------
_WORD = re.compile(r"[a-zäöüß']+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def suggest(phrase: str | list[str], text: str) -> str:
    """ "wake" if the transcript says the phrase (its words in order; any of its forms, see
    Project.heard_forms), "not_wake" if it has none of their words, else "unclear" (e.g. one "hey" of
    "hey jarvis")."""
    forms = [_words(f) for f in ([phrase] if isinstance(phrase, str) else phrase)]
    got = _words(text)
    for want in forms:
        if want and any(got[i : i + len(want)] == want for i in range(len(got) - len(want) + 1)):
            return "wake"
    return "unclear" if {w for want in forms for w in want} & set(got) else "not_wake"


class _Whisper:
    """Whisper turbo through faster-whisper (CPU/CUDA, Home Assistant's engine) or transformers (any torch
    device, e.g. an Intel GPU)."""

    def __init__(self, device: str, model: str = "turbo", language: str = "en"):
        self.device, self.language = device, language
        if device.split(":")[0] in ("cpu", "cuda"):
            try:
                from faster_whisper import WhisperModel

                kind = "cuda" if device.startswith("cuda") else "cpu"
                self.fw = WhisperModel(
                    model, device=kind, compute_type="int8" if kind == "cpu" else "float16"
                )
                return
            except ImportError:
                pass
        self.fw = None
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError:
            raise RuntimeError(
                "transcribing needs Whisper, which comes with wakesmith: reinstall it, "
                "or install faster-whisper"
            ) from None
        name = "openai/whisper-large-v3-turbo"
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.torch, self.dtype = torch, dtype
        self.proc = WhisperProcessor.from_pretrained(name)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype)
            .to(device)
            .eval()
        )

    def __call__(self, paths: list[Path]) -> list[str]:
        import soundfile as sf

        if self.fw is not None:
            out = []
            for f in paths:
                segs, _ = self.fw.transcribe(
                    str(f), language=self.language, beam_size=5, condition_on_previous_text=False
                )
                out.append(" ".join(s.text.strip() for s in segs))
            return out
        audio = [sf.read(str(f), dtype="float32")[0] for f in paths]
        feats = self.proc(audio, sampling_rate=16000, return_tensors="pt").input_features
        with self.torch.inference_mode():
            ids = self.model.generate(
                feats.to(self.device, self.dtype),
                language=self.language,
                task="transcribe",
                num_beams=5,
                do_sample=False,
            )
        return [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]

    def heard_phrase(self, paths: list[Path], forms: list[str]) -> list[float]:
        """How sure Whisper is that each clip starts with the phrase: the log probability of its words
        as the first words of the transcript (best of its forms, written "Hey Jarvis" and "Hey, Jarvis"),
        0 is certain. Listens to the sound itself, so it can tell a call Whisper wrote down as "Yeah."
        from talk that really was "yeah". Runs through transformers (faster-whisper can't score a given
        text); with faster-whisper loaded, the transformers model is loaded once beside it."""
        import soundfile as sf

        if self.fw is not None and not hasattr(self, "model"):
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            name = "openai/whisper-large-v3-turbo"
            dev = self.device if self.device.startswith("cuda") else "cpu"  # the card picked
            self.torch = torch
            self.dtype = torch.float16 if dev.startswith("cuda") else torch.float32
            self.proc = WhisperProcessor.from_pretrained(name)
            self.model = (
                WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=self.dtype)
                .to(dev)
                .eval()
            )
            self.device = dev
        tok = self.proc.tokenizer
        start = tok.convert_tokens_to_ids(
            ["<|startoftranscript|>", f"<|{self.language}|>", "<|transcribe|>", "<|notimestamps|>"]
        )
        wanted = []
        for f in forms:
            w = [x.capitalize() for x in _words(f)]
            if w:
                wanted.append(" " + " ".join(w))
                if len(w) > 1:
                    wanted.append(" " + w[0] + ", " + " ".join(w[1:]))
        wanted = [tok.encode(t, add_special_tokens=False) for t in dict.fromkeys(wanted)]
        out = []
        for f in paths:
            audio = sf.read(str(f), dtype="float32")[0]
            if audio.ndim > 1:
                audio = audio.mean(1)
            feats = self.proc(audio, sampling_rate=16000, return_tensors="pt").input_features
            best, scored = -math.inf, False
            with self.torch.inference_mode():
                enc = self.model.model.encoder(feats.to(self.device, self.dtype)).last_hidden_state
                for t in wanted:
                    ids = self.torch.tensor([start + t], device=self.device)
                    lp = self.model(encoder_outputs=(enc,), decoder_input_ids=ids).logits[0]
                    lp = lp.float().log_softmax(-1)
                    v = float(sum(lp[len(start) - 1 + j, t[j]] for j in range(len(t))))
                    scored = True
                    if math.isnan(v):  # max() would drop it
                        best = v
                        break
                    best = max(best, v)
            # nothing to listen for: None (no suggestion, not a sure "no"); NaN: nan (tried again);
            # -inf (certainly not the phrase): a finite floor, so the index stays valid JSON
            out.append(
                None if not scored else math.nan if math.isnan(best) else round(max(best, -1e6), 2)
            )
        return out


# Whisper listening (heard_phrase) on "unclear" clips: above SOUNDS_WAKE it suggests "the phrase", below
# SOUNDS_NOT "not the phrase", in between it leaves the clip to a person. Set on a two-word phrase's
# clips a person had labeled: 98-99% agreed with the person, about 60% of unclear clips got a suggestion
# (919 older clips, then 197 newer ones labeled after the suggestions were made).
SOUNDS_WAKE = -5.0
SOUNDS_NOT = -20.0


def sounds_like(heard: float | None) -> str | None:
    if heard is None:
        return None
    return "wake" if heard > SOUNDS_WAKE else "not_wake" if heard < SOUNDS_NOT else None


def _to_listen(p: Project, c: dict, ids=None) -> bool:
    """An unlabeled "unclear" clip not listened to yet whose file is there (in `ids`, when given)."""
    return (
        c["label"] is None
        and c.get("suggestion") == "unclear"
        and "heard" not in c
        and (ids is None or c["id"] in ids)
        and reachable(p, c["id"])
    )


def reachable(p: Project, cid: str) -> bool:
    """The clip's wav is in the inbox (not removed by hand, not an id file() refuses)."""
    try:
        return _addressable(cid) and file(p, cid).is_file()
    except (ValueError, OSError):
        return False


def listen(p: Project, whisper, progress=None, batch: int = 8, ids=None) -> int:
    """Whisper listens again to the unlabeled "unclear" clips not listened to yet (heard_phrase; only
    those in `ids`, when given), and keeps the result as "heard" in each clip's entry: the Listen list
    and Quick check show it as a suggestion a person accepts with one key. Never a label by itself. A
    clip it can't read (damaged) keeps "heard": None, so it isn't tried again; if Whisper itself fails
    (can't load, out of memory) the run stops and the clips stay to listen to. A
    whisper without heard_phrase (a stand-in) does nothing."""
    if not hasattr(whisper, "heard_phrase"):
        return 0
    todo = [c for c in load(p) if _to_listen(p, c, ids)]
    bad = [c for c in todo if not _readable(file(p, c["id"]))]
    if bad:  # damaged: kept as listened to (None), so not tried again
        _merge_heard(p, {c["id"]: None for c in bad})
    todo = [c for c in todo if c not in bad]
    retried = 0  # NaN scores left to try again: not counted as listened to
    for i in range(0, len(todo), batch):
        group = todo[i : i + batch]
        # a failure here (Whisper can't load, out of memory) stops the run; the clips stay to listen to
        try:
            got = whisper.heard_phrase([file(p, c["id"]) for c in group], p.heard_forms)
        except Exception as e:
            e.listened = i + len(bad) - retried  # what was kept before it failed
            raise
        # a NaN score (a numeric glitch) is tried again, at most NAN_TRIES times, then kept as None
        retried += _merge_heard(p, dict(zip((c["id"] for c in group), got, strict=True)))
        if progress:
            progress(min(i + batch, len(todo)), len(todo))
    return len(todo) + len(bad) - retried


def _readable(f: Path) -> bool:
    import soundfile as sf

    try:
        sf.info(str(f))
        return True
    except (OSError, RuntimeError):  # soundfile's errors are RuntimeErrors
        return False


NAN_TRIES = 3  # NaN scores in a row before a clip is kept as listened to (None)


@_serial
def _merge_heard(p: Project, heard: dict[str, float | None]) -> int:
    """Keep what Whisper heard; returns how many clips are left to listen to again (NaN retries)."""
    clips = load(p)
    pending = 0
    for c in clips:
        if c["id"] not in heard:
            continue
        h = heard[c["id"]]
        if h is not None and math.isnan(h):
            c["nan_tries"] = c.get("nan_tries", 0) + 1
            if c["nan_tries"] < NAN_TRIES:
                pending += 1
                continue
            h = None
        elif h is not None:  # +-inf would make the index invalid JSON (the page couldn't load it)
            h = round(max(min(h, 0.0), -1e6), 2)
        c["heard"] = h
        c.pop("nan_tries", None)
    _save(p, clips)
    return pending


def transcribe(
    p: Project, device: str = "cpu", progress=None, batch: int = 8, ids=None, whisper=None
) -> dict:
    """Whisper on the clips not transcribed yet (only those in `ids`, when given), then it listens again
    to the unclear ones (listen(), the same `ids`). Listening again only adds suggestions, so when it
    fails (Whisper can't load or runs out of memory) the result says why ("listen_error") instead of
    failing the sync; those clips are listened to next time."""
    clips = load(p)
    todo = [
        c
        for c in clips
        if c["text"] is None and (ids is None or c["id"] in ids) and reachable(p, c["id"])
    ]
    unheard = any(_to_listen(p, c, ids) for c in clips)
    if not todo and not unheard:
        return {"transcribed": 0}
    if not todo:
        try:
            w = whisper or _Whisper(device, language=p.language)
        except (RuntimeError, OSError, ImportError) as e:
            return {"transcribed": 0, "listened": 0, "listen_error": str(e)[:300]}
        return {"transcribed": 0, **_listen_again(p, w, ids)}
    w = whisper or _Whisper(device, language=p.language)
    for i in range(0, len(todo), batch):
        group = todo[i : i + batch]
        heard = {
            c["id"]: text
            for c, text in zip(group, w([file(p, c["id"]) for c in group]), strict=True)
        }
        _merge_text(p, heard)  # progress survives a stop
        if progress:
            progress(min(i + batch, len(todo)), len(todo))
    return {"transcribed": len(todo), **_listen_again(p, w, ids)}


def _listen_again(p: Project, w, ids) -> dict:
    try:
        return {"listened": listen(p, w, ids=ids)}
    except (RuntimeError, OSError, ImportError) as e:  # out of memory is a RuntimeError too
        return {"listened": getattr(e, "listened", 0), "listen_error": str(e)[:300]}


@_serial
def _merge_text(p: Project, heard: dict[str, str]) -> None:
    """Write transcripts into the index as it is now: labels set (or clips deleted) while Whisper ran
    stay as they are."""
    clips = load(p)
    for c in clips:
        if c["id"] in heard:
            c["text"] = heard[c["id"]]
            c["suggestion"] = suggest(p.heard_forms, c["text"])
            if c["suggestion"] == "not_wake" and fired(c, p.microwakeword.cutoff):
                # the model fired, Whisper heard none of the words: often a call it wrote down as
                # "Yeah." or "Okay." (most such clips people checked were calls), so not labeled by
                # itself: Whisper listens again (listen()), and a person decides unless it clearly isn't
                c["suggestion"] = "unclear"
    _save(p, clips)


FIRED_KINDS = (
    "wake",
    "gated",
    "mistake",
)  # the model reached the cutoff (gated: the speech gate held it)
NOT_FIRED_KINDS = ("nearmiss", "noise")


def fired(c: dict, cutoff: float) -> bool:
    """Whether the model fired on the clip: as the device saved it (a wake, a clip its speech gate held
    back, a wake saved as a mistake; not a near miss or noise, whatever its score: the device fires on
    the averaged score), else its score against the cutoff it was saved at (the "-cX.XX" in its name)
    or the word's."""
    kind = c.get("kind")
    if kind in FIRED_KINDS:
        return True
    if kind in NOT_FIRED_KINDS:
        return False
    m = _CUT.search(c["id"])
    return (c.get("score") or 0) >= (float(m.group(1)) if m else cutoff)


# -- labels and the round ------------------------------------------------------------------------
@_serial
def label(p: Project, labels: dict[str, str | None]) -> int:
    """Set labels by clip id ("wake", "not_wake", "skip", or None to clear)."""
    clips = load(p)
    n = 0
    for c in clips:
        if c["id"] in labels:
            v = labels[c["id"]]
            if v is not None and v not in LABELS:
                raise ValueError(f"label must be one of {LABELS}")
            c["label"] = v
            c.pop("auto", None)  # a person's label now
            c["person"] = True  # cleared too: not labeled by itself again
            n += 1
    _save(p, clips)
    return n


SPEAKER_MAX = 40  # characters kept of a speaker's name


def speaker_order(p: Project) -> list[str]:
    """Clip ids to mark first in "Who's speaking", from devices/speaker_order.txt: one id per line, or a
    tab-separated table whose first column is the id (a header line starting "id" and lines starting
    "#" are skipped). A tool that tells voices apart can write it to get its most useful clips marked
    first; only the order is used, nothing else in the file is shown."""
    f = p.path("devices", "speaker_order.txt")
    try:
        lines = f.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    ids = [s.split("\t", 1)[0].strip() for s in lines]
    return list(dict.fromkeys(i for i in ids if i and not i.startswith("#") and i != "id"))


@_serial
def set_speakers(p: Project, speakers: dict[str, str | None]) -> int:
    """Who is speaking in each clip, by clip id: a name (or "someone else", "can't tell"), or None or ""
    to clear. Kept in the clip's index entry as "speaker" for tools that tell voices apart; training
    doesn't use it. Unknown ids are ignored. Returns how many clips changed."""
    clips = load(p)
    n = 0
    for c in clips:
        if c["id"] not in speakers:
            continue
        v = speakers[c["id"]]
        if v is not None and not isinstance(v, str):
            raise ValueError("speaker must be a name or null")
        v = " ".join((v or "").split())[:SPEAKER_MAX]
        if v:
            c["speaker"] = v
        else:
            c.pop("speaker", None)
        n += 1
    _save(p, clips)
    return n


@_serial
def accept_suggestions(p: Project, kinds: tuple[str, ...] | None = None) -> int:
    """Take the clear suggestions as labels where none is set yet. By default "not_wake" (Whisper heard
    none of the phrase's words), and "wake" (it heard the whole phrase) too when the word's
    devices.auto_label_phrase is on: a clip where it heard the phrase may still be the TV saying it, so
    otherwise that one waits for a person. A clip labeled "wake" this way is marked "auto", as is one
    labeled "not_wake" after Whisper listened again (the model fired on it)."""
    kinds = auto_kinds(p) if kinds is None else kinds
    clips = load(p)
    n = 0
    for c in clips:
        got = clear_label(c, p.heard_forms, kinds)
        if got:
            c["label"] = got
            if got == "wake" or c.get("suggestion") == "unclear":
                c["auto"] = True
            n += 1
    _save(p, clips)
    return n


def auto_kinds(p: Project) -> tuple[str, ...]:
    """The suggestions taken as labels by themselves for this word."""
    return ("not_wake", "wake") if p.devices.auto_label_phrase else ("not_wake",)


def clear_label(c: dict, forms: list[str], kinds: tuple[str, ...]) -> str | None:
    """The label accept_suggestions gives an unlabeled clip, or None when a person decides (also once
    a person cleared its label)."""
    if c["label"] is not None or c.get("person"):
        return None
    if c.get("suggestion") in kinds:
        return c["suggestion"]
    if (
        "not_wake" in kinds
        and c.get("suggestion") == "unclear"
        and sounds_like(c.get("heard")) == "not_wake"
        and suggest(forms, c.get("text") or "") == "not_wake"
    ):  # a fired clip with none of the words, and Whisper listening again clearly heard no call
        return "not_wake"
    return None


def newer_than(clips: list[dict], t: float) -> int:
    """Clips the devices saved after time t (seconds since the epoch), left-out ones not counted: what a
    new version made now would add over this one."""
    n = 0
    for c in clips:
        try:
            at = datetime.fromisoformat(c["at"].replace("Z", "+00:00")).timestamp()
        except (KeyError, ValueError, AttributeError):
            continue
        n += at > t and c.get("label") != "skip"
    return n


SAME_MOMENT = 3.0  # seconds: clips this close on different devices are one sound heard twice
_CUT = re.compile(r"-c(\d(?:\.\d+)?)(?:\.wav)?$")


def check_order(clips: list[dict], cutoff: float, p: Project | None = None) -> list[str]:
    """The clips a person needs to hear (see to_check), the most useful first:
    1. where Whisper and the model disagree: Whisper heard the phrase but the model only nearly fired
       (a call it almost missed), or the model fired but Whisper heard only part of the phrase;
    2. the rest Whisper heard (part of) the phrase in, then those not transcribed yet;
    3. last, one sound heard on another device too (within a few seconds): one listen to the first
       often settles the others.
    Within each: the score nearest the cutoff the clip was saved at first (where the model is least
    sure), then the newest."""

    def t(c):
        try:
            return datetime.fromisoformat(c["at"].replace("Z", "+00:00")).timestamp()
        except (KeyError, ValueError, AttributeError):
            return None

    todo = [c for c in clips if needs_person(c, p)]
    seen: list[tuple[float, str]] = []  # (time, device) of the clips already queued ahead
    ranked = []
    for c in sorted(todo, key=lambda c: -(c.get("score") or 0)):  # the clearest of a moment leads
        at, s = t(c), c.get("suggestion")
        dup = at is not None and any(
            abs(at - a) <= SAME_MOMENT and d != c.get("device") for a, d in seen
        )
        if at is not None:
            seen.append((at, c.get("device")))
        hit = fired(c, cutoff)
        if dup:
            tier = 3
        elif (s == "wake" and not hit) or (s == "unclear" and hit):
            tier = 0
        elif s in ("wake", "unclear") or c.get("person"):  # or one a person cleared
            tier = 1
        else:
            tier = 2
        m = _CUT.search(c["id"])
        cut = float(m.group(1)) if m else cutoff
        near = abs((c.get("score") if c.get("score") is not None else cut) - cut)
        ranked.append((tier, round(near, 2), -(at or 0), c["id"]))
    return [r[-1] for r in sorted(ranked)]


def needs_person(c: dict, p: Project | None = None) -> bool:
    """A clip only a person can label: unlabeled and not a clear "not the phrase" (those are labeled by
    themselves on sync): unclear, not transcribed yet, or where Whisper heard the phrase. With the word
    (p), also not one its sync labels by itself (clear_label: a fired clip Whisper, listening again,
    clearly heard no call in; with auto_label_phrase, the clear calls). Once a person cleared a clip's
    label, it waits for them whatever Whisper suggested."""
    if c["label"] is not None:
        return False
    if c.get("person"):
        return True
    if c.get("suggestion") == "not_wake":
        return False
    return p is None or clear_label(c, p.heard_forms, auto_kinds(p)) is None


def to_check(clips: list[dict], p: Project | None = None) -> int:
    """How many clips only a person can label (needs_person)."""
    return sum(needs_person(c, p) for c in clips)


def summary(p: Project, holdout_from: str | None = None) -> dict:
    clips = load(p)
    out = {
        "total": len(clips),
        "transcribed": sum(c["text"] is not None for c in clips),
        "labels": {k: sum(c["label"] == k for c in clips) for k in LABELS},
        "unlabelled": sum(c["label"] is None for c in clips),
        "unclear": sum(c["label"] is None and c.get("suggestion") == "unclear" for c in clips),
        "to_check": to_check(clips, p),
        # transcribed, unclear, not listened to again yet (e.g. from before 0.4.15): Transcribe does it
        "to_listen": sum(_to_listen(p, c) for c in clips),
        # not transcribed yet and the file there (one removed by hand can't be)
        "to_transcribe": sum(c["text"] is None and reachable(p, c["id"]) for c in clips),
        "first": clips[0]["at"] if clips else None,
        "last": clips[-1]["at"] if clips else None,
    }
    inbox = _inbox(p)
    gone = {  # labeled, but the file was removed: Use the labeled clips leaves them out
        c["id"]
        for c in clips
        if c["label"] in ("wake", "not_wake") and not (inbox / c["id"]).is_file()
    }
    if gone:
        out["missing"] = len(gone)
        out["missing_by"] = {
            k: sum(c["label"] == k and c["id"] in gone for c in clips) for k in ("wake", "not_wake")
        }
    if holdout_from:
        roles = takes.take_roles(p)  # as apply will hold them out
        both = {
            c["id"]
            for c in clips
            if c["label"] in ("wake", "not_wake")
            and c["id"] not in gone
            and takes.near_take(roles, c["device"], c["at"]) == takes.BOTH
        }
        if both:  # left out of both: by a training take and a test take
            out["between"] = {
                k: sum(c["label"] == k and c["id"] in both for c in clips)
                for k in ("wake", "not_wake")
            }
        out["heldout"] = {
            k: sum(
                c["label"] == k
                and takes.held_out_clip(roles, c["device"], c["at"], holdout_from)
                and c["id"] not in gone
                for c in clips
            )
            for k in ("wake", "not_wake")
        }
    return out


def applied_holdout(p: Project) -> str | None:
    """The holdout_from the device clips were last applied with (devices/round.json), or None."""
    try:
        h = json.loads(p.path("devices", "round.json").read_text()).get("holdout_from")
    except (OSError, ValueError, AttributeError):
        return None
    return h if isinstance(h, str) and h else None


@_serial
def refresh_takes(p: Project, dry_run: bool = False) -> bool:
    """Re-check the device clips already in use (devices/pos and neg) against the device takes as they
    are now, with the time they were applied with: a clip near a take follows it, one between a
    training take and a test take is left out. No clip comes in that wasn't applied (Use the labeled
    clips does that). True when anything changed (or, with dry_run, would)."""
    holdout_from = applied_holdout(p)
    if not holdout_from:
        return False
    roles = takes.take_roles(p)
    changed, counts = False, {}
    for sub in ("pos", "neg"):
        d = p.path("devices", sub)
        try:
            with open(d / "labels.csv", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                fields = list(reader.fieldnames or [])
            old = {
                x.strip()
                for x in (d / "HELDOUT.txt").read_text(encoding="utf-8").splitlines()
                if x.strip() and not x.startswith("#")
            }
        except (OSError, ValueError, csv.Error):
            continue
        # only rows apply could have written (one folder level, no "..", a time); others stay as they are
        ok = lambda r: _inside(r.get("file") or "") and bool(r.get("at"))
        dev = lambda r: r.get("device") or r["file"].split("/", 1)[0]
        both = [r for r in rows if ok(r) and takes.near_take(roles, dev(r), r["at"]) == takes.BOTH]
        keep = [r for r in rows if r not in both]
        held = [
            r["file"]
            for r in keep
            if (r.get("file") in old and not ok(r))
            or (ok(r) and takes.held_out_clip(roles, dev(r), r["at"], holdout_from))
        ]
        if not both and set(held) == old:
            continue
        changed = True
        if dry_run:
            continue
        tmp = d / "labels.csv.part"  # replaced whole: a reader never sees half of it
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
        os.replace(tmp, d / "labels.csv")
        _write_heldout(d, holdout_from, held)
        for r in both:  # its link or trimmed copy (checked by ok(): inside this folder)
            (d / r["file"]).unlink(missing_ok=True)
        counts[sub] = {
            "train": len(keep) - len(held),
            "heldout": len(held),
            "between_takes": len(both),
        }
    if changed and not dry_run:  # the features built before this hold the old split (pipeline.run)
        meta = p.path("devices", "round.json")
        try:
            info = json.loads(meta.read_text())
        except (OSError, ValueError):
            info = None
        if not isinstance(info, dict):  # gone or not what apply wrote
            info = {"holdout_from": holdout_from}
        if not isinstance(info.get("stats"), dict):
            info["stats"] = {}
        info["stats"].update(counts)
        tmp = meta.with_suffix(".part")
        tmp.write_text(json.dumps(info))
        os.replace(tmp, meta)
    return changed


def split_fingerprint(p: Project) -> str:
    """A fingerprint of the device clips in use and which are held out (devices/pos and neg): the
    the recordings (real) stage records it, so a later run can tell when it changed."""
    import hashlib

    h = hashlib.sha256()
    for sub in ("pos", "neg"):
        for name in ("labels.csv", "HELDOUT.txt"):
            f = p.path("devices", sub, name)
            h.update(f"{sub}/{name}\0".encode())
            h.update(f.read_bytes() if f.is_file() else b"-")
    return h.hexdigest()[:16]


def _write_heldout(d: Path, holdout_from: str, held: list[str]) -> None:
    tmp = d / "HELDOUT.txt.part"  # replaced whole
    tmp.write_text(
        f"# device clips at or after {holdout_from}, and any saved within a minute of a held-out"
        f" device take (rounds.apply)\n" + "".join(f"{h}\n" for h in held),
        encoding="utf-8",
    )
    os.replace(tmp, d / "HELDOUT.txt")


@_serial
def apply(p: Project, holdout_from: str) -> dict:
    """Write devices/pos and devices/neg (labels.csv, HELDOUT.txt) from the labeled clips. Clips at or
    after `holdout_from` (an ISO time, e.g. "2026-10-23T18:00") are held out, except that a clip saved
    within a minute of a device take follows that take's train/test (takes.held_out_clip: it may be the
    same call, which mustn't be trained on in one and tested in the other)."""
    clips = load(p)
    roles = takes.take_roles(p)
    stats = {}
    for sub, want in (("pos", "wake"), ("neg", "not_wake")):
        d = p.path("devices", sub)
        shutil.rmtree(d, ignore_errors=True)
        chosen = [c for c in clips if c["label"] == want]
        if not chosen:
            continue
        d.mkdir(parents=True)
        rows, held, missing, between = [], [], 0, 0
        for c in chosen:
            rel = c["id"]
            if not _inside(rel):  # an id an older wakesmith made from an empty device name
                missing += 1
                continue
            src = file(p, c["id"])
            if not src.is_file():  # gone from the inbox (removed by hand): left out, not a crash
                missing += 1
                continue
            if takes.near_take(roles, c["device"], c["at"]) == takes.BOTH:
                between += 1  # by a training take and a test take: trained or tested, it may leak
                continue
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            if c.get("trim"):  # a trimmed copy; the clip's own file stays whole
                _write_trimmed(src, d / rel, c["trim"])
            else:
                (d / rel).symlink_to(src)
            rows.append(c)
            # held out from the day chosen; a clip saved around a device take follows the take
            if takes.held_out_clip(roles, c["device"], c["at"], holdout_from):
                held.append(rel)
        with open(d / "labels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "device", "at", "model", "score", "said"])
            for c in rows:
                w.writerow([c["id"], c["device"], c["at"], c["model"], c["score"], c["text"] or ""])
        _write_heldout(d, holdout_from, held)
        stats[sub] = {"train": len(rows) - len(held), "heldout": len(held)}
        if missing:
            stats[sub]["missing"] = missing
        if between:
            stats[sub]["between_takes"] = between
    meta = p.path("devices", "round.json")
    meta.write_text(
        json.dumps({"holdout_from": holdout_from, "applied": time.time(), "stats": stats})
    )
    return stats
