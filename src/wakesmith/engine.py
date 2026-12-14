"""Score microWakeWord models with a device's own wake engine, run as a separate program.

wakesmith's own scorer (evaluate.py) rebuilds the device's front end in Python (devicefront.py, bit-exact
features), but the steps after the features are its own. A device engine binary runs the real code:
front end, model, smoothing and the 3 s of room sound it hears before a clip (prime). Use it as the
final check before a model goes to devices; it is slower, so wakesmith's scorer stays the quick one.

The engine is a test binary driven by environment variables (a `vpwake` build):
  VPWAKE_HA     front end: "0" zserge, "1" exact (TFLite Micro)
  VPWAKE_DIR    a folder with <id>.json (manifest) and the .tflite it names
  VPWAKE_ID     the model id (<id>.json)
  VPWAKE_LIST   name TAB path-to-16kHz-mono-16-bit-WAV per line
  VPWAKE_OUT    scores.tsv to write: name TAB peak TAB ... ("error" and a reason instead of a peak)
  VPWAKE_TRACE  a folder for per-clip probability traces
  VPWAKE_PRIME  seconds of lead-in before each clip
  VPWAKE_CUTOFF the cutoff for its "fired" column (peaks don't depend on it)
Its path comes from --engine or WAKESMITH_DEVICE_ENGINE; wakesmith ships no engine.

A model's front-end tag (export.FRONTEND_METADATA) overrides the engine's front-end setting, so each
model is scored from a copy with the tag removed: the front end asked for is the one used.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

FRONTS = {"zserge": "0", "exact": "1"}
PRIME_S = 3.0
TIMEOUT_S = 300  # plus 1 s per clip: a hung engine stops the run instead of blocking it
ENV = "WAKESMITH_DEVICE_ENGINE"


def engine_path(given: Path | str | None = None) -> Path:
    """The engine binary: the given path, else WAKESMITH_DEVICE_ENGINE."""
    raw = given or os.environ.get(ENV, "")
    if not raw:
        raise ValueError(f"no device engine: pass --engine or set {ENV}")
    path = Path(raw).expanduser()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"device engine {path} is not an executable file")
    return path


def untagged_copy(src: Path, dst: Path) -> None:
    """Copy a .tflite model without its front-end tag (other metadata kept)."""
    from tensorflow.lite.tools import flatbuffer_utils

    from .export import FRONTEND_METADATA

    model = flatbuffer_utils.read_model(str(src))
    keep = []
    for m in model.metadata or []:
        if m.name in (FRONTEND_METADATA, FRONTEND_METADATA.encode()):
            model.buffers[
                m.buffer
            ].data = None  # the tag's text goes too (the buffer stays, unused)
        else:
            keep.append(m)
    model.metadata = keep or None
    flatbuffer_utils.write_model(model, str(dst))


def model_dir(tflite: Path, into: Path, window: int = 5) -> str:
    """Write the engine's model folder (manifest + untagged model) into `into`; returns the model id."""
    into.mkdir(parents=True, exist_ok=True)
    mid = "m" + hashlib.sha256(tflite.read_bytes()).hexdigest()[:8]
    untagged_copy(tflite, into / f"{mid}.tflite")
    manifest = {
        "type": "micro",
        "wake_word": mid,
        "model": f"{mid}.tflite",
        "trained_languages": ["en"],
        "micro": {"sliding_window_size": window, "feature_step_size": 10},
    }
    (into / f"{mid}.json").write_text(json.dumps(manifest))
    return mid


def scale_wav(src: Path, dst: Path, gain_db: float) -> None:
    """src at gain_db, as 16 kHz mono 16-bit (rounded, clipped to int16)."""
    import soundfile as sf

    a, sr = sf.read(str(src), dtype="int16", always_2d=False)
    if sr != 16000 or a.ndim != 1:
        raise ValueError(f"{src}: {sr} Hz, {max(1, a.ndim)} ch; want 16 kHz mono")
    scaled = np.rint(a.astype(np.float64) * 10.0 ** (gain_db / 20.0))
    sf.write(str(dst), np.clip(scaled, -32768, 32767).astype(np.int16), 16000, subtype="PCM_16")


def check_wav(path: Path) -> None:
    """The engine reads 16 kHz mono 16-bit WAV: refuse anything else before it runs."""
    import soundfile as sf

    try:
        i = sf.info(str(path))
    except (OSError, RuntimeError) as e:  # soundfile's errors are RuntimeErrors
        raise ValueError(f"{path}: not a readable WAV ({e})") from None
    if i.format != "WAV" or i.samplerate != 16000 or i.channels != 1 or i.subtype != "PCM_16":
        raise ValueError(
            f"{path}: {i.format}, {i.samplerate} Hz, {i.channels} ch, {i.subtype}; "
            "want 16 kHz mono PCM_16 WAV"
        )


def read_scores(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1] == "error":
            raise RuntimeError(f"device engine error on {parts[0]}: {' '.join(parts[2:])}")
        try:
            out[parts[0]] = float(parts[1])
        except (IndexError, ValueError):
            raise RuntimeError(
                f"device engine output line {n} unreadable: {line[:200]!r}"
            ) from None
    return out


def score(
    engine: Path,
    tflite: Path,
    clips: Sequence[tuple[str, Path]],
    front: str = "zserge",
    gain_db: float = 0.0,
    prime: float = PRIME_S,
    work: Path | None = None,
) -> dict[str, float]:
    """Peak score of each (name, wav) clip, as the device engine reports it."""
    if front not in FRONTS:
        raise ValueError(f"front end {front!r} (want one of {', '.join(FRONTS)})")
    for _, path in clips:
        check_wav(Path(path))
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        t = Path(tmp)
        mid = model_dir(tflite, t / "model")
        if gain_db:
            (t / "wav").mkdir()
            entries = []
            for i, (name, path) in enumerate(clips):
                dst = t / "wav" / f"{i:06d}.wav"
                scale_wav(Path(path), dst, gain_db)
                entries.append((name, dst))
        else:
            entries = [(name, Path(path).resolve()) for name, path in clips]
        (t / "list.tsv").write_text("".join(f"{n}\t{p}\n" for n, p in entries), encoding="utf-8")
        env = dict(
            os.environ,
            VPWAKE_HA=FRONTS[front],
            VPWAKE_DIR=str(t / "model"),
            VPWAKE_ID=mid,
            VPWAKE_LIST=str(t / "list.tsv"),
            VPWAKE_OUT=str(t / "scores.tsv"),
            VPWAKE_TRACE=str(t / "trace"),
            VPWAKE_PRIME=f"{prime:g}",
            VPWAKE_CUTOFF="0.85",
        )
        try:
            res = subprocess.run(
                [str(engine), "-test.run", "TestVPWake"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=TIMEOUT_S + len(clips),
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"device engine still running after {TIMEOUT_S + len(clips)} s: stopped"
            ) from None
        if res.returncode != 0 or not (t / "scores.tsv").exists():
            detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
            raise RuntimeError(f"device engine failed: {detail[-2000:]}")
        scores = read_scores(t / "scores.tsv")
    missing = [n for n, _ in clips if n not in scores]
    if missing:
        raise RuntimeError(
            f"device engine gave no score for {len(missing)} clips, e.g. {missing[0]}"
        )
    return scores
