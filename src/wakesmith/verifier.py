"""Second-stage verifier: a small model that double-checks each wake the microWakeWord model fires on.

The wake word model listens all the time and has to be cheap, so it fires on some things that only sound
close (a TV, "hey, all right"). The verifier runs once per fire instead: it sees the 2.1 s of features
around the fire and says yes or no. On one house's devices, at the same calls answered, a verifier
in front of the wake word model let through about a quarter of the false wakes the model alone gave.

It is trained from the project's own training clips, augmented as for training, stretches of the
background audio, and the held-out real recordings for the test. Each goes through the front end the
device runs the wake word model on (zserge or TFLite Micro's, the project's microwakeword.frontend),
since that is what the verifier will be given; the stored training features are TFLite Micro's, so
they aren't used. The wake word model is run over each clip, and where it would fire (at a cutoff drawn
at random, so the verifier learns fires of every strength) the window around that moment becomes an
example, labeled by the set the clip came from.

A verifier fits the one wake word model it was trained with: retrain the wake word model, and train its
verifier again. The manifest records that model's sha256, so a device can refuse a mismatched pair.

What the device does (the contract of the exported file):
  - it keeps the last frames of int8 features, the same features the wake word model reads;
  - when the wake word model fires at feature frame N, it waits for frames up to N + AFTER_FRAMES, takes
    the last WINDOW_FRAMES of them (oldest first), appends PAD_FRAMES rows of zeros, and runs the
    verifier: input int8 [1, WINDOW_FRAMES + PAD_FRAMES, 1, 40], output uint8 [1, 1];
  - the wake goes ahead when the output is at least THRESHOLD_Q (128 = probability 0.5); on any error,
    or no answer in time, it goes ahead anyway (fail open).

<project>/verifier/
  windows.npz        the training and test windows (while training only)
  verifier.pt        the trained model (PyTorch)
  verifier.tflite    the device file (int8)
  verifier.json      the manifest
  report.json        how it did on the held-out recordings

Exporting the project copies a verifier that fits the exported wake word model next to it
(<name>.verifier.tflite and .json, the manifest naming the exported file's sha256); one built for an
older model is left out, and the page says it needs training again.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .project import Project

WINDOW_FRAMES = 210  # 2.1 s the verifier sees
AFTER_FRAMES = 10  # of them after the fire frame (0.1 s)
STORE_FRAMES = 230  # stored per example: up to 0.2 s after the fire, for a random end in training
PAD_FRAMES = 33  # zero rows after the window (the device appends them)
THRESHOLD_Q = 128
CHANNELS = 40
SMOOTH = (
    5  # the wake word model's sliding window (probabilities averaged), as microWakeWord's manifest
)
WIDTH = 64
DILATIONS = (1, 2, 4, 8, 16)

# weights of the training examples by set: real recordings count most
REAL_WEIGHT = 3.0
MAX_PER_SET = 20000  # clips taken from one set at most
QUIET_DB = (-30.0, -6.0)  # the quieter copies: this much below the clip as recorded


def folder(p: Project) -> Path:
    return p.path("verifier")


def to_int8(raw: np.ndarray) -> np.ndarray:
    """The frontend's uint16 output (as stored in the feature shards) -> the int8 a device model reads."""
    r = raw.astype(np.int32)
    return np.clip((r * 256 + 333) // 666 - 128, -128, 127).astype(np.int8)


def smoothed(probs: np.ndarray) -> np.ndarray:
    """The wake word model's probabilities averaged over SMOOTH steps, as the device decides on them."""
    if len(probs) < SMOOTH:
        return np.zeros(0, np.float32)
    return np.convolve(probs, np.ones(SMOOTH) / SMOOTH, "valid").astype(np.float32)


def fire_frame(scores: np.ndarray, cutoff: float, first: int, stride: int) -> int | None:
    """The feature frame (exclusive end) at which the smoothed scores first reach `cutoff`, or None.
    Score i covers frames up to first + (i + SMOOTH - 1) * stride."""
    hit = np.flatnonzero(scores >= cutoff)
    if not len(hit):
        return None
    return first + (int(hit[0]) + SMOOTH - 1) * stride


def window(feats: np.ndarray, fire: int) -> np.ndarray:
    """STORE_FRAMES int8 rows ending 0.2 s after the fire frame. Before the example's start, its first row
    is repeated (sound the device heard before); after its end, its quietest row (the example ended)."""
    end = fire + (STORE_FRAMES - WINDOW_FRAMES)
    start = end - STORE_FRAMES
    body = feats[max(0, start) : min(len(feats), end)]
    head = np.repeat(feats[:1], max(0, -start), 0)
    quiet = feats[np.argmin(feats.astype(np.int32).sum(1))][None]
    tail = np.repeat(quiet, max(0, end - len(feats)), 0)
    return np.concatenate([head, body, tail])


def features(audio: np.ndarray, frontend: str) -> np.ndarray:
    """16 kHz audio (int16, or float in [-1, 1]) -> int8 features [frames, 40] from the start of the
    audio, with the front end the device runs the wake word model on."""
    if frontend == "zserge":
        from . import devicefront

        return devicefront.features(audio)
    from microwakeword.audio.audio_utils import generate_features_for_clip

    spec = generate_features_for_clip(audio, 10)  # TFLite Micro's frontend, as microWakeWord trains
    return to_int8(np.round(spec / 0.0390625))


def _as_int16(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.int16:
        return a
    return np.clip(np.round(np.asarray(a, np.float64) * 32768), -32768, 32767).astype(np.int16)


_W: dict = {}  # per child process: the wake word model, the augmentation, the background files


def _init(model_path: str, frontend: str, augment_args: tuple, background: list[str]) -> None:
    from microwakeword.inference import Model

    from . import mww

    mww._init_worker(*augment_args)  # the training augmentation, with the project's settings
    _W.update(
        model=Model(model_path),
        front=frontend,
        aug=mww._AUG,
        aug_clear=mww._AUG_CLEAR,
        clear=mww._CLEAR,
        background=background,
    )


def _from_audio(audio: np.ndarray, label: int, rng) -> tuple[np.ndarray, int, float] | None:
    """The window at the wake word model's fire in `audio` (or a random one for some quiet negatives).
    The audio's first second, three times over, goes first: the device was listening before."""
    m = _W["model"]
    a = _as_int16(audio)
    pre = np.tile(a[:16000], 3)[:48000]
    feats = features(np.concatenate([pre, a]), _W["front"])
    start = len(pre) // 160  # the first frame of the clip itself
    if len(feats) < m.input_feature_slices + SMOOTH * m.stride:
        return None
    probs = np.round(np.asarray(m.predict_spectrogram(feats), np.float32) * 255) / 255
    s = smoothed(probs)
    first = m.input_feature_slices
    # only fires inside the clip itself count (the repeated start is no new sound)
    keep = first + (np.arange(len(s)) + SMOOTH - 1) * m.stride > start
    s = np.where(keep, s, 0)
    peak = float(s.max()) if len(s) else 0.0
    if peak >= (0.2 if label else 0.1):
        f = fire_frame(s, min(float(rng.uniform(0.35, 0.85)), peak), first, m.stride)
    elif (
        not label and rng.random() < 0.3
    ):  # a stretch it doesn't fire on: the verifier sees those too
        lo = min(start + WINDOW_FRAMES // 2, len(feats))  # a short clip: from its end
        f = int(rng.integers(lo, len(feats) + 1))
    else:
        return None
    return window(feats, f), label, peak


def _clips(args) -> list[tuple[np.ndarray, int, float]]:
    """(window, label, peak) for clips (augmented as for training when `augment`)."""
    files, label, augment, gain_db, seed = args
    from . import mww

    rng = np.random.default_rng(seed)
    # the generated phrase clips get the "clear" augmentation when the project trains them so
    aug = _W["aug_clear"] if label and "synthetic" in _W["clear"] else _W["aug"]
    out = []
    for f in files:
        try:
            a = mww.read_16k_mono(f)
        except (OSError, RuntimeError, ValueError):  # an unreadable clip is left out
            continue
        if augment:
            a = aug.augment_clip(a)
        if gain_db:  # a quieter copy: a call from across the room
            a = np.asarray(a, np.float32) / (32768.0 if a.dtype == np.int16 else 1.0)
            a = a * 10 ** (float(rng.uniform(*gain_db)) / 20)
        r = _from_audio(a, label, rng)
        if r:
            out.append(r)
    return out


def _background(args) -> list[tuple[np.ndarray, int, float]]:
    """(window, 0, peak) for `n` random 4 s stretches of the background audio (noise, read speech)."""
    import soundfile as sf

    n, seed = args
    rng = np.random.default_rng(seed)
    out = []
    files = _W["background"]
    for _ in range(n):
        f = files[int(rng.integers(len(files)))]
        try:
            info = sf.info(f)
            want = int(4 * info.samplerate)
            if info.frames <= want:
                continue
            s0 = int(rng.integers(0, info.frames - want))
            a, sr = sf.read(f, start=s0, frames=want, dtype="float32", always_2d=True)
        except (OSError, RuntimeError, ValueError):  # an unreadable file: another stretch
            continue
        if sr != 16000:
            continue
        r = _from_audio(a[:, 0] * float(rng.uniform(0.3, 1.0)), 0, rng)
        if r:
            out.append(r)
    return out


def build_windows(
    p: Project,
    model_path: Path,
    frontend: str,
    workers: int = 8,
    log=print,
    max_per_set: int = MAX_PER_SET,
) -> dict:
    """Run the wake word model over the project's training clips (augmented as for training), stretches
    of the background audio, and the held-out real recordings (as they are), with the device's front end,
    and keep a window at each fire. Saved to verifier/windows.npz."""
    import random
    from concurrent.futures import ProcessPoolExecutor

    from . import assets, mww
    from .hardware import worker_start

    lo, hi = p.microwakeword.min_trailing_s, p.microwakeword.max_trailing_s
    bg_dirs = [str(assets.fetch(assets.ASSETS["musan-noise"]))]
    if p.microwakeword.speech_background and assets.ASSETS["fleurs-en-speech"].present():
        bg_dirs.append(str(assets.fetch(assets.ASSETS["fleurs-en-speech"])))
    rirs = mww.impulse_paths(p, str(assets.fetch(assets.ASSETS["mit-rirs"])))
    background = sorted(
        str(f) for d in bg_dirs for f in Path(d).rglob("*") if f.suffix.lower() in (".wav", ".flac")
    )
    from .real import RealData

    rng = random.Random(0)
    tasks, meta = [], []

    def add(files, label, augment, name, weight, test=False, cap=max_per_set, gain_db=None):
        files = list(dict.fromkeys(files))
        rng.shuffle(files)
        files = files[:cap]
        for i in range(0, len(files), 200):
            tasks.append((_clips, (files[i : i + 200], label, augment, gain_db, len(tasks))))
            meta.append((weight, test))
        log(f"verifier examples: {name}: {len(files)} clips")

    # the house's own recordings, whole (not cut to the phrase: the verifier needs what came before),
    # as they are and once more quieter; they count most
    real = RealData(p)
    held = {}
    for kind, label in (("wake", 1), ("not_wake", 0)):
        items, _ = real.training_items(kind) if real.of_kind(kind) else ([], [])
        files = [str(real.file(s, f)) for s, f in items]
        add(files, label, False, f"recordings ({kind})", REAL_WEIGHT)
        add(files, label, False, f"recordings ({kind}), quieter", REAL_WEIGHT, gain_db=QUIET_DB)
        held[label] = [str(real.file(s, f)) for s in real.of_kind(kind) for f in real.heldout(s)]
    n_real_pos = sum(1 for _ in real.training_items("wake")[0]) if real.of_kind("wake") else 0
    if not n_real_pos:
        if held.get(1):
            raise ValueError(
                "all your recordings of the phrase are held out for the test: a verifier needs some "
                "left for training (Real voices)"
            )
        raise ValueError(
            "a verifier needs recordings of the phrase from your own devices: label some under "
            "Real voices first (from generated speech alone it does more harm than good)"
        )
    # the generated clips, augmented as for training; positives at most a few times the house's own,
    # so the verifier doesn't learn the synthetic voices as "the phrase"
    synth_cap = min(max_per_set, max(2000, 3 * n_real_pos))
    for set_name, split, files, _, _ in mww.feature_jobs(p):
        # "partial" clips are only cut short when training reads them (mww._shard): whole, they are
        # the phrase, so they are left out here; the house's own recordings came in above
        if split == "training" and not set_name.startswith("real_") and set_name != "partial":
            truth = set_name == "positive"
            if truth:  # real clips mixed in (cut to the phrase) came in whole above
                files = [f for f in files if mww._SYNTH.fullmatch(Path(f).name)]
            add(files, int(truth), True, set_name, 1.0, cap=synth_cap if truth else max_per_set)
            if truth:  # and quieter: a call from across the room is what the wake word model misses
                add(files, 1, True, f"{set_name}, quieter", 1.0, cap=synth_cap, gain_db=QUIET_DB)
    add(held.get(1, []), 1, False, "held-out recordings of the phrase", REAL_WEIGHT, True)
    add(held.get(0, []), 0, False, "held-out recordings without it", REAL_WEIGHT, True)
    if background:
        n = max_per_set
        for i in range(0, n, 200):
            tasks.append((_background, (min(200, n - i), 10_000 + i)))
            meta.append((1.0, False))
        log(f"verifier examples: background: {n} stretches of {len(background)} files")
    from multiprocessing import get_context

    X, y, peak, w, test = [], [], [], [], []
    from . import ensemble

    combined = None
    if Path(model_path).resolve() == ensemble.model_path(p).resolve():
        combined = ensemble.info(p) or {}  # a combined model with no record: before 0.4.18
    gain, setting = mww.trained_gain(p, combined), mww.check_gain(p)
    if gain != setting:
        log(
            f"verifier: augmented at {gain[0]:g} to {gain[1]:g} dB, the range the wake word model "
            f"learned at (the project now says {setting[0]:g} to {setting[1]:g}: train again from "
            "Features to use it)"
        )
    augment = (
        bg_dirs,
        rirs,
        (lo, hi),
        p.microwakeword.positive_augmentation,
        p.real.augmentation,
        gain,
    )
    init = (str(model_path), frontend, augment, background)
    with ProcessPoolExecutor(workers, get_context(worker_start()), _init, init) as ex:
        futs = [ex.submit(fn, args) for fn, args in tasks]
        for (weight, is_test), fut in zip(meta, futs):
            for win, label, pk in fut.result():
                X.append(win)
                y.append(label)
                peak.append(pk)
                w.append(weight)
                test.append(is_test)
    train_y = [lab for lab, t in zip(y, test) if not t]
    if 1 not in train_y or 0 not in train_y:
        raise ValueError(
            "the wake word model fired on "
            + ("none of the phrase clips" if 1 not in train_y else "nothing but the phrase")
            + ": a verifier needs both to learn from"
        )
    folder(p).mkdir(parents=True, exist_ok=True)
    arrays = {
        "X": np.stack(X).astype(np.int8),
        "y": np.array(y, np.int8),
        "peak": np.array(peak, np.float32),
        "weight": np.array(w, np.float32),
        "test": np.array(test, bool),
        "model_sha256": np.array(sha256(model_path)),
        "frontend": np.array(frontend),
    }
    part = folder(p) / "windows.npz.part"
    with open(part, "wb") as fh:  # written whole or not at all: a stopped job leaves no broken file
        np.savez(fh, **arrays)
    part.replace(folder(p) / "windows.npz")
    t = arrays["test"]
    stats = {
        "train": int((~t).sum()),
        "train_phrase": int(arrays["y"][~t].sum()),
        "test": int(t.sum()),
        "test_phrase": int(arrays["y"][t].sum()),
    }
    log(f"verifier examples: {stats}")
    return stats


def device_crop(stored: np.ndarray) -> np.ndarray:
    """Stored windows [N, STORE_FRAMES, 40] -> what the device passes: WINDOW_FRAMES ending AFTER_FRAMES
    after the fire frame."""
    end = STORE_FRAMES - (STORE_FRAMES - WINDOW_FRAMES) + AFTER_FRAMES
    return stored[:, end - WINDOW_FRAMES : end]


def _write(path: Path, data: bytes | str) -> None:
    """Write whole or not at all: a stopped job leaves no half file that breaks the next export."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data if isinstance(data, bytes) else data.encode())
    part.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def net(width: int = WIDTH):
    """The verifier: dilated 1-D convolutions over time without padding (the device interpreter has no
    PAD), mean and max over time, one output. Input [B, T, 40] in int8 units."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.d = d
            self.c = nn.Conv1d(width, width, 3, dilation=d)
            self.b = nn.BatchNorm1d(width)

        def forward(self, x):
            return x[:, :, self.d : -self.d] + torch.relu(self.b(self.c(x)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(
                nn.Conv1d(CHANNELS, width, 5), nn.BatchNorm1d(width), nn.ReLU()
            )
            self.blocks = nn.Sequential(*[Block(d) for d in DILATIONS])
            self.out = nn.Linear(2 * width, 1)

        def forward(self, x):
            x = nn.functional.pad(x.float(), (0, 0, 0, PAD_FRAMES))  # the device's zero rows
            h = self.blocks(self.inp(x.transpose(1, 2) / 32.0))
            return self.out(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze(1)

    return Net()


def _device(want: str):
    import torch

    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def test_rejects(p_out: np.ndarray, y: np.ndarray, keep: float = 0.97) -> tuple[float, float]:
    """(share of negatives rejected, threshold) at the threshold that keeps `keep` of the positives."""
    pos = np.sort(p_out[y == 1])
    if not len(pos) or not (y == 0).any():
        return float("nan"), float("nan")
    thr = float(pos[int((1 - keep) * len(pos))])
    return float((p_out[y == 0] < thr).mean()), thr


def train(p: Project, epochs: int = 25, seed: int = 0, device: str = "auto", log=print) -> dict:
    """Train on verifier/windows.npz (the last epoch is kept: the held-out real recordings are too few to
    pick one). Saves verifier/verifier.pt and returns the held-out result."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    d = np.load(folder(p) / "windows.npz")
    t = d["test"]
    X = torch.from_numpy(d["X"][~t])
    Y = torch.from_numpy(d["y"][~t].astype(np.float32))
    W = torch.from_numpy(d["weight"][~t].copy())
    W[Y == 1] *= (W[Y == 0].sum() / W[Y == 1].sum()).item()  # both classes count the same
    dev = _device(device)
    model = net().to(dev)
    bs = 512
    steps = epochs * (len(Y) // bs + 1)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    extra = STORE_FRAMES - WINDOW_FRAMES

    def augment(x):
        b = x.shape[0]
        off = torch.randint(0, extra + 1, (b,))  # window end: 0 .. 0.2 s after the fire
        idx = (off[:, None] + torch.arange(WINDOW_FRAMES)[None]).to(x.device)
        x = torch.gather(x, 1, idx[:, :, None].expand(-1, -1, CHANNELS)).float()
        for _ in range(2):  # time and frequency masks
            ar = torch.arange(WINDOW_FRAMES, device=x.device)[None]
            t0 = torch.randint(0, WINDOW_FRAMES, (b, 1), device=x.device)
            tl = torch.randint(0, 16, (b, 1), device=x.device)
            x = x.masked_fill(((ar >= t0) & (ar < t0 + tl))[:, :, None], 0)
            ar = torch.arange(CHANNELS, device=x.device)[None]
            f0 = torch.randint(0, CHANNELS, (b, 1), device=x.device)
            fl = torch.randint(0, 5, (b, 1), device=x.device)
            x = x.masked_fill(((ar >= f0) & (ar < f0 + fl))[:, None, :], 0)
        return x

    log(
        f"verifier: training on {len(Y)} windows ({int(Y.sum())} of the phrase), {epochs} epochs, {dev}"
    )
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), bs):
            b = perm[i : i + bs]
            x, y, w = augment(X[b].to(dev)), Y[b].to(dev), W[b].to(dev)
            loss = (lossf(model(x), y) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        log(f"verifier: epoch {ep + 1}/{epochs} loss {loss.item():.4f} ({time.time() - t0:.0f} s)")
    model.eval()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state": state, "epochs": epochs, "seed": seed}, folder(p) / "verifier.pt")
    result = {"epochs": epochs, "seed": seed}
    if t.any():
        p_out = predict(model.cpu(), device_crop(d["X"][t]))
        yt = d["y"][t]
        rej, _ = test_rejects(p_out, yt)
        hard = (yt == 0) & (d["peak"][t] >= 0.5)
        result.update(
            test_phrase=int(yt.sum()),
            test_other=int((yt == 0).sum()),
            calls_kept_at_half=float((p_out[yt == 1] >= 0.5).mean()) if yt.any() else None,
            others_rejected_at_half=float((p_out[yt == 0] < 0.5).mean())
            if (yt == 0).any()
            else None,
            strong_others_rejected_at_half=float((p_out[hard] < 0.5).mean())
            if hard.any()
            else None,
            others_rejected_keeping_97=None if np.isnan(rej) else rej,  # NaN: no calls to keep
        )
        log(f"verifier: held-out recordings: {result}")
    return result


def predict(model, windows: np.ndarray) -> np.ndarray:
    """Probabilities for int8 windows [N, WINDOW_FRAMES, 40]."""
    import torch

    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(windows))
        return np.concatenate(
            [torch.sigmoid(model(x[i : i + 2048])).numpy() for i in range(0, len(x), 2048)]
        )


def load(path: Path):
    import torch

    model = net()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return model.eval()


def export(
    p: Project,
    model_path: Path,
    frontend: str,
    first_stage_cutoff: float | None = None,
    log=print,
    report: dict | None = None,
) -> list[Path]:
    """verifier.pt -> verifier.tflite (int8, the device contract above) + verifier.json. `report`
    (the held-out result) is written as report.json just before the manifest, which goes last: a
    manifest is never seen with another training's file or result."""
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    model = load(folder(p) / "verifier.pt")
    T = WINDOW_FRAMES + PAD_FRAMES

    def fold(conv, bn, scale=1.0):
        w = conv.weight.detach().numpy() * scale
        g = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
        b = (conv.bias.detach().numpy() - bn.running_mean.numpy()) * g + bn.bias.detach().numpy()
        return np.transpose(w * g[:, None, None], (2, 1, 0))[:, None, :, :], b  # [k, 1, in, out]

    sets = []

    def keep(layer, weights):
        sets.append((layer, weights))
        return layer

    x_in = tf.keras.Input((T, 1, CHANNELS), batch_size=1)  # time on the height axis
    x = keep(
        tf.keras.layers.Conv2D(WIDTH, (5, 1), activation="relu"), fold(*model.inp[:2], 1 / 32)
    )(x_in)
    for blk in model.blocks:
        d = blk.d
        y = keep(
            tf.keras.layers.Conv2D(WIDTH, (3, 1), dilation_rate=(d, 1), activation="relu"),
            fold(blk.c, blk.b),
        )(x)
        x = tf.keras.layers.Add()([x[:, d:-d], y])
    n = x.shape[1]
    h = tf.keras.layers.Concatenate(-1)(
        [tf.keras.layers.AveragePooling2D((n, 1))(x), tf.keras.layers.MaxPooling2D((n, 1))(x)]
    )
    h = tf.keras.layers.Reshape((2 * WIDTH,))(h)
    out = keep(
        tf.keras.layers.Dense(1, activation="sigmoid"),
        [model.out.weight.detach().numpy().T, model.out.bias.detach().numpy()],
    )(h)
    km = tf.keras.Model(x_in, out)
    for layer, weights in sets:
        layer.set_weights(weights)

    d = np.load(folder(p) / "windows.npz")
    cal = device_crop(d["X"])
    cal = cal[np.random.default_rng(0).permutation(len(cal))[:400]]

    def padded(w):
        return np.concatenate([w, np.zeros((PAD_FRAMES, CHANNELS), w.dtype)])

    def rep():
        edge = np.zeros((1, T, 1, CHANNELS), np.float32)
        edge.flat[0], edge.flat[1] = (
            -128,
            127,
        )  # the input spans int8 exactly: scale 1, zero point 0
        yield [edge]
        for w in cal:
            yield [padded(w)[None, :, None, :].astype(np.float32)]

    cv = tf.lite.TFLiteConverter.from_keras_model(km)
    cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = rep
    cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    cv.inference_input_type, cv.inference_output_type = tf.int8, tf.uint8
    blob = cv.convert()
    tfl = folder(p) / "verifier.tflite"
    js = folder(p) / "verifier.json"
    js.unlink(missing_ok=True)  # the new file must never be paired with the old manifest
    (folder(p) / "report.json").unlink(missing_ok=True)  # nor with the old result
    _write(tfl, blob)

    # without the default delegate, which would take ops over and hide them from the list below
    it = tf.lite.Interpreter(
        model_content=blob,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    ops = sorted({o["op_name"] for o in it._get_ops_details()})
    qs = []
    for w in cal[:200]:
        it.set_tensor(i_d["index"], padded(w)[None, :, None, :].astype(np.int8))
        it.invoke()
        qs.append(int(it.get_tensor(o_d["index"]).reshape(-1)[0]))
    pf = predict(model, cal[:200])
    agree = float(np.mean((np.array(qs) >= THRESHOLD_Q) == (pf >= 0.5)))
    manifest = {
        "type": "verifier",
        "version": 1,
        "model": tfl.name,
        "verifier_sha256": hashlib.sha256(blob).hexdigest(),
        "wake_model_sha256": sha256(model_path),
        "source_model_sha256": sha256(model_path),
        "frontend": frontend,
        "window_frames": WINDOW_FRAMES,
        "after_fire_frames": AFTER_FRAMES,
        "pad_frames": PAD_FRAMES,
        "input": [1, WINDOW_FRAMES + PAD_FRAMES, 1, CHANNELS],
        "threshold_q": THRESHOLD_Q,
        "first_stage_cutoff": first_stage_cutoff,
        "ops": ops,
    }
    if report is not None:
        report = {**report, "files": [tfl.name, js.name]}
        _write(folder(p) / "report.json", json.dumps(report, indent=2) + "\n")
    _write(js, json.dumps(manifest, indent=2) + "\n")
    log(
        f"verifier: {tfl} ({len(blob)} bytes), int8 agrees with the float model on {agree:.1%} of 200 windows"
    )
    return [tfl, js]


def make(
    p: Project,
    model_path: Path,
    frontend: str,
    epochs: int = 25,
    seed: int = 0,
    workers: int = 8,
    device: str = "auto",
    first_stage_cutoff: float | None = None,
    log=print,
) -> dict:
    """Windows, training, export, report. The windows are built anew each time (the recordings, their
    labels and the settings may have changed since) and removed afterwards (they can take a gigabyte)."""
    try:
        build_windows(p, model_path, frontend, workers, log)
        result = train(p, epochs, seed, device, log)
        files = export(p, model_path, frontend, first_stage_cutoff, log, report=result)
    finally:  # also after a failure: the next training builds its own
        (folder(p) / "windows.npz").unlink(missing_ok=True)
        (folder(p) / "windows.npz.part").unlink(missing_ok=True)
    result["files"] = [f.name for f in files]
    return result


def status(p: Project, current: Path | None, frontend: str | None = None) -> dict | None:
    """The built verifier, if any: its manifest and held-out result, and whether it fits `current`
    (the wake word model the project would export now)."""
    js, rep = folder(p) / "verifier.json", folder(p) / "report.json"
    tfl = folder(p) / "verifier.tflite"
    if not (js.is_file() and tfl.is_file()):
        return None
    try:
        m = json.loads(js.read_text())
        r = json.loads(rep.read_text()) if rep.is_file() else {}
    except (OSError, ValueError):
        return None
    if not isinstance(m, dict):
        return None
    r = r if isinstance(r, dict) else {}
    src = m.get("source_model_sha256") or m.get("wake_model_sha256")
    fits = bool(current and current.is_file() and src == sha256(current))
    fits = fits and (frontend is None or m.get("frontend") == frontend)

    def num(v):  # finite numbers only: the page shows them as they are
        if isinstance(v, bool):
            return None
        ok = isinstance(v, int) or (isinstance(v, float) and math.isfinite(v))
        return v if ok else None

    keys = ("calls_kept_at_half", "others_rejected_at_half", "test_phrase", "test_other")
    return {
        "bytes": tfl.stat().st_size,
        "built": tfl.stat().st_mtime,
        "frontend": m.get("frontend"),
        "first_stage_cutoff": num(m.get("first_stage_cutoff")),
        "fits": fits,
        **{k: num(r.get(k)) for k in keys},
    }


def export_to(
    p: Project, source: Path, wake_file: Path, out_dir: Path, frontend: str | None = None
) -> list[Path]:
    """Copy the verifier next to an exported wake word model `wake_file` (made from `source`), when it
    was built for `source`. The manifest names `wake_file`'s sha256, as a device checks it."""
    js, tfl = folder(p) / "verifier.json", folder(p) / "verifier.tflite"
    if not (js.is_file() and tfl.is_file()):
        return []
    try:
        m = json.loads(js.read_text())
    except (OSError, ValueError):  # unreadable: left out, as one that doesn't fit
        return []
    if not isinstance(m, dict):
        return []
    if (m.get("source_model_sha256") or m.get("wake_model_sha256")) != sha256(source):
        return []
    if frontend is not None and m.get("frontend") != frontend:  # trained on other features
        return []
    blob = tfl.read_bytes()
    if m.get("verifier_sha256") and hashlib.sha256(blob).hexdigest() != m["verifier_sha256"]:
        return []  # the file and the manifest are from different trainings (one is being written)
    stem = wake_file.stem
    dst = out_dir / f"{stem}.verifier.tflite"
    dst.write_bytes(blob)
    m.update(
        model=dst.name,
        wake_model=wake_file.name,
        wake_model_sha256=sha256(wake_file),
        verifier_sha256=hashlib.sha256(blob).hexdigest(),
    )
    m.pop("source_model_sha256", None)  # the trained file's: a device checks the exported one
    if m.get("first_stage_cutoff") is None:
        m.pop("first_stage_cutoff", None)
    mj = out_dir / f"{stem}.verifier.json"
    mj.write_text(json.dumps(m, indent=2) + "\n")
    return [dst, mj]
