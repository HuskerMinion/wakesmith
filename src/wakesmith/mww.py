"""microWakeWord: features, training, streaming model, scoring.

Features are microWakeWord's 40-bin, 10 ms spectrograms of augmented clips, built on every CPU
core and stored as RaggedMmap shards (<project>/mww/features/<set>/<split>/shardNN_mmap). Training
runs the upstream notebook's mixednet in wakesmith's PyTorch port of microWakeWord's trainer (mww_torch:
on a GPU, else the CPU); microWakeWord itself exports the deliverable, its streaming int8 model
(tflite_stream_state_internal_quant).
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from . import assets, clipcheck, conversational
from .project import Project
from .real import RealData, read_16k_mono

NEGATIVE_SETS = [  # (asset, features dir name, sampling weight, truncation)
    ("mww-speech", "speech", 10.0, "random"),
    ("mww-dinner-party", "dinner_party", 10.0, "random"),
    ("mww-no-speech", "no_speech", 5.0, "random"),
    ("mww-dinner-party-eval", "dinner_party_eval", 0.0, "split"),
]
MODEL_ARGS = [
    "mixednet",
    "--pointwise_filters",
    "64,64,64,64",
    "--repeat_in_block",
    "1, 1, 1, 1",
    "--mixconv_kernel_sizes",
    "[5], [7,11], [9,15], [23]",
    "--residual_connection",
    "0,0,0,0",
    "--first_conv_filters",
    "32",
    "--first_conv_kernel_size",
    "5",
    "--stride",
    "3",
]
EVAL_INTERVAL = 500  # training steps between validations (and "Step #" log lines)
# The frontend's float output is uint16 * 0.0390625 exactly; storing uint16 halves the disk use and
# the trainer rescales uint16 sets itself (as for upstream's negative sets).
_FEATURE_SCALE = 0.0390625


def model_path(p: Project) -> Path:
    return p.path(
        "mww", "trained", "tflite_stream_state_internal_quant", "stream_state_internal_quant.tflite"
    )


def _originals(d: Path) -> list[str]:
    return sorted(str(x) for x in d.glob("clip_[0-9][0-9][0-9][0-9][0-9][0-9].wav"))


def feature_jobs(p: Project) -> list[tuple[str, str, list[str], int, int]]:
    """(set, split, files, repeat, slide_frames) for every feature set."""
    real = RealData(p)
    pos_train = _originals(p.path("clips", "positive_train"))
    real_pos = sorted(str(x) for x in p.path("real", "train").glob("*.wav")) * p.real.copies
    if not p.real.sampling_weight:
        pos_train += real_pos
    pos_test = _originals(p.path("clips", "positive_test"))
    # sound-alike clips Whisper heard as the phrase itself are left out (clipcheck.py)
    adv_train = clipcheck.keep(p, "negative_train", _originals(p.path("clips", "negative_train")))
    adv_test = clipcheck.keep(p, "negative_test", _originals(p.path("clips", "negative_test")))
    random.Random(0).shuffle(pos_test)
    random.Random(0).shuffle(adv_test)
    h, ha = len(pos_test) // 2, len(adv_test) // 2
    jobs = [
        ("positive", "training", pos_train, 2, 10),
        ("positive", "validation", pos_test[:h], 1, 10),
        ("positive", "testing", pos_test[h:], 1, 1),
        ("adversarial", "training", adv_train, 1, 10),
        ("adversarial", "validation", adv_test[:ha], 1, 10),
        ("adversarial", "testing", adv_test[ha:], 1, 1),
    ]
    if p.real.sampling_weight and real_pos:
        jobs.append(("real_positive", "training", real_pos, 1, 10))
    if p.microwakeword.partial_weight:
        # cut-off phrases and sound-alikes ("hey" of "hey jarvis", "okay" of "okay nabu"), each clip
        # cut short in _shard: the model learns to wait for the whole phrase
        rng = random.Random(2)
        synth = _originals(p.path("clips", "positive_train"))
        cut = rng.sample(synth, k=min(10000, len(synth)))
        cut += rng.sample(adv_train, k=min(5000, len(adv_train)))
        jobs.append(("partial", "training", cut, 1, 10))
    if p.conversational.clips > 0 and (conv := conversational.clips(p)):
        # everyday sentences (experimental), each cut at a pause in _shard so the words near the
        # phrase land in the model's window
        jobs.append(("conversational", "training", conv, 1, 10))
    if real.of_kind("not_wake"):
        items, _ = real.training_items("not_wake")
        neg = [str(real.file(s, f)) for s, f in items]
        if neg:
            jobs.append(("real_negative", "training", neg * p.real.negative_copies, 1, 10))
    return jobs


_AUG = None
_AUG_CLEAR = None  # the "clear" augmentation, when a project asks for it for some clips
_CLEAR: frozenset[str] = frozenset()  # which: "synthetic" and/or "real" positives
_LIMITS = None
POSITIVE_AUGMENTATIONS = ("standard", "clear")
_SYNTH = re.compile(
    r"clip_\d{6}\.wav"
)  # a generated clip (_originals); real ones are named otherwise


def impulse_paths(p: Project, rir_dir: str) -> list[str]:
    """Room impulse responses for the augmentation: the MIT set, plus with microwakeword.house_rirs the
    house's claps (sessions.house_rirs), repeated so they are picked about as often as the MIT set
    (the augmentation picks a file at random from the list)."""
    out = [rir_dir]
    if p.microwakeword.house_rirs:
        from . import sessions

        house = [str(f) for f in sessions.house_rirs()]
        if house:
            mit = sum(
                f.lower().endswith((".wav", ".flac"))
                for _, _, files in os.walk(rir_dir, followlinks=True)
                for f in files
            )
            out += house * max(1, mit // len(house))
    return out


GAIN_DB = (-24.0, 6.0)  # the project's default microwakeword.min/max_gain_db


def _init_worker(
    background: list[str],
    rir_paths: list[str],
    trailing: tuple[float, float],
    positive: str = "standard",
    real: str = "standard",
    gain: tuple[float, float] = GAIN_DB,
) -> None:
    global _AUG, _AUG_CLEAR, _CLEAR, _LIMITS
    import warnings

    warnings.filterwarnings("ignore")
    from microwakeword.audio.augmentation import Augmentation
    from threadpoolctl import threadpool_limits

    # one BLAS thread per worker: N workers x N threads fought over the cores. Set after the imports, as
    # it only limits libraries already loaded (scipy brings its own OpenBLAS)
    _LIMITS = threadpool_limits(1)

    seed = int.from_bytes(os.urandom(4), "little")
    random.seed(seed)
    np.random.seed(seed)
    _AUG = Augmentation(**augmentation_settings(background, rir_paths, trailing, gain=gain))
    _CLEAR = frozenset(k for k, v in (("synthetic", positive), ("real", real)) if v == "clear")
    _AUG_CLEAR = (
        Augmentation(**augmentation_settings(background, rir_paths, trailing, "clear"))
        if _CLEAR
        else None
    )


def check_gain(p: Project) -> tuple[float, float]:
    """The project's training loudness range (microwakeword.min/max_gain_db), refused when it is
    upside down or outside -60 to +20 dB."""
    mw = p.microwakeword
    try:
        lo, hi = float(mw.min_gain_db), float(mw.max_gain_db)
    except (TypeError, ValueError):
        lo = hi = float("nan")  # empty or not a number: refused below, by name
    if not -60 <= lo <= hi <= 20:
        raise ValueError(
            f"microwakeword.min_gain_db/max_gain_db: {mw.min_gain_db}/{mw.max_gain_db} (want -60 <= min <= max <= 20 dB)"
        )
    return lo, hi


OLD_GAIN_DB = (-45.0, 0.0)  # microWakeWord's own range, which features built before 0.4.18 used


def recipe_gain(rec) -> tuple[float, float]:
    """The loudness range a recipe.json or combined.json records ("gain_db"); microWakeWord's -45 to
    0 dB when it has none (made before the record) or one that isn't a sane range."""
    g = rec.get("gain_db") if isinstance(rec, dict) else None
    try:
        lo, hi = float(g[0]), float(g[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return OLD_GAIN_DB
    return (lo, hi) if -60 <= lo <= hi <= 20 else OLD_GAIN_DB


def trained_gain(p: Project, combined: dict | None = None) -> tuple[float, float]:
    """The loudness range the project's model learned at: a combined model's own record (combined:
    its combined.json), else recorded with the model (mww/trained/recipe.json), else with the features
    (mww/features/recipe.json, then mww/recipe.json). A model or features from before the record have
    none and used microWakeWord's -45 to 0 dB; with nothing built yet, the setting. The verifier trains
    at this range, so it hears what the model did."""
    if combined is not None:
        return recipe_gain(combined)
    record = p.path("mww", "trained", "recipe.json")
    if model_path(p).exists() and not record.is_file():
        return OLD_GAIN_DB
    for f in (record, p.path("mww", "features", "recipe.json"), p.path("mww", "recipe.json")):
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError, RecursionError):
            continue
        return recipe_gain(rec)
    built = p.path("mww", "features").is_dir() or p.path("mww", "trained").is_dir()
    return OLD_GAIN_DB if built else check_gain(p)


def augmentation_settings(
    background: list[str],
    rir_paths: list[str],
    trailing: tuple[float, float],
    kind: str = "standard",
    gain: tuple[float, float] = GAIN_DB,
) -> dict:
    """microWakeWord Augmentation's arguments: its basic_training_notebook's settings with Wake Word
    Studio's changes, which held up best on real calls: a little more EQ, pitch and color noise, a
    gain sweep inside some clips (GainTransition), background up to 15 dB under the clip (10 before),
    and the quiet after the phrase from the project (microwakeword.min/max_trailing_s), and each clip's
    loudness from gain (microwakeword.min/max_gain_db; microWakeWord's own -45 to 0 dB taught quiet
    sound to lean toward the phrase). kind "clear" (positives, synthetic with
    microwakeword.positive_augmentation or real with real.augmentation): background 5-10 dB under the
    phrase, room echo on 70% of clips, less EQ, distortion and color noise, no gain sweep, and
    microWakeWord's own loudness range (gain is not used)."""
    if kind == "clear":
        return {
            "augmentation_duration_s": 3.2,
            "augmentation_probabilities": {
                "SevenBandParametricEQ": 0.1,
                "TanhDistortion": 0.05,
                "PitchShift": 0.15,
                "BandStopFilter": 0.1,
                "AddColorNoise": 0.1,
                "AddBackgroundNoise": 0.7,
                "Gain": 0.8,
                "RIR": 0.7,
            },
            "impulse_paths": list(rir_paths),
            "background_paths": list(background),
            "background_min_snr_db": 5,
            "background_max_snr_db": 10,
            "min_jitter_s": trailing[0],
            "max_jitter_s": trailing[1],
        }
    if kind != "standard":
        raise ValueError(f"augmentation {kind!r} (want one of {', '.join(POSITIVE_AUGMENTATIONS)})")
    return {
        "augmentation_duration_s": 3.2,
        "augmentation_probabilities": {
            "SevenBandParametricEQ": 0.15,
            "TanhDistortion": 0.1,
            "PitchShift": 0.15,
            "BandStopFilter": 0.1,
            "AddColorNoise": 0.15,
            "AddBackgroundNoise": 0.75,
            "Gain": 1.0,
            "GainTransition": 0.2,
            "RIR": 0.5,
        },
        "impulse_paths": list(rir_paths),
        "background_paths": list(background),
        "background_min_snr_db": -5,
        "background_max_snr_db": 15,
        "min_gain_db": gain[0],
        "max_gain_db": gain[1],
        "min_jitter_s": trailing[0],
        "max_jitter_s": trailing[1],
    }


def trim_silence(a: np.ndarray) -> np.ndarray:
    """A real clip with its quiet cut out (WebRTC voice detection, microWakeWord's
    remove_silence_webrtc, as Wake Word Studio trims real clips; it always keeps the first 2000
    samples). Unchanged when under 0.2 s of voice is found, as in a clip that is mostly room sound."""
    from microwakeword.audio.audio_utils import remove_silence_webrtc

    t = remove_silence_webrtc(a)
    return t if len(t) - min(2000, len(a)) >= 3200 else a


def trim_ends(a: np.ndarray, frame: int = 480) -> np.ndarray:
    """A synthetic clip from its first to its last voiced 30 ms frame (WebRTC voice detection, as
    trim_silence): the quiet before and after goes, pauses inside the phrase stay (samples.variety:
    wide puts some there on purpose). Unchanged when under 0.2 s of voice is found."""
    import webrtcvad

    vad = webrtcvad.Vad(0)
    pcm = np.clip(np.round(a * 32767), -32768, 32767).astype(np.int16)
    voiced = [
        i
        for i in range(0, len(pcm) - frame + 1, frame)
        if vad.is_speech(pcm[i : i + frame].tobytes(), 16000)
    ]
    if len(voiced) * frame < 3200:
        return a
    return a[voiced[0] : voiced[-1] + frame]


PARTIAL_KEEP = (0.25, 0.6)  # share of the speech a cut-off clip keeps


def cut_short(a: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """The clip cut off part-way through its speech (a random 25-60% of it kept), as when a phrase is
    started but not finished, or a recording or a wake fragment stops early."""
    rng = rng or np.random.default_rng()
    loud = np.flatnonzero(np.abs(a) > 0.05 * max(float(np.abs(a).max()), 1e-6))
    if len(loud) < 2:
        return a
    start, end = int(loud[0]), int(loud[-1])
    return a[: start + int((end - start) * rng.uniform(*PARTIAL_KEEP))]


def end_at_pause(a: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """The clip up to a random quiet 20 ms frame after its first half second of speech, or whole. Training
    keeps the end of each clip, so a long sentence would otherwise only ever show its last words; cutting
    at a pause (mostly between words) shows the others without cutting a word in half."""
    rng = rng or np.random.default_rng()
    frame = 320
    n = len(a) // frame
    if n < 2:
        return a
    rms = np.sqrt((a[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    loud = np.flatnonzero(rms > 0.1 * max(float(rms.max()), 1e-6))
    if len(loud) < 2:
        return a
    first, last = int(loud[0]), int(loud[-1])
    pauses = [i for i in range(first + 25, last) if rms[i] <= 0.1 * rms.max()]
    i = int(rng.integers(0, len(pauses) + 1))
    return a if i == len(pauses) else a[: (pauses[i] + 1) * frame]


def _shard(args) -> int:
    from .hardware import check_worker

    check_worker()
    _set, _split, files, repeat, slide, out, trim = args  # trim: the real clips, quiet cut out
    # "clear" positives: their own augmentation, every synthetic positive's quiet before and after cut
    # first (real ones are trimmed as set by real.trim_silence)
    clear = (
        _CLEAR if _AUG_CLEAR is not None and _set in ("positive", "real_positive") else frozenset()
    )
    from microwakeword.audio.audio_utils import generate_features_for_clip
    from mmap_ninja.ragged import RaggedMmap

    def gen():
        for _ in range(repeat):
            for f in files:
                if _set.startswith("real_") or f in trim:  # your clips: any rate, converted
                    a = read_16k_mono(f)
                else:
                    audio, sr = sf.read(f, dtype="float32", always_2d=True)
                    if sr != 16000:
                        raise ValueError(f"{f}: {sr} Hz (want 16 kHz)")
                    a = audio[:, 0]
                if _set == "partial":
                    a = cut_short(a)
                elif _set == "conversational":
                    a = end_at_pause(a)
                if _split == "training" and f in trim:
                    a = trim_silence(a)
                generated = _set == "positive" and _SYNTH.fullmatch(os.path.basename(f)) is not None
                if generated and "synthetic" in clear:
                    a = trim_ends(a)  # not trim_silence: the pauses inside a phrase stay
                aug = _AUG_CLEAR if ("synthetic" if generated else "real") in clear else _AUG
                spec = generate_features_for_clip(aug.augment_clip(a), 10)
                spec = np.round(spec / _FEATURE_SCALE).astype(np.uint16)
                if slide == 1:
                    yield spec
                    continue
                n = spec.shape[0] - slide + 1
                views = np.lib.stride_tricks.sliding_window_view(spec, (n, spec.shape[1]))
                for i in range(slide):
                    yield np.squeeze(views[i]).copy()

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    RaggedMmap.from_generator(out_dir=out, sample_generator=gen(), batch_size=200, verbose=False)
    return len(files) * repeat


def build_features(p: Project, workers: int, log=print) -> None:
    from .hardware import require_microwakeword

    require_microwakeword()
    out_root = p.path("mww", "features")
    shutil.rmtree(out_root, ignore_errors=True)
    lo, hi = p.microwakeword.min_trailing_s, p.microwakeword.max_trailing_s
    if not 0 <= lo <= hi <= 1.0:
        raise ValueError(
            f"microwakeword.min_trailing_s/max_trailing_s: {lo}/{hi} (want 0 <= min <= max <= 1 s)"
        )
    gain = check_gain(p)
    background = [str(assets.fetch(assets.ASSETS["musan-noise"]))]
    speech = p.microwakeword.speech_background
    if speech:
        fleurs = assets.ASSETS["fleurs-en-speech"]
        if not fleurs.present():
            log("mww features: downloading FLEURS read speech for the background (1.4 GB, once)")
        background.append(str(assets.fetch(fleurs)))
    rirs = impulse_paths(p, str(assets.fetch(assets.ASSETS["mit-rirs"])))
    if len(rirs) > 1:
        log(f"mww features: room echoes from the MIT set and {len(set(rirs[1:]))} house claps")
    positive = p.microwakeword.positive_augmentation
    if positive not in POSITIVE_AUGMENTATIONS:
        raise ValueError(
            f"microwakeword.positive_augmentation: {positive!r} "
            f"(want one of {', '.join(POSITIVE_AUGMENTATIONS)})"
        )
    real_aug = p.real.augmentation
    if real_aug not in POSITIVE_AUGMENTATIONS:
        raise ValueError(
            f"real.augmentation: {real_aug!r} (want one of {', '.join(POSITIVE_AUGMENTATIONS)})"
        )
    jobs = feature_jobs(p)
    trim: frozenset[str] = frozenset()
    if p.real.trim_silence:  # every real clip, also real positives mixed into the synthetic set
        real_pos = {str(x) for x in p.path("real", "train").glob("*.wav")}
        trim = frozenset(
            f for s, _, files, _, _ in jobs for f in files if s.startswith("real_") or f in real_pos
        )
    out_root.mkdir(parents=True, exist_ok=True)
    # kept next to the features (archiving a project removes the features) and in them (a project
    # whose features are a link to another's finds it through the link)
    record = json.dumps(
        {
            "speech_background": speech,
            "positive_augmentation": positive,
            "real_augmentation": real_aug,
            "gain_db": list(gain),
        }
    )
    p.path("mww", "recipe.json").write_text(record)
    (out_root / "recipe.json").write_text(record)
    tasks = []
    for set_name, split, files, repeat, slide in jobs:
        files = list(files)
        random.Random(1).shuffle(files)
        n = max(1, min(workers, len(files) // 200))  # >= 200 clips per shard
        for i in range(n):
            out = str(out_root / set_name / split / f"shard{i:02d}_mmap")
            tasks.append((set_name, split, files[i::n], repeat, slide, out, trim))
        log(f"mww features {set_name}/{split}: {len(files)} clips x{repeat}, {n} shards")
    from tqdm import tqdm

    from .hardware import guarded_init, worker_start

    init = (_init_worker, background, rirs, (lo, hi), positive, real_aug, gain)
    with get_context(worker_start()).Pool(workers, initializer=guarded_init, initargs=init) as pool:
        for _ in tqdm(pool.imap_unordered(_shard, tasks), total=len(tasks), desc="mww features"):
            pass


def write_config(p: Project, train_dir: str = "trained", config: str = "training.yaml") -> Path:
    """mww/<config>: microWakeWord's training config, writing the model to mww/<train_dir>. Feature paths are
    relative to mww/, so the config has to live there; best of N on several GPUs gives each candidate its own."""
    neg_root = assets.home() / "mww" / "negative_datasets"
    feats = [
        {
            "features_dir": "features/positive",
            "sampling_weight": 2.0,
            "penalty_weight": 1.0,
            "truth": True,
            "truncation_strategy": "truncate_start",
            "type": "mmap",
        },
        {
            "features_dir": "features/adversarial",
            "sampling_weight": p.microwakeword.adversarial_weight,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "truncate_start",
            "type": "mmap",
        },
    ]
    if p.real.sampling_weight and p.path("mww", "features", "real_positive").exists():
        feats.append(
            {
                "features_dir": "features/real_positive",
                "sampling_weight": p.real.sampling_weight,
                "penalty_weight": 1.0,
                "truth": True,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    if p.microwakeword.partial_weight and p.path("mww", "features", "partial").exists():
        feats.append(
            {
                "features_dir": "features/partial",
                "sampling_weight": p.microwakeword.partial_weight,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    if p.conversational.clips > 0 and p.path("mww", "features", "conversational").exists():
        feats.append(
            {
                "features_dir": "features/conversational",
                "sampling_weight": p.conversational.weight,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    if p.path("mww", "features", "real_negative").exists():
        # A real false trigger costs more than a synthetic one.
        feats.append(
            {
                "features_dir": "features/real_negative",
                "sampling_weight": p.real.negative_weight,
                "penalty_weight": p.real.negative_penalty,
                "truth": False,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    for asset, name, weight, trunc in NEGATIVE_SETS:
        assets.fetch(assets.ASSETS[asset])
        feats.append(
            {
                "features_dir": str(neg_root / name),
                "sampling_weight": weight,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": trunc,
                "type": "mmap",
            }
        )
    phases = 2 if p.microwakeword.finetune_steps else 1
    masks = p.microwakeword.spec_augment
    cfg = {
        "window_step_ms": 10,
        "train_dir": train_dir,
        "features": feats,
        "training_steps": [p.microwakeword.steps, p.microwakeword.finetune_steps][:phases],
        "positive_class_weight": [1] * phases,
        "negative_class_weight": [p.microwakeword.negative_class_weight] * phases,
        "learning_rates": [0.001, 0.0002][:phases],
        "batch_size": 128,
        # SpecAugment, as microwakeword.data.spec_augment (mww_torch.Sampler does the same)
        "time_mask_max_size": [5 if masks else 0] * phases,
        "time_mask_count": [2 if masks else 0] * phases,
        "freq_mask_max_size": [5 if masks else 0] * phases,
        "freq_mask_count": [2 if masks else 0] * phases,
        "eval_step_interval": EVAL_INTERVAL,
        "clip_duration_ms": 1500,
        "target_minimization": 0.9,
        "minimization_metric": None,
        "maximization_metric": "average_viable_recall",
    }
    path = p.path("mww", config)
    # candidates training at once all write training.yaml: each replaces it whole, never half written
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)  # only left when the write failed (e.g. a full disk)
    return path


TRAIN_RAM_GB = (
    8.0  # one trainer and its batch workers (~7 GB resident on a 24-core PC, features mapped)
)


TRAIN_VRAM_GB = 5.0  # a candidate's validation sets and batches on its GPU


_free_cache: tuple[float, dict] = (0.0, {})


def gpu_free_gb(max_age: float = 0.0) -> dict[str, float]:
    """Free memory per CUDA device ("cuda:N" as torch numbers them), from nvidia-smi, so another
    program's use counts (a trainer, an LLM); {} where it can't be read or matched for sure (no NVIDIA
    tool, other GPUs, unlike cards in torch's default fastest-first order, devices named by UUID).
    max_age: a reading this recent (seconds) is reused (estimates, status lines)."""
    global _free_cache
    import time

    if max_age and time.monotonic() - _free_cache[0] <= max_age:
        return dict(_free_cache[1])
    out = _read_gpu_free()
    _free_cache = (time.monotonic(), out)
    return dict(out)


def _read_gpu_free() -> dict[str, float]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    free, names = {}, set()
    for line in out.splitlines():
        try:
            i, name, mb = (x.strip() for x in line.split(","))
            free[int(i)] = float(mb) / 1024
            names.add(name)
        except ValueError:
            continue
    if len(names) > 1 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        return {}  # torch puts the fastest card first; nvidia-smi counts by PCI bus: can't match
    # the trainer's own mask: a pipeline stage hides the cards from TensorFlow in CUDA_VISIBLE_DEVICES
    # and keeps the original in WAKESMITH_CUDA_DEVICES ("all": none), which mww.train hands PyTorch
    seen = os.environ.get("WAKESMITH_CUDA_DEVICES")
    if seen is None:
        seen = os.environ.get("CUDA_VISIBLE_DEVICES")
    elif seen == "all":
        seen = None
    order = list(free)
    if seen is not None:  # torch's cuda:N is the N-th listed device
        parts = [x.strip() for x in seen.split(",") if x.strip()]
        if not all(x.isascii() and x.isdigit() for x in parts):
            return {}  # UUIDs or MIG ids: not matched here
        order = [int(x) for x in parts]
    return {f"cuda:{n}": free[i] for n, i in enumerate(order) if i in free}


def train_devices(gpus: list, ram_free_gb: float = 0.0, free_gb: dict | None = None) -> list[str]:
    """Where training can run: every GPU with room for the validation sets (~5 GB), else the CPU. With
    `ram_free_gb`, no more GPUs than there is free RAM for a trainer on each (best of N runs one per GPU).
    With `free_gb` ({device: GB free now}), a GPU another program has nearly filled is left out (its
    candidates would run out of memory), unless every one is: then the one with the most room."""
    big = [g.device for g in gpus if g.memory_gb >= 6]
    if big and free_gb:
        room = [d for d in big if free_gb.get(d, TRAIN_VRAM_GB) >= TRAIN_VRAM_GB]
        big = room or [max(big, key=lambda d: free_gb.get(d, 0.0))]
    if big and ram_free_gb:
        big = big[: max(1, int(ram_free_gb // TRAIN_RAM_GB))]
    return big or ["cpu"]


def train_device(gpus: list) -> str:
    """Where one training run goes: the first of train_devices, a GPU another program has nearly
    filled left out (gpu_free_gb)."""
    return train_devices(gpus, free_gb=gpu_free_gb(max_age=30))[0]


def more_open_files() -> None:
    """Every batch worker, and microWakeWord's export step, maps every feature shard (several files each): a
    project with many real recordings passed Ubuntu/WSL's default soft limit of 1024 open files. Raise it toward
    the hard limit (child processes inherit it)."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    # macOS refuses more than OPEN_MAX (10240) when the hard limit is unlimited
    for n in (want, 10240):
        if soft >= n:
            return
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (n, hard))
            return
        except (ValueError, OSError):
            continue


def _wait(proc: subprocess.Popen, stop: threading.Event | None) -> int:
    """The step's exit code; ends it (terminate, then kill) once `stop` is set."""
    try:
        while True:
            try:
                return proc.wait(timeout=0.5 if stop is not None else None)
            except subprocess.TimeoutExpired:
                if stop is not None and stop.is_set():
                    proc.terminate()
                    try:
                        return proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        return proc.wait()
    finally:  # Ctrl-C (also during the grace above): the step doesn't outlive this
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def train(
    p: Project,
    log_file: Path,
    resume: bool = False,
    device: str = "cpu",
    seed: int | None = None,
    train_dir: str = "trained",
    share: int = 1,
    stop: threading.Event | None = None,
) -> Path:
    """Train, then export through microWakeWord; returns the streaming model. A finished earlier run in
    mww/trained is moved aside unless resume.

    The trainer is wakesmith's PyTorch port (mww_torch) on `device`, a GPU or the CPU; it always starts
    over (a run takes minutes). WAKESMITH_MWW_TRAINER=tf runs microWakeWord's own trainer (CPU, ~3-6x
    slower), which can resume from its checkpoint.

    Best of N on several GPUs: `train_dir` (under mww/) gets the run instead of mww/trained, with its own
    config file, and `share` runs at once split the CPU's batch workers between them; once `stop` is set
    the step running is ended and the run fails."""
    more_open_files()
    own = train_dir != "trained"
    cfg = write_config(
        p, train_dir, f"training-{Path(train_dir).name}.yaml" if own else "training.yaml"
    )
    if own:  # combining the candidates (ensemble.py) reads mww/training.yaml
        write_config(p)
    run_dir = p.path("mww", train_dir)
    model = run_dir / model_path(p).relative_to(p.path("mww", "trained"))
    if run_dir.exists() and not resume and not own:
        if model.exists():  # a whole model becomes the previous one
            shutil.rmtree(p.path("mww", "trained.previous"), ignore_errors=True)
            run_dir.rename(p.path("mww", "trained.previous"))
        else:  # half written by a stopped run: never put it over the previous model
            shutil.rmtree(run_dir)
    # what the features this model learns from were built with, kept with the model (a kept
    # candidate is copied whole into mww/trained), so its license note stays right after archiving
    built = next(
        # the record that travels with the features first (they may be a link to another's)
        (f for f in (p.path("mww", "features", "recipe.json"), p.path("mww", "recipe.json"))
         if f.is_file()),
        None,
    )  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(built.read_text()) if built else {"speech_background": False}
    # and the recordings fingerprint of the features (real.held_fingerprint): written before the model
    # exists, so whatever model sits in this folder, stopped or not, is the one it describes
    recipe["recordings"] = (p.state().get("mww-features") or {}).get("split")
    (run_dir / "recipe.json").write_text(json.dumps(recipe))
    test = [
        "--test_tf_nonstreaming",
        "0",
        "--test_tflite_nonstreaming",
        "0",
        "--test_tflite_nonstreaming_quantized",
        "0",
        "--test_tflite_streaming",
        "0",
        "--test_tflite_streaming_quantized",
        "1",
        "--use_weights",
        "best_weights",
        *MODEL_ARGS,
    ]
    tf_trainer = os.environ.get("WAKESMITH_MWW_TRAINER") == "tf"
    cpus = os.cpu_count() or 1
    # TensorFlow's trainer is mostly one busy thread; past 8, its extra threads only contend (i9-13900K:
    # 51.8 s per 1000 steps at 8 threads, 57.2 at all 32). WAKESMITH_TF_THREADS overrides.
    threads = os.environ.get("WAKESMITH_TF_THREADS") or str(min(8, cpus))
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": os.environ.get("WAKESMITH_TF_GPU", "-1"),
        "TF_CPP_MIN_LOG_LEVEL": "2",
        "TF_NUM_INTRAOP_THREADS": threads,
        "TF_NUM_INTEROP_THREADS": "2",
        "OMP_NUM_THREADS": threads,
    }
    export = [
        sys.executable,
        "-m",
        "microwakeword.model_train_eval",
        f"--training_config={cfg.name}",
    ]
    if tf_trainer:
        runs = [
            (
                [
                    sys.executable,
                    "-m",
                    "wakesmith.mww_runner",
                    f"--training_config={cfg.name}",
                    "--train",
                    "1",
                    "--restore_checkpoint",
                    "1",
                    *test,
                ],
                env,
            )
        ]
    else:
        # batch workers build batches while the model trains: on a GPU they are the CPU's only job
        share = max(1, share)
        free = max(1, cpus // share)  # this run's part of the CPU
        workers = max(1, min(6, free - 2)) if device != "cpu" else max(1, min(4, free // 3))
        torch_env = {**env, "OMP_NUM_THREADS": str(max(1, min(8, free - workers)))}
        cuda = os.environ.get(
            "WAKESMITH_CUDA_DEVICES", "all"
        )  # what the pipeline hid from TensorFlow
        if cuda == "all":
            torch_env.pop("CUDA_VISIBLE_DEVICES")
        else:
            torch_env["CUDA_VISIBLE_DEVICES"] = cuda
        trainer = [
            sys.executable,
            "-m",
            "wakesmith.mww_torch",
            "--device",
            device,
            "--workers",
            str(workers),
        ]
        if own:
            trainer += ["--config", cfg.name]
        if device == "cpu":
            trainer += ["--threads", torch_env["OMP_NUM_THREADS"]]
        if seed is not None:
            trainer += ["--seed", str(seed)]
        runs = [(trainer, torch_env), ([*export, "--train", "0", *test], env)]
    try:
        with open(log_file, "a") as log:
            for cmd, cmd_env in runs:
                if stop is not None and stop.is_set():
                    rc = -15
                    break
                proc = subprocess.Popen(
                    cmd, cwd=p.path("mww"), stdout=log, stderr=subprocess.STDOUT, env=cmd_env
                )
                rc = _wait(proc, stop)
                if rc != 0:
                    break
    finally:
        if own:  # interrupted too: the candidate's config goes
            cfg.unlink(missing_ok=True)
    if rc != 0 or not model.exists():
        raise RuntimeError(f"microWakeWord training failed (exit {rc}): see {log_file}")
    return model
