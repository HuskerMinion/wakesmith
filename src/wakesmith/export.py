"""Device-ready files: <project>/export/microwakeword/ and <project>/export/openwakeword/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import ensemble, models, mww, verifier
from .project import Project

WEBSITE = "https://github.com/HuskerMinion/wakesmith"

# TFLite metadata entry naming the feature frontend the model is meant to run on (the project's
# microwakeword.frontend, where its candidate was picked and its cutoff tuned), for runtimes that
# offer more than one (zserge/microwakeword-based devices). It lives in the model file because
# ESPHome refuses manifests with keys it doesn't know, and Home Assistant only passes the manifest
# and model on. TFLite Micro ignores metadata.
FRONTEND_METADATA = "mww_feature_frontend"

ESPHOME_SNIPPET = """\
# ESPHome: copy {name}.tflite and {name}.json somewhere your ESPHome device config can reach
# (e.g. next to the YAML, or a web server), then:
micro_wake_word:
  models:
    - model: {name}.json
"""


# microWakeWord's usual arena size for one model of this architecture; not measured per model.
TENSOR_ARENA = ensemble.ARENA_PER_MODEL


def use_combined(p: Project, combined: bool | None = None) -> dict | None:
    """The combined model's info when the microWakeWord export is to be the combined model (ensemble.py):
    combined True asks for it (an error when there is none), False for the kept candidate, None
    follows the project's microwakeword.combine setting when a combined model exists."""
    info = ensemble.info(p)
    if combined and not info:
        raise ValueError(f"{p.name} has no combined model: run `wakesmith combine {p.name}` first")
    if combined is None:
        combined = p.microwakeword.combine
    if not (combined and info):
        return None
    ops = info.get("operators") or ensemble.operator_count(ensemble.model_path(p))
    if ops and ops > ensemble.DEVICE_MAX_OPERATORS:  # built before 0.4.14, from more candidates
        raise ValueError(
            f"{p.name}'s combined model has {ops} operators, more than the "
            f"{ensemble.DEVICE_MAX_OPERATORS} some device runtimes load: run `wakesmith combine "
            f"{p.name}` again (3 candidates by default), or export without the combined model"
        )
    return info


def export(p: Project, combined: bool | None = None) -> list[Path]:
    """combined: export the combined model instead of the kept candidate (see use_combined)."""
    files: list[Path] = []
    both = use_combined(p, combined) if p.microwakeword.enabled else None
    src = ensemble.model_path(p) if both else mww.model_path(p)
    # a verifier from an earlier export may not fit what is exported now: export_to puts back one
    # that fits
    for stale in p.path("export", "microwakeword").glob("*.verifier.*"):
        stale.unlink()
    if p.microwakeword.enabled and src.exists():
        d = p.path("export", "microwakeword")
        d.mkdir(parents=True, exist_ok=True)
        # the front end the model was picked and its cutoff tuned on (training features are always
        # tflm): an engine that offers both runs the model where its cutoff holds
        tag_frontend(src, d / f"{p.name}.tflite", picked_frontend(p, both))
        manifest = {
            "type": "micro",
            "wake_word": p.display,
            "author": "wakesmith",
            "website": WEBSITE,
            "model": f"{p.name}.tflite",
            "trained_languages": [p.language],
            "version": 2,
            "micro": {
                "probability_cutoff": p.microwakeword.cutoff,
                "feature_step_size": 10,
                "sliding_window_size": 5,
                # a combined model holds every candidate's state: the sum of theirs
                "tensor_arena_size": both["tensor_arena_size"] if both else TENSOR_ARENA,
                "minimum_esphome_version": "2024.7.0",
            },
        }
        (d / f"{p.name}.json").write_text(json.dumps(manifest, indent=2))
        (d / "esphome.yaml").write_text(ESPHOME_SNIPPET.format(name=p.name))
        files += [d / f"{p.name}.tflite", d / f"{p.name}.json", d / "esphome.yaml"]
        files += verifier.export_to(p, src, d / f"{p.name}.tflite", d, picked_frontend(p, both))
    oww_model = p.path("oww", "model", "model.tflite")
    if p.openwakeword.enabled and oww_model.exists():
        d = p.path("export", "openwakeword")
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(oww_model, d / f"{p.name}.tflite")
        manifest = {
            "wake_word": p.display,
            "model": f"{p.name}.tflite",
            "trained_languages": [p.language],
            "threshold": p.openwakeword.threshold,
        }
        (d / f"{p.name}.json").write_text(json.dumps(manifest, indent=2))
        files += [d / f"{p.name}.tflite", d / f"{p.name}.json"]
    if files:
        p.path("export", "LICENSE-NOTE.txt").write_text(license_note(p, both))
        files.append(p.path("export", "LICENSE-NOTE.txt"))
        models.record_export(p, combined=both)
    return files


def picked_frontend(p: Project, combined: dict | None = None) -> str:
    """The front end the kept candidate was picked on (mww/candidates/pick.json, from 0.4.14, when that
    candidate is still the trained model), else the project's setting: changing
    microwakeword.frontend after training doesn't retag the model. A combined model: the pick.json
    of the round its candidates came from (combine --previous: the round before)."""
    if combined:
        f = ensemble.candidates_dir(p, bool(combined.get("previous"))) / "pick.json"
        try:
            tag = json.loads(f.read_text()).get("frontend")
        except (OSError, ValueError, AttributeError):
            tag = None
        return tag if tag in ("tflm", "zserge") else p.microwakeword.frontend
    # this round's pick, or the round before (a stopped round brings its model back); a pick.json
    # whose kept candidate isn't the trained model (retrained with one candidate since) says nothing
    for d in ("candidates", "candidates.previous"):
        f = p.path("mww", d, "pick.json")
        try:
            pick = json.loads(f.read_text())
            rel = mww.model_path(p).relative_to(p.path("mww", "trained"))
            kept = f.parent / f"s{pick['picked']}" / rel
            if kept.read_bytes() == mww.model_path(p).read_bytes():
                tag = pick.get("frontend")
                return tag if tag in ("tflm", "zserge") else p.microwakeword.frontend
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return p.microwakeword.frontend


def wake_model(p: Project) -> tuple[Path, str]:
    """The microWakeWord model an export would use now (combined or kept, as the project says) and
    the front end it was trained for."""
    both = use_combined(p, None)
    return (ensemble.model_path(p) if both else mww.model_path(p)), picked_frontend(p, both)


def tag_frontend(src: Path, dst: Path, frontend: str) -> None:
    """Copy a .tflite model, recording `frontend` in its metadata (replacing an earlier tag)."""
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model(str(src))
    buf = schema.BufferT()
    buf.data = list(frontend.encode())
    model.buffers.append(buf)
    entry = schema.MetadataT()
    entry.name, entry.buffer = FRONTEND_METADATA, len(model.buffers) - 1
    keep = [
        m
        for m in model.metadata or []
        if m.name not in (FRONTEND_METADATA, FRONTEND_METADATA.encode())
    ]
    model.metadata = keep + [entry]
    flatbuffer_utils.write_model(model, str(dst))


def model_frontend(path: Path) -> str | None:
    """The frontend tag of a .tflite model, or None if it has none."""
    from tensorflow.lite.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model(str(path))
    for m in model.metadata or []:
        if m.name in (FRONTEND_METADATA, FRONTEND_METADATA.encode()):
            return bytes(model.buffers[m.buffer].data).decode()
    return None


def speech_background_used(p: Project, combined: dict | None = None) -> bool:
    """Whether this project's microWakeWord model learned from features built with FLEURS speech as
    background: recorded with the model (mww/trained/recipe.json), else with the features
    (mww/features/recipe.json, then mww/recipe.json); a model or features from an older wakesmith
    have no record and didn't use
    it; with nothing built yet, the setting. A combined model's info carries its own."""
    if combined and "speech_background" in combined:
        return bool(combined["speech_background"])
    record = p.path("mww", "trained", "recipe.json")
    if mww.model_path(p).exists() and not record.is_file():
        return False  # a model from before the record (or one brought back): built without it
    for f in (record, p.path("mww", "features", "recipe.json"), p.path("mww", "recipe.json")):
        try:
            return bool(json.loads(f.read_text()).get("speech_background"))
        except (OSError, ValueError, AttributeError):
            continue
    built = p.path("mww", "features").is_dir() or p.path("mww", "trained").is_dir()
    return False if built else p.microwakeword.speech_background


def license_note(p: Project, combined: dict | None = None) -> str:
    """What this project's models were trained on, with each source's license."""
    from . import assets

    a = assets.ASSETS
    line = lambda name, what: f"- {what}: {a[name].license}"
    out = [f"{p.display}: training data and licenses", ""]
    out.append("Used by every model here:")
    for m in p.tts_models:
        voice = Path(a[assets.TTS_MODELS[m]].path).name.split(".")[0].replace("en-us", "en_US")
        out.append(line(assets.TTS_MODELS[m], f"synthetic speech, Piper voice {voice}"))
    nc = any(a[assets.TTS_MODELS[m]].license.startswith("CC BY-NC") for m in p.tts_models)
    out.append(line("musan-noise", "background noise (MUSAN)"))
    out.append(line("mit-rirs", "room reverb (MIT impulse responses)"))
    if p.microwakeword.enabled:
        out += [
            "",
            "microWakeWord model:",
            line(
                "mww-speech",
                "negative examples (microWakeWord speech, dinner party, no-speech sets)",
            ),
        ]
        if speech_background_used(p, combined):
            out.append(line("fleurs-en-speech", "background talk (Google FLEURS, English)"))
        nc = True
    if p.openwakeword.enabled:
        out += [
            "",
            "openWakeWord model:",
            line("oww-acav-features", "negative examples (ACAV100M features)"),
            line("oww-validation-features", "false-trigger rate estimate"),
            line("oww-melspectrogram", "frontend"),
            line("oww-embedding", "speech embedding"),
        ]
        nc = True
    real = []
    if p.real.positives or p.real.negatives:
        real.append("- your own recordings (not distributed with the model)")
    if p.uses_commonvoice:
        use = "training and testing" if p.commonvoice.train else "testing only"
        real.append(
            f"- Mozilla Common Voice 17.0 English, {use}: CC0; cut with the MMS aligner "
            "(torchaudio, weights CC BY-NC 4.0)"
        )
        nc = True
    if real:
        out += ["", "Real voices:"] + real
    if p.language == "en":
        cmu = (
            "Sound-alike phrases were chosen with the CMU Pronouncing Dictionary "
            f"({a['cmudict'].license}); it is not part of the model."
        )
        out += ["", cmu]
    out += [
        "",
        "Non-commercial: some of this data allows non-commercial use only (CC BY-NC / "
        "BY-NC-SA), so use these models for personal, non-commercial purposes."
        if nc
        else "Commercial use: none of the data above carries a non-commercial term.",
    ]
    return "\n".join(out) + "\n"
