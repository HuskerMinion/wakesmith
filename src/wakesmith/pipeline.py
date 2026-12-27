"""The training pipeline as resumable stages, with status in <project>/state.json.

generate      synthetic clips of the phrase and its sound-alikes (GPU when available)
check-clips   Whisper listens to the sound-alike clips; those it hears as the phrase itself are left
              out of training (clipcheck.py; GPU only; runs with every features stage, and has nothing
              to do once every clip was checked)
real          prepare real recordings (held-out split, review corrections, trimming)
commonvoice   real volunteer voices from Common Voice (only when enabled)
conversational  everyday sentences from an AI assistant, spoken as not-the-phrase clips (experimental;
              only when conversational.clips > 0)
mww-features  microWakeWord features (all CPU cores)
mww-train     microWakeWord training (GPU if found); with candidates > 1, the best of N on held-out
              recordings (candidates.py)
oww-features  openWakeWord features (all CPU cores; the embedding model on the GPU if found)
oww-train     openWakeWord DNN head (GPU if found) and .tflite export
test          score held-out real recordings with every trained model
export        device-ready files in <project>/export
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from collections.abc import Callable
from datetime import datetime

from . import (
    assets,
    candidates,
    clipcheck,
    commonvoice,
    conversational,
    ensemble,
    eta,
    evaluate,
    export,
    hardware,
    models,
    mww,
    oww,
    rounds,
    runs,
    synth,
    sysstat,
    verdict,
)
from .project import Project
from .real import RealData, held_fingerprint

STAGES = [
    "generate",
    "check-clips",
    "real",
    "commonvoice",
    "conversational",
    "mww-features",
    "mww-train",
    "oww-features",
    "oww-train",
    "test",
    "export",
]


def enabled(p: Project, stage: str) -> bool:
    if stage.startswith("mww"):
        return p.microwakeword.enabled
    if stage.startswith("oww"):
        return p.openwakeword.enabled
    if stage == "commonvoice":
        return p.uses_commonvoice
    if stage == "conversational":
        return p.conversational.clips > 0
    if stage == "check-clips":
        return p.samples.check_negatives
    return True


# What each stage reads that an earlier stage made. Archiving (archive.py) removes some of that and marks
# the maker "archived"; such makers rerun first whenever a stage that reads their output runs.
NEEDS = {
    "commonvoice": ("real",),  # it adds takes to real/train
    "check-clips": ("generate",),
    "mww-features": ("generate", "real", "commonvoice"),
    "mww-train": ("mww-features", "real"),  # best of N picks on real_neg/test
    "oww-features": ("generate", "real", "commonvoice"),
    "oww-train": ("oww-features",),
    "test": ("real", "commonvoice"),
}


def rebuild_first(p: Project, stages: list[str]) -> list[str]:
    """Archived stages outside `stages` whose output these stages read (directly, or through
    another archived stage), in pipeline order."""
    st = p.state()

    def archived(s: str) -> bool:
        return (st.get(s) or {}).get("status") == "archived" and enabled(p, s)

    want: set[str] = set()
    todo = [s for s in stages if enabled(p, s)]
    while todo:
        for n in NEEDS.get(todo.pop(), ()):
            if n not in want and n not in stages and archived(n):
                want.add(n)
                todo.append(n)
    return [s for s in STAGES if s in want]


def check_choices(p: Project) -> None:
    """ValueError naming any setting that takes one of a few words and has another one."""
    from . import mww, synth

    bad = [
        f"{name}: {value!r} (want one of {', '.join(ok)})"
        for name, value, ok in (
            ("samples.variety", p.samples.variety, synth.VARIETIES),
            (
                "microwakeword.positive_augmentation",
                p.microwakeword.positive_augmentation,
                mww.POSITIVE_AUGMENTATIONS,
            ),
            ("real.augmentation", p.real.augmentation, mww.POSITIVE_AUGMENTATIONS),
            ("microwakeword.frontend", p.microwakeword.frontend, ("tflm", "zserge")),
        )
        if value not in ok
    ]
    try:
        mww.check_gain(p)
    except ValueError as e:
        bad.append(str(e))
    if bad:
        raise ValueError(f"{p.name}/project.yaml: " + "; ".join(bad))


FEATURES = ("mww-features", "oww-features")
TRAINED_ON = {"mww-train": "mww-features", "oww-train": "oww-features"}


def _redo_stale(p: Project, stages: list[str], say) -> list[str]:
    """`stages` with the built stages added that hold another split of the recordings than real/ holds
    now: the features (built from real/) and the models (trained on the features). Without them, a
    model could be tested on a clip it learned from (a device clip that moved to the test with its
    take, a take switched to test). Called before a run, and again once its real stage has prepared
    the recordings."""
    st, now = p.state(), held_fingerprint(p)
    add: set[str] = set()
    for f, t in (("mww-features", "mww-train"), ("oww-features", "oww-train")):
        if not enabled(p, f) or now is None:
            continue
        fs, ts = st.get(f) or {}, st.get(t) or {}
        # done, or stopped/failed with the earlier one left in place (its record kept)
        built = lambda e: e.get("status") == "done" or e.get("split") is not None
        if f not in stages and built(fs) and evaluate.built_from_other(fs, st, now):
            add.add(f)
        kind = t.split("-")[0]  # the model's own record (its folder), not the stage's
        # (a model in place from other recordings is trained again whatever its stage says: stopped
        # first runs after updating leave one with no record of the stage)
        if t not in stages and (
            (f in add and built(ts)) or evaluate.model_from_other(p, kind, now)
        ):
            add.add(t)
    for f, t in (("mww-features", "mww-train"), ("oww-features", "oww-train")):
        # a model trained in this run on features that aren't whole (stopped or failed): built first
        fs = st.get(f) or {}
        if (
            (t in stages or t in add)
            and f not in stages
            and enabled(p, f)
            and fs
            and fs.get("status") != "done"
        ):
            add.add(f)
    if not add:
        return stages
    if add & set(FEATURES) and "check-clips" not in stages:
        add.add("check-clips")  # the features leave out what Whisper heard as the phrase
    say(
        "built from other recordings than these, by an older wakesmith or not finished, so built again: "
        + ", ".join(s for s in STAGES if s in add)
    )
    stages = [s for s in STAGES if s in stages or s in add]
    if extra := rebuild_first(p, stages):
        stages = [s for s in STAGES if s in stages or s in extra]
    return stages


def run(
    p: Project,
    first: str = STAGES[0],
    last: str = STAGES[-1],
    log: Callable[[str], None] | None = None,
) -> None:
    if assets.update_underway():
        raise RuntimeError(assets.UPDATE_UNDERWAY)
    check_choices(p)  # a misspelled setting stops here, not after an hour of clips
    logf = p.path("logs", "train.log")
    logf.parent.mkdir(parents=True, exist_ok=True)

    def say(msg: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {msg}"
        with open(logf, "a") as f:
            f.write(line + "\n")
        (log or print)(line)

    stages = STAGES[STAGES.index(first) : STAGES.index(last) + 1]
    if extra := rebuild_first(p, stages):
        say(f"rebuilding what archiving removed first: {', '.join(extra)}")
        stages = [s for s in STAGES if s in stages or s in extra]
    stages = _redo_stale(p, stages, say)
    if any(f in stages and enabled(p, f) for f in FEATURES) and "real" not in stages:
        # the features read the recordings as they are (the microWakeWord negatives straight from
        # their folders): prepared in the same run, so the test sets match what they leave out
        stages = [s for s in STAGES if s in stages or s == "real"]
    if "real" in stages and "commonvoice" not in stages and enabled(p, "commonvoice"):
        # the real stage empties real/; the Common Voice takes in real/train come back with this
        stages = [s for s in STAGES if s in stages or s == "commonvoice"]
    # once the recordings are prepared (the last of these stages), what was built from others is redone
    prep_end = next((s for s in ("commonvoice", "real") if s in stages and enabled(p, s)), None)
    may_redo = prep_end is not None and any(
        (e := p.state().get(s) or {}).get("status") == "done" or e.get("split") is not None
        for s in (*FEATURES, *TRAINED_ON)
    )
    if (
        "real" not in stages
    ):  # the recordings as prepared: Use the labeled clips since isn't in them yet
        made = (p.state().get("real") or {}).get("devices")
        if made and made != rounds.split_fingerprint(p):
            say(
                "note: the device clips in use changed since the recordings were prepared: train again "
                "from Your recordings to use them"
            )
    if any(f in stages and enabled(p, f) for f in FEATURES) and "check-clips" not in stages:
        # the features leave out what Whisper heard as the phrase: clips not checked yet (a project
        # from before the check, or clips made again) are checked first; nothing to do otherwise
        stages = [s for s in STAGES if s in stages or s == "check-clips"]
    # Speech generation, both models' training and openWakeWord features use the GPU: other stages must
    # not open the driver at all.
    gpu_stages = {"generate", "check-clips", "mww-train", "oww-features", "oww-train"}
    if p.conversational.clips > 0:
        gpu_stages.add("conversational")
    if not (p.samples.check_negatives and clipcheck.todo(p)):
        gpu_stages.discard("check-clips")  # nothing to hear: the stage only says so
    if gpu_stages & set(stages) or may_redo:  # a model trained again needs the GPU too
        hw, problem = hardware.detect_safe()
        if problem:
            say(f"warning: {problem}; using the CPU")
    else:
        hw = hardware.detect(gpu=False)
    for key, val in p.hardware.items():  # project overrides
        setattr(hw, key, val)
    if low := hardware.disk_warning(str(p.dir)):
        say(f"warning: {low}")
    if p.microwakeword.enabled and (low := hardware.ram_warning(hw)):
        say(f"warning: {low}")
    say(
        f"hardware: {hw.accel}, {len(hw.gpus)} GPU(s), {hw.cpus} CPUs, "
        f"{hw.ram_free_gb:.0f}/{hw.ram_gb:.0f} GB RAM free; stages: {', '.join(stages)}"
    )
    i = -1
    while (i := i + 1) < len(stages):
        stage = stages[i]
        if not enabled(p, stage):
            continue
        # what a stopped or failed features/train stage leaves in place (the model from before comes
        # back) still has the recordings record of before
        # (only a train stage: a stopped features stage leaves no features of before, its folder is
        # emptied or overwritten as it goes)
        kept = {
            k: v
            for k, v in (p.state().get(stage) or {}).items()
            if k == "split" and stage in TRAINED_ON
        }
        p.set_state(
            **{
                stage: {
                    "status": "running",
                    "started": time.time(),
                    "pid": os.getpid(),
                    "ticks": sysstat.start_ticks(os.getpid()),
                    **kept,
                }
            }
        )
        say(f"=== {stage}")
        t0 = time.time()
        try:
            info = _run_stage(p, stage, hw, say)
        except Exception as e:
            p.set_state(
                **{stage: {"status": "failed", "error": str(e), "time": time.time() - t0, **kept}}
            )
            say(f"{stage} failed: {e}")
            logging.getLogger(__name__).debug(traceback.format_exc())
            with open(logf, "a") as f:
                f.write(traceback.format_exc())
            raise
        done = {"status": "done", "time": time.time() - t0, "info": info or {}}
        if stage == "real":  # the device clips in use real/ was prepared from
            done["devices"] = rounds.split_fingerprint(p)
        elif stage in FEATURES:  # the prepared recordings they were built from
            done["split"] = held_fingerprint(p)
        elif stage in TRAINED_ON:  # the split of the features the model learned from
            done["split"] = (p.state().get(TRAINED_ON[stage]) or {}).get("split")
        p.set_state(**{stage: done})
        eta.record(p, stage, time.time() - t0, info)
        say(f"{stage} done in {(time.time() - t0) / 60:.1f} min {info or ''}")
        if stage == prep_end:  # the recordings as they are now: redo what was built from others
            stages = stages[: i + 1] + _redo_stale(p, stages[i + 1 :], say)
    if "export" in stages and (rid := runs.snapshot(p)):
        models.attach_run(p, rid)
        say(f"run kept as {rid} (compare it with earlier runs on the Compare page)")


def _tf_off_gpu() -> None:
    """Hide CUDA cards from TensorFlow in this process: loaded here for the features, it otherwise takes a
    card's whole memory and keeps it while doing nothing on it (RTX 5060 Ti under WSL2: 15.8 of 16 GB held
    at 1% load). WAKESMITH_TF_GPU=<devices> (e.g. 0) lets TensorFlow use them. The original setting is kept
    in WAKESMITH_CUDA_DEVICES ("all": none was set) for mww.train's PyTorch trainer."""
    os.environ.setdefault("WAKESMITH_CUDA_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "all"))
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("WAKESMITH_TF_GPU", "-1")


def _run_stage(p: Project, stage: str, hw: hardware.Hardware, say) -> dict | None:
    # TensorFlow stays off the GPU (mww-train hands it back to PyTorch); speech generation keeps it
    if stage not in ("generate", "check-clips", "conversational"):
        _tf_off_gpu()
    if stage == "generate":
        if synth.complete(p):
            return {"skipped": "all clips present"}
        return synth.run(p, hw.tts_devices(), hw.tts_batch(), log=say)
    if stage == "check-clips":
        return clipcheck.run(p, hw.tts_devices(), log=say)
    if stage == "real":
        if rounds.refresh_takes(p):  # device clips in use follow their takes as they are now
            say("device clips near device takes follow the takes as they are now (train or test)")
        real = RealData(p)
        return real.prepare() if real else {"skipped": "no real recordings"}
    if stage == "commonvoice":
        return commonvoice.prepare(p, log=say)
    if stage == "conversational":
        info = conversational.run(p, hw.tts_devices()[0], hw.tts_batch(), log=say)
        synth._free_gpu()
        return info
    if stage == "mww-features":
        mww.build_features(p, hw.workers(), log=say)
        return None
    if stage == "mww-train":
        info = candidates.train(
            p,
            p.path("logs", "mww-train.log"),
            device=mww.train_devices(hw.gpus, hw.ram_free_gb, mww.gpu_free_gb()),
            log=say,
        )
        if p.microwakeword.combine and info:
            try:
                ensemble.combine(p, log=say)
                info["combined"] = ensemble.note(ensemble.info(p) or {"candidates": []})
            except (RuntimeError, ValueError) as e:
                # the kept candidate is a whole model on its own: carry on with it
                say(f"warning: {e}; `wakesmith combine {p.name}` tries again")
                info["combined"] = f"failed: {e}"
        return info
    if stage == "oww-features":
        return oww.build_features(p, hw.workers(), log=say, device=oww.feature_device(hw.gpus))
    if stage == "oww-train":
        oww.train(p, log=say, device=oww.train_device(hw.gpus))
        return None
    if stage == "test":
        cv_test = p.path("commonvoice", "test")
        has_cv = p.uses_commonvoice and any(cv_test.glob("*.wav"))
        if not RealData(p) and not has_cv:
            return {"skipped": "no held-out recordings"}
        out = {}
        for kind, on in (("mww", p.microwakeword.enabled), ("oww", p.openwakeword.enabled)):
            if on and RealData(p):
                r = evaluate.score(p, kind, report_half=True)
                say(evaluate.format_table(r))
                out[kind] = r["table"]
            if on and has_cv:
                r = evaluate.score(p, kind, positives=cv_test, tag="cv", report_half=True)
                say("Common Voice speakers (never trained on): " + evaluate.format_table(r))
                out[f"{kind}-cv"] = r["table"]
        out.update(evaluate.score_combined(p, log=say))
        for kind in ("mww", "oww"):  # side by side with the version on the devices, in one sentence
            if kind in out:
                try:
                    v = verdict.compare(p, kind, log=say)
                    if v and v.get("sentence"):
                        say(v["sentence"])
                except Exception as e:  # noqa: BLE001 - a verdict is a convenience; the test itself stands
                    say(f"verdict ({kind}) skipped: {e}")
        return {"results": "results/*.json"} if out else None
    if stage == "export":
        try:
            files = export.export(p)
        except ValueError as e:  # an older combined model too big for devices: the kept candidate
            say(f"warning: {e}; exported the kept candidate instead")
            files = export.export(p, combined=False)
        return {"files": [str(f) for f in files]}
    raise ValueError(f"unknown stage {stage}")
