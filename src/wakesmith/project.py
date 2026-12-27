"""A wakesmith project: one wake word, one folder.

<project>/project.yaml holds every setting; everything else in the folder is generated:
  clips/<split>/clip_NNNNNN.wav   synthetic speech (positive_train, positive_test, negative_train,
                                  negative_test)
  real/{train,test}, real_neg/{train,test}   prepared real recordings
  conversational/                  everyday sentences (sentences.txt) and their clips (experimental)
  review/                          review-page list and verdicts
  mww/, oww/                       features, training runs, trained models
  export/                          what you copy to your devices
  state.json, logs/                stage status and logs
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from . import assets


def projects_home() -> Path:
    return Path(os.environ.get("WAKESMITH_PROJECTS", assets.home() / "projects"))


@dataclass
class Samples:
    positive: int = 25000  # synthetic clips of the wake phrase (training)
    negative: int = 25000  # synthetic sound-alike clips (training)
    positive_test: int = 2500
    negative_test: int = 2500
    # Whisper listens to the sound-alike clips and those it hears as the phrase itself are left out of
    # training (clipcheck.py): a voice that says "hey jarvus" exactly like "hey jarvis" teaches the model
    # to ignore its own wake word. Needs a GPU (~30 min for 27,500 clips on one card).
    check_negatives: bool = True
    # speech variety of the synthetic clips (phrase and sound-alikes alike): "standard", or "wide"
    # (experimental): slower speaking speeds as well (up to 1.7x as long) and each text also read with
    # punctuation ("hey, jarvis", "hey jarvis?", "hey... jarvis"), which changes its pauses and
    # intonation. Real calls are slower and more varied than the standard clips. New clips only:
    # clips already generated are kept
    variety: str = "standard"


@dataclass
class Real:
    positives: str = ""  # folder of wake-phrase recordings (optional labels.csv, HELDOUT.txt)
    negatives: str = ""  # folder of not-the-phrase recordings, ideally real false triggers
    copies: int = 3  # copies of each real positive in training (each augmented differently)
    negative_copies: int = 3
    # microWakeWord: 0 mixes real positives into the synthetic set; > 0 trains them as their own
    # set sampled at this weight (synthetic positives: 2.0), so a few dozen takes aren't drowned.
    sampling_weight: float = 2.0
    ignore_tail_s: float = 0.3  # ignore a device chime at the end of positive clips
    # microWakeWord: real not-the-phrase clips' sampling weight, and how much more a false trigger
    # on one costs than a missed call (a real false wake is worse than a synthetic one)
    negative_weight: float = 1.5
    negative_penalty: float = 3.0
    # microWakeWord: cut the quiet out of real clips before training (WebRTC voice detection, as
    # Wake Word Studio does), so a device's lead-in and tail don't teach the model silence
    trim_silence: bool = True
    # microWakeWord: augmentation of the real wake-phrase clips (experimental): "standard", or "clear"
    # (as microwakeword.positive_augmentation: background 5-10 dB under the phrase, more room echo,
    # less EQ and distortion). Real not-the-phrase clips keep "standard"
    augmentation: str = "standard"


@dataclass
class CommonVoice:
    enabled: bool = False  # real volunteer voices from Mozilla Common Voice (commonvoice.py)
    dataset: str = ""  # Common Voice 17.0 English folder; empty: <data>/common_voice_17
    train: bool = False  # also train on the non-test speakers' takes (test only otherwise)
    test_share: float = 0.4  # share of speakers kept aside for the "Common Voice speakers" test
    max_train: int = 1000  # cap on training takes, so real voices don't drown the synthetic set


@dataclass
class MicroWakeWord:
    enabled: bool = True
    steps: int = 20000
    # a second phase at a fifth of the learning rate (e.g. 30k + 10k steps)
    finetune_steps: int = 0
    # train this many and keep the one that does best on held-out real recordings (candidates.py);
    # runs of one recipe differ a lot, so 3 is worth its extra training time
    candidates: int = 1
    # with candidates > 1, also build one model that averages them all (ensemble.py): fewer false
    # triggers at the same calls caught, N times the size; scored as "mww-combined", and exported
    # instead of the kept candidate
    combine: bool = False
    # sampling weight of cut-off copies of the phrase and the sound-alikes, as negatives (0: off). An older
    # house model whose sound-alike clips were accidentally cut short fired less on look-alikes and caught
    # more far-away calls; this makes such clips on purpose (mww.cut_short)
    partial_weight: float = 0.0
    negative_class_weight: float = 20.0
    # also use the house's own room echoes (claps from "Record a room", <data>/rooms/*/claps) for the
    # room-echo augmentation, as often as the MIT impulse responses together (sessions.house_rirs)
    house_rirs: bool = False
    # sampling weight of the synthetic sound-alikes (synthetic positives: 2.0); raise it when
    # near-copies of the phrase ("hey jarvis is" for "hey jarvis") still fire
    adversarial_weight: float = 3.0
    cutoff: float = 0.9  # probability cutoff in the exported manifest (pick from test results)
    # Masking during training (SpecAugment: 2 stretches of up to 5 frames and 2 bands of up to 5
    # of the 40 features blanked per example), as Wake Word Studio trains: the model can't lean on
    # any one moment or pitch, which held up best on real calls
    spec_augment: bool = True
    # real speech (FLEURS, read sentences) as background noise as well as MUSAN, so talk in the room
    # doesn't sound new to the model
    speech_background: bool = True
    # quiet after the phrase in each training clip, in seconds (the model learns to fire this long
    # after the phrase ends): 0.10-0.21 fires 20-50 ms sooner than microWakeWord's 0.195-0.205
    min_trailing_s: float = 0.10
    max_trailing_s: float = 0.21
    # loudness range of each training clip, in dB (every set but positives with "clear" augmentation,
    # synthetic or real, which keep microWakeWord's -45 to 0).
    # microWakeWord's -45 to 0 made most clips very quiet, so quiet room sound leaned toward the phrase
    # (more false wakes 12 dB down); -12 to +6 went too far the other way (quiet calls missed); -24 to
    # +6 kept calls the same at both levels
    min_gain_db: float = -24.0
    max_gain_db: float = 6.0
    # best of N: also score each candidate's held-out not-the-phrase clips 12 dB quieter, and pass over
    # (for keeping and for combining) one that wakes by mistake clearly more there than at normal level:
    # over 1.25 times its own count and over 3 more. Runs of one recipe differ most in this
    # (candidates.QUIET_DB, QUIET_SLACK, QUIET_MIN_EXTRA)
    quiet_check: bool = True
    # augmentation of the synthetic positives: "standard" (as every other set: background up to 5 dB
    # louder than the phrase) or "clear" (experimental: background 5-10 dB under the phrase, more room
    # echo, less EQ and distortion, and each clip's quiet trimmed off first, so the quiet after the
    # phrase is min/max_trailing_s exactly). Another trainer's positives built that way were most of
    # its lead over wakesmith in one house's tests; the sound-alikes and real clips keep "standard"
    positive_augmentation: str = "standard"
    # Feature frontend of the devices the model is for, used by `wakesmith test` and review:
    # "tflm" (ESPHome, microWakeWord's own runtime) or "zserge" (zserge/microwakeword, pure Go).
    frontend: str = "tflm"


@dataclass
class OpenWakeWord:
    enabled: bool = True
    steps: int = 50000
    layer_dim: int = 128
    blocks: int = 2
    # Starting weight of negatives (doubled after a phase while the false-trigger rate on the
    # validation set is above target). Tuned on real held-out clips: 3000, LiveKit's setting,
    # suppressed recall to ~14% once the features use the runtime's int16 scale; 100 -> 400 worked.
    max_negative_weight: float = 100.0
    # copies of each real positive and real not-the-phrase window in openWakeWord's training (each
    # augmented differently); microWakeWord's are real.copies / real.negative_copies
    real_copies: int = 10
    real_negative_copies: int = 5
    target_fp_per_hour: float = 0.1
    threshold: float = 0.5


@dataclass
class Conversational:
    # Experimental: everyday sentences that brush against the phrase ("can you help him" for "help
    # help"), written by an AI assistant on an OpenAI-compatible server, spoken by the synthetic voices
    # and trained as not-the-phrase clips (conversational.py). Number of clips; 0: off.
    clips: int = 0
    llm_url: str = ""  # empty: $WAKESMITH_LLM_URL, else http://127.0.0.1:8080
    model: str = ""  # empty: $WAKESMITH_LLM_MODEL, else whatever the server runs
    weight: float = 1.0  # microWakeWord sampling weight of these clips (synthetic positives: 2.0)


@dataclass
class Devices:
    # Device clips brought in by `wakesmith clips sync` (clipsync.py): the folder a puller fills with
    # <device>/.../<clip>.wav + <clip>.json, and the start of the sidecar "model" the clips must have
    # (the word's model on the devices, e.g. hey_jarvis; empty: every clip). Empty source: no sync.
    source: str = ""
    model_prefix: str = ""
    since: str = ""  # ISO time: only clips from then on (e.g. when the current model went live)
    # sync this word soon after the device upload stores a clip it takes (arrival.py), not only daily
    on_arrival: bool = True
    # takes recorded on a device (takes.py), a run at a time: "alternate" holds the first run out
    # as a test set (every capture kept, so misses count honestly), trains on the next, and so on;
    # "train" or "test": every run
    takes: str = "alternate"
    # deleting a device clip also removes its original, when this word syncs from the Device upload
    # folder (wakesmith wrote those files; any other folder is only read) and no other word needs it
    remove_originals: bool = False
    # clips where Whisper heard the whole phrase are labeled "the phrase" by themselves, as the clear
    # "not the phrase" ones always are (marked "auto" so they can be found and changed). Off by
    # default: a TV or speaker saying the phrase isn't a call, and only a person hears the difference
    auto_label_phrase: bool = False


@dataclass
class Project:
    name: str
    phrase: str
    label: str = ""
    # Projects of one phrase are versions of one wake word (see family): v1, v2, ... in the order they
    # were made, with a short note on what that version tried. The folder name stays as it was.
    version: int = 0
    note: str = ""
    created: float = 0.0  # when the project was made (seconds since the epoch); 0: older projects
    negatives: list[str] = field(default_factory=list)  # sound-alike phrases to reject
    positive_spellings: list[str] = field(default_factory=list)  # extra spellings of the phrase
    # how speech recognition writes the phrase when it differs (a phrase spelled the way it sounds, e.g.
    # "hey hanoomahn", is written "hey hanuman"): only to find the phrase in transcripts, never voiced
    written_as: list[str] = field(default_factory=list)
    tts_models: list[str] = field(default_factory=lambda: ["libritts-high", "libritts-r-medium"])
    language: str = "en"  # see languages.py; anything but English is experimental
    samples: Samples = field(default_factory=Samples)
    real: Real = field(default_factory=Real)
    commonvoice: CommonVoice = field(default_factory=CommonVoice)
    microwakeword: MicroWakeWord = field(default_factory=MicroWakeWord)
    openwakeword: OpenWakeWord = field(default_factory=OpenWakeWord)
    conversational: Conversational = field(default_factory=Conversational)
    devices: Devices = field(default_factory=Devices)
    data_profile: str = "personal"
    hardware: dict[str, Any] = field(default_factory=dict)  # overrides for auto-detected settings
    dir: Path = field(default=Path(), repr=False, compare=False)

    @property
    def display(self) -> str:
        return self.label or self.phrase.title()

    @property
    def heard_forms(self) -> list[str]:
        """Every way a transcript can write this phrase."""
        return [self.phrase, *self.positive_spellings, *self.written_as]

    @property
    def title(self) -> str:
        """The name the page shows: the wake word plus its version ("Hey Jarvis v3"). Exported models
        carry `display` only: a device names the phrase, not the version."""
        return f"{self.display} v{self.version}" if self.version else self.display

    @property
    def uses_commonvoice(self) -> bool:
        """Common Voice is on for this word: the set wakesmith downloads is English, so never for others."""
        return self.commonvoice.enabled and self.language == "en"

    @property
    def family(self) -> str:
        """The wake word this project is a version of: every project of the same phrase and language
        (a German "computer" is not a version of the English one). English keeps the bare slug; other
        languages add "__<code>", which no slug contains (an English "hey de" stays apart from a German
        "hey")."""
        return slug(self.phrase) + ("" if self.language == "en" else f"__{self.language}")

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in asdict(self).items() if k != "dir"}
        tmp = self.dir / "project.yaml.tmp"  # replaced in one step: a reader never sees half a file
        tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        tmp.replace(self.dir / "project.yaml")

    # -- stage state -----------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        p = self.path("state.json")
        return json.loads(p.read_text()) if p.exists() else {}

    def set_state(self, **kv: Any) -> None:
        s = self.state()
        s.update(kv)
        tmp = self.path("state.json.tmp")
        tmp.write_text(json.dumps(s, indent=1))
        tmp.replace(self.path("state.json"))


_SPELL_OUT = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def slug(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKD", text.lower().translate(_SPELL_OUT))  # é -> e + accent
    return (
        re.sub(r"[^a-z0-9]+", "_", text.encode("ascii", "ignore").decode()).strip("_")
        or "wake_word"
    )


def _build(cls, data: dict):
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        v = data[f.name]
        default = f.default_factory() if callable(f.default_factory) else None  # type: ignore[misc]
        kwargs[f.name] = _build(type(default), v) if is_dataclass(default) else v
    return cls(**kwargs)


def load(where: str | Path) -> Project:
    """A project by folder, project.yaml path, or name under projects_home()."""
    p = Path(where).expanduser()
    if p.name == "project.yaml":
        p = p.parent
    if not (p / "project.yaml").exists() and not p.is_absolute():
        p = projects_home() / str(where)
    data = yaml.safe_load((p / "project.yaml").read_text(encoding="utf-8"))
    # saved before openWakeWord had its own real-clip copies: it keeps the ones it trained with
    real, ow = data.get("real") or {}, data.get("openwakeword")
    if isinstance(real, dict) and isinstance(ow, dict):
        for old, new in (("copies", "real_copies"), ("negative_copies", "real_negative_copies")):
            if new not in ow and old in real:
                ow[new] = real[old]
    proj = _build(Project, data)
    from . import languages

    languages.get(proj.language)  # ValueError for a hand-edited code: it goes into folder names
    proj.dir = p.resolve()
    return proj


def create(phrase: str, name: str | None = None, where: Path | None = None, **kw: Any) -> Project:
    proj = Project(name=name or "", phrase=phrase.strip(), **kw)
    proj.name = proj.name or proj.family
    if "tts_models" not in kw:
        from . import languages

        proj.tts_models = list(languages.get(proj.language).tts_models)
    if (
        where is None
    ):  # a new version of a wake word that already has some: the next number, its name
        kin = [p for p in all_projects() if p.family == proj.family]
        if kin:
            assign_versions(kin)
            proj.version = max(p.version for p in kin) + 1
            if not name and (projects_home() / proj.name).exists():
                base, k = f"{proj.family}_v{proj.version}", 1
                proj.name = base
                while (projects_home() / proj.name).exists():
                    k += 1
                    proj.name = f"{base}_{k}"
            m = re.fullmatch(r"(.*?)\s*\((.*)\)", proj.label)
            if m and not proj.note and " " in m.group(2):
                proj.note = m.group(2)
            proj.label = kin[-1].label  # the name belongs to the wake word, not to one version
    if where is None and not name and (projects_home() / proj.name).exists():
        base, k = proj.name, 2  # a folder of another wake word has the name (an older German one)
        while (projects_home() / f"{base}_{k}").exists():
            k += 1
        proj.name = f"{base}_{k}"
    proj.created = proj.created or time.time()
    proj.dir = (where or projects_home() / proj.name).resolve()
    if (proj.dir / "project.yaml").exists():
        raise FileExistsError(f"{proj.dir} already has a project")
    proj.save()
    return proj


def project_files(home: Path | None = None) -> list[Path]:
    """Every project.yaml under the projects folder, except folders starting with "." (a version still
    being made, versions.create). Every listing of projects goes through here."""
    home = home or projects_home()
    found = sorted(home.glob("*/project.yaml")) if home.exists() else []
    return [f for f in found if not f.parent.name.startswith(".")]


def all_projects() -> list[Project]:
    out = []
    for f in project_files():
        try:
            out.append(load(f.parent))
        except (OSError, ValueError, TypeError):
            continue
    return out


def created(p: Project) -> float:
    """When the project was made: as saved at creation, else (older projects) its oldest top-level
    entry (project.yaml itself is rewritten)."""
    if p.created:
        return p.created
    times = [
        e.lstat().st_mtime for e in p.dir.iterdir() if e.name not in ("project.yaml", "state.json")
    ]
    return min(times, default=p.path("project.yaml").stat().st_mtime)


def _job_note(p: Project) -> str:
    """The note in the last run's title, "train real -> export (hh3: + soft takes)" -> "+ soft takes"."""
    try:
        title = json.loads(p.path("job.json").read_text()).get("title", "")
    except (OSError, ValueError):
        return ""
    m = re.search(r" \((.*)\)$", title)
    return re.sub(r"^[\w.-]+:\s*", "", m.group(1)) if m else ""


def assign_versions(projects: list[Project]) -> list[Project]:
    """Give every project without a version one, per wake word: v1, v2, ... in the order they were
    made, after any already numbered. Older labels like "Hey Jarvis (round 3 + everyday sentences)" become
    the word's own name plus that note; a bare code ("(c3)") gives way to the last run's description.
    Saved, so numbers never shift when a version is deleted. Returns the projects that changed."""
    changed = []
    by_word: dict[str, list[Project]] = {}
    for p in projects:
        by_word.setdefault(p.family, []).append(p)
    for kin in by_word.values():
        kin.sort(key=created)
        plain = [p.label for p in kin if p.label and "(" not in p.label and "_" not in p.label]
        name = plain[0] if plain else kin[0].phrase.title()
        n = max((p.version for p in kin), default=0)
        for p in kin:
            if p.version:
                continue
            n += 1
            m = re.fullmatch(r"(.*?)\s*\((.*)\)", p.label or "")
            note = ""
            if m and m.group(1) == name and " " in m.group(2):
                note = m.group(
                    2
                )  # "(c3 + everyday sentences)"; a bare code like "(c3)" says nothing
            p.version, p.note, p.label = n, p.note or note or _job_note(p), name
            p.save()
            changed.append(p)
    return changed


def size_bytes(p: Project) -> int:
    return sum(f.stat().st_size for f in p.dir.rglob("*") if f.is_file() and not f.is_symlink())


def dependents(p: Project) -> list[str]:
    """Other projects that use files inside p's folder: synthetic clips linked from it (versions share
    them), or a recordings folder in it chosen as their real recordings."""
    from . import archive  # every symlink a project holds (clips, features, prepared recordings)

    d = p.dir.resolve()
    inside = lambda x: x == d or d in x.parents
    linked = {n for k, names in archive.links().items() if inside(Path(k).resolve()) for n in names}
    out = []
    for q in all_projects():
        if q.dir.resolve() == d:
            continue
        links = [q.path(s) for s in ("clips", "conversational") if q.path(s).is_symlink()]
        folders = [Path(v).expanduser() for v in (q.real.positives, q.real.negatives) if v]
        if q.dir.name in linked or any(inside(x.resolve()) for x in links + folders):
            out.append(q.title)
    return out


def delete(p: Project) -> int:
    """Remove a project's folder (generated clips, features, recorded takes, models) and return the
    bytes freed. Folders of recordings the project only points to are not touched."""
    d = p.dir.resolve()
    if not (d / "project.yaml").is_file() or d == projects_home().resolve() or len(d.parts) < 4:
        raise ValueError(f"{d} doesn't look like a wakesmith project folder")
    users = dependents(p)
    if users:
        raise ValueError(
            f"{', '.join(users)} use{'s' if len(users) == 1 else ''} files in {p.title} (its synthetic voices "
            "or recordings): delete those first, or archive this one instead"
        )
    freed = size_bytes(p)
    shutil.rmtree(d)
    return freed
