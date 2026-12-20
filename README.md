# wakesmith

![wakesmith: forge your own wake word](docs/images/banner.jpg)

Train your own wake word ("hey jarvis", "computer", anything) for **ESPHome / Home Assistant Voice
devices (microWakeWord)** and **openWakeWord**, from synthetic speech plus real voices: your own
takes, recorded right in the browser, clips your devices saved, and volunteers from Mozilla Common
Voice. It detects your hardware and sets itself up for Intel Arc, NVIDIA, Apple silicon, AMD
(experimental) or a plain CPU, and runs every heavy stage on the GPU when there is one. Everything
runs locally, from a web page or the command line.

wakesmith is free for noncommercial use under the [PolyForm Noncommercial License](#licensing): use
it, change it and share it, as long as no one makes money from it.

What makes it different:

- **Real voices, made easy.** Record takes in the browser (near, far, quiet, TV on) with a level
  meter and speaker names, point it at folders of clips your devices saved, or add thousands of
  real strangers from Common Voice for common words. Some takes are always kept aside, so the test
  is honest.
- **Honest numbers.** Every model is scored on recordings it never trained on, the way the device
  runs it (ESPHome's audio front end, or openWakeWord's runtime), and every run is kept so you can
  compare them side by side before you pick a cutoff.
- **Fast on a GPU, including Intel Arc.** Synthetic speech, feature building and training for both
  model types run on the GPU: a full-size model in about 15 minutes on an RTX 5060 Ti, where the
  original tools took about an hour ([Speed](#speed)). As far as we
  know, it is the only trainer that uses Intel GPUs. It also runs on a CPU alone.
- **No cloud, no Colab, no notebooks.** One install, one command, one page in your browser.

> Looking for the earlier LiveKit-based recipe? It's tagged
> [`v0.1`](https://github.com/HuskerMinion/wakesmith/tree/v0.1).

**Contents:** [Quick start](#quick-start) · [How it works](#how-it-works) · [Real voices](#real-voices) · [Testing on a device's own engine](#testing-on-a-devices-own-engine) · [Second-stage verifier](#second-stage-verifier) · [Where the models run](#where-the-models-run) · [Other languages](#other-languages-experimental) · [Results from one household](#results-from-one-household) · [Speed](#speed) · [Hardware](#hardware) · [Status](#status) · [Licensing](#licensing)

## Quick start

**You need:** Linux, Windows 11 with WSL2, or macOS · Python 3.10-3.12 (TensorFlow and microWakeWord's
dependencies have no packages for newer ones; uv fetches 3.12 for you) · 16 GB of RAM (microWakeWord's
training holds its negative sets in memory) · 50 GB of free disk (setup downloads about 25 GB) plus
about 20 GB per project while it trains · `espeak-ng` and `git`. A GPU is optional: Intel Arc, NVIDIA,
Apple silicon (training runs on its GPU, see [Status](#status)) or AMD (experimental).

Download the newest `wakesmith-<version>-py3-none-any.whl` from the
[Releases page](https://github.com/HuskerMinion/wakesmith/releases), then in that folder:

```bash
sudo apt install espeak-ng git          # Debian/Ubuntu; espeak-ng phonemizes the TTS text
# macOS instead: brew install espeak-ng git
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv, if you don't have it; then open a new shell
uv tool install --python 3.12 ./wakesmith-<version>-py3-none-any.whl
wakesmith setup                         # right PyTorch for your GPU; downloads ~25 GB of data
wakesmith serve                         # then open http://localhost:8765/
```

### Updating

Press **Update** on the Hardware page when a new version is out: wakesmith downloads the wheel from the
Releases page, checks it against the sha256 GitHub lists, installs it next to your PyTorch and restarts
itself (it waits while anything is training or queued; if it can't restart by itself, the page says to
start it again). To see that a new version is out it asks GitHub when you open the page, about twice a
day; turn that off on the same page. By hand: run `uv tool install --python 3.12` on the newer wheel
with `--force`, then `wakesmith setup` again: that reinstall starts a fresh environment without PyTorch,
and setup puts the right build back (the data stays).

### From another computer or a phone

Run `wakesmith serve --host 0.0.0.0` and open the link it prints (it carries an access token, which
stays the same between restarts); keep it to your LAN. Recording in the browser needs the microphone,
which browsers only allow on localhost or HTTPS: add `--https` (a self-signed certificate; accept the
browser's warning once). Changes are refused from pages of other sites, so behind a reverse proxy keep
the Host header as the browser sent it.

### Windows (WSL2)

Use WSL2 (Ubuntu) and run the same commands inside it. NVIDIA's Windows driver gives WSL2 CUDA, and
wakesmith finds the card through `nvidia-smi` there (tested on an RTX 5060 Ti). The page then opens in
your Windows browser at the printed link. In the NVIDIA Control Panel, set Manage 3D Settings > **CUDA -
Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**: otherwise a job that runs out of video memory
spills into system memory, slows until Windows resets the GPU, and can freeze the PC. If something else
on Windows already uses port 8765, add `--port 8780`. Give the Linux VM enough memory too (see
[Hardware](#hardware)).

### Disk space and archiving

Archiving a project you aren't training (`wakesmith archive PROJECT`, or Hardware > Storage) removes
what training makes again by itself, mainly its features, and keeps recordings, results and models; the
next Train rebuilds the features first. `wakesmith storage` lists what each project uses and could free.
Projects idle for 14 days are archived automatically (setting on the Storage panel, 0 = off), except
those with a model marked offered or live; synthetic clips are only removed on request (`--clips`), and
never while another project links to them.

### One run at a time

One training run uses the whole machine, so runs go one at a time. While one is running, the Train
button of another wake word reads **Queue this run**: queued runs start one after another, in the order
shown in the Queue panel (Wake words and Training pages), also while `wakesmith serve` is stopped. When
a run finishes, fails or is stopped, the page shows a notice the next time you look at it; **Tell me
when runs finish** in the Queue panel adds a desktop notification.

## How it works

![Your wake words](docs/images/dashboard.png)

1. **What is it for?** Pick ESPHome voice satellite, Home Assistant (openWakeWord), an Echo-style
   or other device, or "just trying it out". That sets the model type, the export and the defaults.
2. **The phrase.** Type it, *Hear it* in a synthetic voice, and get a list of sound-alikes the
   model must learn to ignore ("commuter" for "computer"). The page warns about phrases that are
   too short, too long, or everyday words.

   ![New wake word](docs/images/new-wake-word.png)

3. **Real voices** (optional, and the biggest gain): record takes here, add folders, or Common Voice.
4. **Train.** Live progress for every stage, with the time left measured on your machine and live RAM
   and GPU memory. A Quick test takes about 8 minutes with a GPU and 20 on six CPU cores; a Standard
   model about 15-30 minutes with a GPU (15 on an RTX 5060 Ti). A Standard run (the page's size; a
   project made with `wakesmith new` trains one, see [Settings](#settings)) trains three microWakeWord
   candidates (side by side, one per card, with two or more GPUs and the free memory for them; an NVIDIA
   card with under 5 GB free is left alone) and keeps the one that catches the most of half of your
   held-out recordings at a matched number of false triggers (each candidate at its own cutoff for a few
   false-trigger budgets, from 0.4% to 4% of the other clips: runs of one recipe differ a lot, and at
   one fixed cutoff the seed that scores lowest overall always looks best), passing over candidates that
   typically fire before the phrase ends while another is left; its results come from the other half,
   which played no part in choosing, so the choice doesn't flatter them. Once that half holds at least 8
   held-out takes recorded on a device (*Takes recorded on a device*), takes caught are counted on those
   alone: a run recorded on purpose keeps every call, while device clips are only the calls the old
   model caught. The test shows them as their own set. Start another run while one is going and it waits
   in the queue; finished and failed runs show a notice, in the browser too if you allow it.

   ![Training progress](docs/images/training.png)

   **Listening check.** A sound-alike one letter away from the phrase ("hey jarvus" for "hey
   jarvis") is often spoken exactly like the phrase by a synthetic voice, and trained as "not the
   phrase" it teaches the model to ignore its own wake word. So before the features, Whisper listens
   to every sound-alike take and leaves out those whose whole transcript is the phrase; one that only
   contains it ("hey jarvis is") stays. In a test on one wake word Whisper heard 7% of them as the
   phrase; three models trained without those caught 71-76% of real calls at up to 3 false triggers,
   against 41-71% for three trained with them, with the same or fewer false triggers in hours of
   talk. It needs a GPU and Whisper's first download (without them it's skipped and tried again on the
   next run) and takes about half an hour for a Standard set on
   one card, once: the clips stay checked for retrains and new versions. The Training page shows how
   many were left out; turn it off with `check_negatives: false` under `samples:` in `project.yaml`.

   **Training recipe.** microWakeWord models train with the changes that held up best on real calls in a
   side-by-side test of recipes (wakesmith's earlier one, Wake Word Studio's, and another community
   trainer's settings): masking (SpecAugment: two short stretches and two narrow bands blanked in each
   example, so the model can't lean on any one moment or pitch), a little more EQ, pitch and color
   noise, a gain sweep inside some clips, real read speech
   ([FLEURS](https://huggingface.co/datasets/google/fleurs)) as background as well as MUSAN, and
   0.10-0.21 s of quiet after the phrase, so the model fires 20-50 ms sooner. Real clips are trained as
   their own set (3 copies, weight 2.0), real false triggers weigh 1.5 and cost 3x a missed call, and
   both have their quiet cut out first (WebRTC voice detection). On one household's real calls (97 calls
   and 447 other clips its devices saved), the middle of 8 candidates caught 24 calls at up to 5 false
   wakes with the earlier recipe and 45-56 with this one (four runs), and 58 against 70-75 at up to 20.
   Each piece is a `project.yaml` setting (`microwakeword: spec_augment, speech_background,
   min_trailing_s, max_trailing_s`; `real: copies, negative_copies, sampling_weight, negative_weight,
   negative_penalty, trim_silence`); openWakeWord keeps its own real-clip copies (`openwakeword:
   real_copies` 10, `real_negative_copies` 5, as before). New wake words get them all; a wake word made
   with an earlier wakesmith keeps the real-clip copies (and microWakeWord's weight) saved in its
   `project.yaml`, for both model types (`real:` for microWakeWord, `openwakeword:` for openWakeWord),
   and gets the rest on its next training run. Experimental: `positive_augmentation: clear` under
   `microwakeword:` gives the synthetic phrase clips their own, lighter augmentation (background 5-10 dB
   under the phrase, more room echo, less EQ and distortion, the quiet before and after each clip
   trimmed first); `standard` (the default) treats them like every other set; `augmentation: clear`
   under `real:` does the same for your real wake-phrase clips. `variety: wide` under `samples:`
   (experimental) generates slower speech as well and reads each phrase with punctuation ("hey, jarvis",
   "hey jarvis?"), for pauses and intonation closer to real calls; it applies to clips generated from
   then on: for a project whose clips are made already, train again from the first stage (*Generate*) to
   use it.
5. **Results and export.** Caught and false triggers at every cutoff, broken down by test set (your
   recordings, device clips, sound-alikes...) so a weak spot shows even when the totals look fine, every
   run side by side, then a `.tflite` with its manifest for ESPHome (plus a YAML snippet) and/or an
   openWakeWord `.tflite`. The Models list keeps every exported model with its checksum, cutoff and
   numbers; mark one offered or live as it moves to your devices.

   **Misses hide.** A false wake is loud; a missed call is silent (the person just says it again),
   and device clips only hold calls a model fired or nearly fired on. A test made mostly of device
   clips counts the misses short, and a recipe tuned on it can look better than it is. Results says
   so when that's the case; takes from *Record a room* (the phone hears every call) give a fair
   count.

   **Combined model.** A Standard run trains three microWakeWord candidates; wakesmith can also average
   them into one model (Advanced: "Combine the candidates", or `wakesmith combine PROJECT`). Runs from
   different seeds make different mistakes, so averaging can smooth them out; whether it helps depends
   on the round. On one household's held-out recordings, allowing the same 5 false triggers, one set of
   candidates combined caught 21 takes said nearby, 144 said far away and 186 said over TV, against 18,
   123 and 163 for the best single candidate; another round's combined model did no better than its best
   single one. So check it on Results before choosing it. It is tested next to the single model there,
   about 3x the size with 3x the tensor arena, and uses only the operator types a single model uses
   (`wakesmith export PROJECT --combined`). Some device runtimes load at most 256 operators per model,
   about 3 candidates' worth, so wakesmith combines at most the kept candidate and the next 2 best by
   default and refuses a combined model over that. A new Standard run keeps the previous round's
   candidates (their weights, models and recipe, a few hundred KB each) and combined model in
   `mww/*.previous`; `wakesmith combine PROJECT --previous` combines that round.

![Results: the cutoff in everyday terms, and every run side by side](docs/images/compare.png)

There is also a Help page in the app, and every step works from the command line:

```bash
wakesmith doctor                        # hardware, settings, downloaded data and licenses
wakesmith suggest "hey jarvis"          # sound-alikes the model should learn to ignore
wakesmith new "hey jarvis" --positives ~/rec/wake --negatives ~/rec/false
wakesmith train hey_jarvis              # resumable: generate check-clips real commonvoice conversational
                                        #   mww-features mww-train oww-features oww-train test export
wakesmith test hey_jarvis               # held-out results table
wakesmith test hey_jarvis --kind mww --model other.tflite   # score any model file the same way
wakesmith export hey_jarvis --cutoff 0.9
wakesmith combine hey_jarvis            # one model averaging the best-of-N candidates
wakesmith combine hey_jarvis --previous # ... or the previous round's candidates
wakesmith review hey_jarvis             # recordings the model disagrees with (label mistakes)
wakesmith train hey_jarvis --from real  # retrain after recordings or labels changed
wakesmith version hey_jarvis --note "more far takes"   # the next round (see Versions)
wakesmith commonvoice-count "computer"  # how many Common Voice takes say it
wakesmith archive hey_jarvis --dry-run  # what archiving would free; `wakesmith storage` for all
wakesmith setup --no-data               # PyTorch only; `wakesmith download [NAMES]` fetches data later
```

Device clips have `wakesmith clips ...` and room recordings `wakesmith room ...` (see
[Real voices](#real-voices)); `wakesmith bench` compares models on a device's own engine (see
[Testing on a device's own engine](#testing-on-a-devices-own-engine)).

### Settings

Projects live in `~/.local/share/wakesmith/projects/<name>/`, one folder each, with all settings in
`project.yaml`. The page sets the common ones; a few you set in the file (`microwakeword.candidates`
below means `candidates:` under `microwakeword:`):

| Setting | Default | What it does |
|---|---|---|
| `microwakeword.candidates` | 1 (3 for the page's Standard size) | candidates trained per run; the best is kept, and up to 3 can be combined |
| `microwakeword.steps` | 20000 | training steps |
| `microwakeword.cutoff` | 0.9 | the cutoff in the exported manifest (`wakesmith export --cutoff` sets it) |
| `microwakeword.frontend` | `tflm` | the audio front end candidates are picked and tested on (`tflm` or `zserge`) |
| `openwakeword.threshold` | 0.5 | the threshold for the openWakeWord export |
| `samples.positive`, `samples.negative` | 25000 each | synthetic clips for training (2500 each for the test) |
| `samples.check_negatives` | true | the listening check (above) |
| `real.ignore_tail_s` | 0.3 | seconds ignored at the end of each real wake clip (a device's chime) |
| `commonvoice.train`, `test_share`, `max_train` | false, 0.4, 1000 | Common Voice takes in training, the share of speakers kept for the test, and a cap |
| `devices.auto_label_phrase` | false | *Label clear calls by themselves* (see Device clips) |

Environment variables: `WAKESMITH_HOME` moves the downloaded data (default
`~/.local/share/wakesmith`) and `WAKESMITH_PROJECTS` the projects (default `<home>/projects`);
`WAKESMITH_CPU=1` is `--cpu` for every command; `WAKESMITH_MAX_JOBS` allows more than one run at once
(default 1); `WAKESMITH_LLM_URL`, `WAKESMITH_LLM_MODEL` and `WAKESMITH_LLM_KEY` set the AI assistant's
server; `WAKESMITH_EXPERIMENTAL_LANGUAGES=1` turns on German; `WAKESMITH_DEVICE_ENGINE` is the bench's
engine. The tuning ones (`WAKESMITH_TTS_BATCH` and others) are under [Hardware](#hardware).

### AI assistant (optional)

Point wakesmith at a language model you run yourself (llama.cpp, Ollama, LM Studio, vLLM: anything
with an OpenAI-style `/v1/chat/completions`) on the Hardware page, and it helps in three places.
It is off until you turn it on; nothing is sent anywhere else, and audio never is.

- **Why it stopped** (Training): wakesmith's own checks always name the common failures (out of
  memory, disk full, a GPU runtime problem, a missing download); *Explain this failure* sends the
  failed stage's log lines to your model for a plain-language cause and what to try.
- **Advice** (Results): your results table goes to the model, which suggests a cutoff, whether to
  ship, and what to record next. It only advises, and shows the numbers it was given.
- **Everyday sentences** (experimental, off): the model writes ordinary sentences that use words of
  your phrase without saying it ("can you hand Jarvis the dishes" for "hey jarvis"); the synthetic
  voices speak them as not-the-phrase clips. Set the number of clips on the Training page.

## Real voices

Synthetic speech gets you a working model. Real voices from the rooms your devices sit in are what
make it good, and they are the only honest test.

**Record in the browser.** Real voices > Record here: a prompt for each take (close, across the room,
TV on, quietly...), a level meter, automatic stop when you finish, a name per speaker, and every
fourth take kept aside for testing (switch any take between train and test). The microphone is
recorded raw, without echo canceling or automatic gain, closer to what a device hears.

![Recording takes in the browser](docs/images/record.png)

**Record a whole room.** With several wake words you don't have to open each one: *Record a room*
makes one recording for all of them. Name the room and who's speaking, tick the wake words, put the
phone next to the device and press Start. Then follow the script on the page (it can be printed):
ten seconds of quiet, three claps from the middle of the room, then each wake word three times from
each spot, saying the spot out loud first ("across the room"). The page keeps the screen on and
uploads the audio every ten seconds, so nothing is lost if it closes. After Stop, wakesmith finds the
takes, transcribes them with Whisper (on the GPU unless a training run is using it) and guesses what
each one is; you listen, fix the guesses and press *Send to the wake words*. Each take goes to its own
wake word with the room and spot as its condition, every fourth one kept aside for testing; room
sound and other talk go to every wake word as not-the-phrase clips. One wake word is never used as
a not-the-phrase clip for another. The claps become this house's own room echoes: turn on *Use this
house's room echoes* on a wake word's Training page (`microwakeword.house_rirs`) and training mixes
them in as often as the standard set. Sending twice adds nothing twice. From the command line:
`wakesmith room list|split|send`.

**Folders.** Clips your devices saved, or any WAV files (other rates and stereo, such as 44.1 kHz
recordings, are converted to 16 kHz mono as they are read):

```
my_positives/
  labels.csv     optional: a "file" column (paths relative to this folder); other columns show on
                 the review page
  HELDOUT.txt    optional: one path per line. Never trained on: these are what you're scored on
  kitchen/clip-0001.wav ...   any length, any subfolders
```

The best negatives are what fooled an earlier model: have your current wake word engine save a few
seconds of audio whenever it scores above a low threshold, then label those clips. **Hold out whole
days, not random clips:** clips from one day share voices, noise and even the same utterance caught
twice, so a random split flatters the score.

**Mozilla Common Voice** (CC0) for phrases made of common words. wakesmith finds the takes whose
transcript contains your phrase, cuts the phrase out with forced alignment, and splits them by
speaker: 40% of the speakers are a test set it never trains on, and you can add the rest to
training. `wakesmith commonvoice-download` fetches Common Voice 17.0 English (about 47 GB, once);
the first training run with it cuts the phrase out (about 10 minutes), later runs reuse the cuts.
Single common words have plenty ("computer": 1,216 takes from 859 speakers); two-word wake phrases
usually have none, and the page tells you so.

![Common Voice takes for a phrase](docs/images/common-voice.png)

**Device clips: the next round.** The best negatives are what fooled the current model, and devices that
save a clip when they fire collect them for you. Real voices > Device clips imports a folder of such
clips (a `.json` next to each with `at`, `device`, `model`, `score` is read) and transcribes them with
Whisper in the background (installed with wakesmith; faster-whisper, Home Assistant's engine, is used
when it's installed). Then:

- **Clear false alarms label themselves.** A clip whose transcript has none of the phrase's words is
  labeled "not the phrase". If the model fired on it, it waits instead (a call is often written down as
  "Yeah." or "Okay."), unless Whisper, listening again, clearly hears no call; then it is labeled "not
  the phrase" and marked *auto*.
- **The rest wait under *Listen*,** because only a person can tell a call from the TV saying the phrase.
  *Listen* puts the most useful first: clips where Whisper and the model disagree (Whisper heard the
  phrase in a near miss, or only part of it in a wake), then those nearest the cutoff; a sound another
  device saved too comes last, since hearing the first usually settles it. *Quick check* plays them one
  at a time in that order (Y the phrase, N not the phrase, L leave out).
- **Whisper listens again.** For a clip where Whisper heard only part of the phrase, it listens again
  for the phrase itself, which tells a call it wrote down as "Yeah." from talk. Where it is sure, the
  clip shows *Whisper listened: the phrase?* (or not the phrase), and Enter accepts that in Quick check;
  it is only a suggestion until you do. Tried on one two-word phrase's clips a person had labeled, about
  60% of these clips got a suggestion, and 98-99% of those agreed with the person. A sync also listens
  again to unclear clips from before 0.4.15; *Listen again to N unclear clips* (where Transcribe is)
  does it for a word without a sync folder.
- **Label clear calls by themselves** (under *Sync automatically*, off by default): clips where Whisper
  heard the whole phrase are labeled "the phrase" too, marked *auto*, including those waiting when you
  turn it on. Use it only where no TV or speaker in the house says the phrase. `wakesmith clips accept
  PROJECT --phrase` does it once.
- **Your labels stay yours.** A label you set replaces an *auto* one; a label you clear by hand stays
  cleared, and that clip waits for you. Transcribe (`clips transcribe`) labels the clear clips just as a
  sync does.

Each clip shows what the device saved it as (wake, near miss, mistake, noise) and its file name (the
full path to the original on hover). With clips from more than one device, *Device* narrows the list
(and Quick check) to one, and *Saved as* to one kind. *Deleted clips* lists the ones deleted, with the
original's path and whether it was removed. The trash button (press twice; not while the word is
training or syncing) deletes a clip for good: it leaves training at once, and the next import or sync
skips it. The scissors button trims one: drag where it starts and ends, play the part kept, save. The
clip itself stays whole; *Use the labeled clips* trains and tests on the part kept, so press it again
after trimming clips it already used. Then choose where the held-out days start (a clip saved within a
minute of a take recorded on the device goes the way that take goes), *Use the labeled clips* (not while
a job of the word runs: it says so, use it after), and *Retrain from recordings*, or let *New version*
do all of that (below).
From the command line:
`wakesmith clips import|transcribe|accept|status|apply PROJECT ...`.

To keep up without doing that by hand, fill in *Sync automatically* on the same tab: the folder new
clips arrive in, the start of the `model` name your devices write for this word (a shared folder holds
every word's clips), and optionally the time the current model went live. *Sync now* brings in only the
clips not seen before and transcribes them; *Every day at* runs the same for every wake word with a
folder set (a systemd user timer; where there is none, in a container for example, the page says so and
gives the cron line to use instead: `wakesmith clips sync-all`, through `docker exec` in Docker); *As
clips arrive* (on by default) syncs a word a minute after a device sends it a clip through *Device
upload* (below), while wakesmith is running: for a burst, a minute after its last clip but at most 10
after its first; a word whose own job is running syncs when the job ends. Two words on one device share
a folder: give each its own model name and each takes only its clips. The folder is only read: each clip
is copied in, so once it is listed its original isn't needed any more. When the folder is wakesmith's
own *Device upload* folder, *Deleting a clip removes its original too* (off by default) deletes the
original's .wav and .json along with the clip, unless another wake word syncing from that folder hasn't
brought it in yet. The Wake words card shows how many clips wait for you. From the command line:
`wakesmith clips sync PROJECT [--from DIR] [--model-prefix NAME] [--since TIME] [--transcribe-device
auto|cpu|xpu:N|cuda:N] [--save]`, `wakesmith clips sync-all`, and `wakesmith clips schedule [--at 03:30]
[--off] [--status]` (log: `clips-sync.log` next to the projects). With `auto`, Whisper uses the GPU only
while no other wakesmith job runs; a wake word whose own job is running is skipped until the next run.

**Receiving clips from TECHO5 devices.** Instead of copying clips off the devices, let them send each
clip as they save it:

1. On the Hardware page, under *Device upload*, press *Create token* and copy it (it is shown once;
   wakesmith keeps only a fingerprint of it). The token lets a device add training takes: give it only
   to your own devices.
2. On the device's setup page choose *Send wake clips to* → *wakesmith*, paste the URL shown next to
   the token and the token itself, and press *Test*.
3. Clips arrive in the *Save clips in* folder as `<device>/<kind>/<name>.wav` with their `.json`, the
   same layout as the device's own clip folder: set a wake word's *Sync automatically* folder to it
   and Sync picks them up.

Devices need to reach wakesmith, so start it with `--host 0.0.0.0` (your LAN only); with `--https` the
device has to accept wakesmith's self-signed certificate. *Revoke* turns the inbox off again; *Create a
new token* replaces the old one. Any other device can send to it too:

- `POST /api/clips` with `Authorization: Bearer <token>` and a multipart form of `audio` (16 kHz mono
  16-bit WAV, at most 2 MB) and `meta` (JSON with `name`, `device`, `kind`, `at` in UTC like
  `2026-10-12T21:33:01Z`, `model`, and optionally `slot`, `score`, `cutoff`). `GET /api/clips/ping`
  checks a token.
- `kind`: `wake`, `nearmiss`, `mistake` or `noise` for a clip saved when the model fired or nearly did;
  `gated` for one the device's speech gate held back; `take` for a take recorded on purpose (below);
  `ambient` for room audio recorded on purpose (no `model`; up to 24 MB a file, 10 minutes with room to
  spare, at most 2 GB kept per device), stored under `<device>/ambient/` for scoring tools and never
  imported as a clip.
- Answers: 200 `{"ok": true, "stored": "<path>"}` (with `"duplicate": true` when that device already
  sent a clip of that name: sending again is harmless); 400 for audio or meta it can't use (the message
  says which); 401 for a missing or wrong token; 413 for a clip over 2 MB, room audio over 24 MB, or a
  device past its 2 GB of room audio; 503 when other uploads have kept every slot (4) busy for 30 s, and
  408 when the upload itself stalls for 60 s or takes over 5 minutes: send it again in both cases.

**Takes recorded on a device.** A device can also send takes of the phrase recorded on purpose (a person
starts a run of captures on the device): `kind` = take, with `word` (the wake word's model name) in
place of `model`, and optionally `run` (one id per run; without one, a device's takes less than 10
minutes apart count as one run, and a take without `at` is timed by when its file arrived), `index` (the
capture's number), `frame` and `front` (which audio the device recorded). Sync puts takes straight into
that word's recordings (*Record here*), with no listening needed, a run at a time: *Takes recorded on a
device* under *Sync automatically* holds the first run out for the test, trains on the next, and so on
(or trains on every run, or holds every run out). A run recorded on purpose keeps every capture with
speech in it, so a held-out run counts missed calls honestly, which clips saved when a model fired
can't.

- Each run keeps the role it got when its first take came in. A run recorded at the same time on another
  device (its take within 10 s of one there) gets that run's role, and a take of a call another device
  recorded in the other role isn't brought in.
- A device clip saved within a minute of a take from the same device (10 s, from another device that
  heard it) goes with that take, to training or to the test: it may be the same call, which mustn't be
  trained on in one and tested in the other. One saved between a training take and a test take is left
  out of both.
- The split follows the takes as they are now: a training run that includes *Your recordings* checks the
  clips in use again, a run that builds the features prepares the recordings first, features and models
  built from other recordings are built again before anything is tested, and the test never scores a
  model on recordings it wasn't trained beside. A run that starts later notes when the clips in use
  changed since and says to train again from *Your recordings*.

**Who's speaking.** *Mark who's speaking* (Device clips) walks the clips one at a time and records who
says each one (keys 1-9 for the names, 0 for someone else, X for can't tell), for tools that tell voices
apart; training doesn't use it. When `devices/speaker_order.txt` lists clip ids (a voice tool's
suggestions), it walks only those. A project folder keeps these names, and each clip's original file
path, on your machine: keep that in mind before sharing a project folder.

**Versions.** Every round of training is a version of its wake word (v1, v2, ...), with a short note on
what it tried; the wake words page shows one row per word and folds out its versions. *New version* (a
word's ⋯ menu, or `wakesmith version PROJECT`) makes the next round in one step: the recipe, recordings
and synthetic voices of the version before, its device clips plus any new ones, the newest day kept aside
for the test, then training. After its test, the model on your devices is scored on the same held-out
clips and Results says in one sentence whether the new version is better, and how sure that is: the
test clips are drawn again at random 1,000 times, both models on the same draws, and the sentence says
in what share of them the new version still comes out better. Under 80% it says the result is too close
to call. A slider there turns each
cutoff into calls missed and false alarms a day. The line under each word on the wake words page says
what to do next.

**Review labels.** After a first run, *Build review list* finds the recordings the model disagrees
with, which are usually labeling mistakes. Mark what was really said, then *Retrain from
recordings*. Held-out clips are never moved, so scores stay comparable between runs.

## Testing on a device's own engine

wakesmith's test rebuilds a device's audio front end in Python; the steps after it are its own. When you
have the device's wake engine built as a scoring program (none ships with wakesmith; the TECHO5
project's `vpwake` test binary is one), `wakesmith bench` scores with the real thing and compares models
at the same number of false wakes as a baseline, such as the model on your devices:

```
export WAKESMITH_DEVICE_ENGINE=/path/to/vpwake
wakesmith bench clips.tsv live=live.tflite new=new.tflite --baseline live --cutoff 0.79 \
  --separate playing=0.75 --front zserge --gain 0 --gain -12
```

`clips.tsv` lists one clip per line: a name, the path to a 16 kHz mono WAV, the label (`call`, `miss`
for a call the device missed, or `false`) and, optionally, a group (otherwise the part of the name
before `|`). The baseline's false wakes at its cutoff set the budget; every other model gets the lowest
cutoff that stays within it, and the table shows the calls each catches per group. A group given with
`--separate` (e.g. clips recorded while something was playing, which devices judge with their own
threshold) is matched on its own. Each model is scored without its front-end tag, so `--front` decides
(`zserge`, or `exact`, TFLite Micro's, also taken as `tflm`; give it twice for both). `--engine` gives
the engine instead of the variable, `--prime` the seconds of lead-in it hears before each clip (3), and
`--save` also writes the tables as JSON. Scores are cached by model, clip list (and each file's size and
time), engine build, front end and gain, so adding a model scores only that one.

The engine is run with environment variables: `VPWAKE_LIST` (a file of name TAB WAV path), `VPWAKE_DIR`
and `VPWAKE_ID` (a folder with `<id>.json` and the model it names), `VPWAKE_HA` (`0` zserge, `1` exact),
`VPWAKE_PRIME` (seconds of lead-in) and `VPWAKE_OUT`, the file it writes: one line per clip, name TAB
peak score.

## Second-stage verifier

A wake word model listens all the time, so it has to be small, and it fires on some sounds that only
come close. A verifier is a second small model that runs once each time the wake word fires: it looks
at the 2.1 seconds around the fire and says yes or no, and the device stays quiet on a no. With it the
wake word can listen more readily (a lower cutoff, so quiet calls get through to be checked) and still
wake by mistake less. On one household's devices, over three and a half days, a verifier let through
14 false wakes where the wake word model alone at its usual cutoff would have given 56, and no call
went unanswered. It doesn't catch calls the wake word model misses: only a better model does that.

Train it on Results with **Train a verifier**, or:

```
wakesmith verifier PROJECT
```

It takes 15 to 30 minutes on a GPU. It learns from the project's clips and, above all, your devices'
own labeled clips (**Real voices**): it needs some of those. Trained mostly on generated speech, with
the real clips cut down to the phrase, a verifier did worse than none in our tests. A verifier only fits
the wake word model and front end it was trained with: train it again after every new model or front
end change. Results says when one no longer fits, and Export leaves it out.

Export puts it next to the wake word model as `<name>.verifier.tflite` and `<name>.verifier.json`.
The device has to support it (TECHO5 is adding it). What a device does with it:

- it keeps the int8 features the wake word model reads; when the model fires at feature frame N, it
  waits for frames up to N + 10, takes the last 210 (2.1 s, oldest first), appends 33 rows of zeros and
  runs the verifier: input int8 `[1, 243, 1, 40]`, output uint8;
- the wake goes ahead when the output is 128 or more; on any error, or no answer in time, it goes
  ahead anyway;
- `verifier.json` names the exported wake word model's sha256 (`wake_model_sha256`), so a device can
  refuse a verifier made for another model, its own sha256 (`verifier_sha256`), the front end it
  expects, and, when one was given (`--first-stage-cutoff`), a suggested wake word cutoff.

## Where the models run

- **ESPHome voice satellites** (Home Assistant Voice PE and others): the microWakeWord `.tflite` with
  its `.json` manifest, plus a YAML snippet.
- **Home Assistant with openWakeWord** (the Wyoming add-on): the openWakeWord `.tflite`.
- **Kiosk Satellite / the Voice Satellite card:** the microWakeWord export (`.json` + `.tflite`) loads
  there as a custom wake word as it is (a wakesmith microWakeWord model has run on a tablet with
  Kiosk Satellite).
- **Other microWakeWord engines** (see [below](#results-from-one-household)): exported models record the
  audio front end they were trained on.

## Other languages (experimental)

Eine Anleitung auf Deutsch: [docs/deutsch.md](docs/deutsch.md).

German wake words are off by default. Turn them on with the switch on the **Data & licenses** page (or
`WAKESMITH_EXPERIMENTAL_LANGUAGES=1`, then `wakesmith new "hallo computer" --language de`); the New wake
word page then has a Language choice. A German word gets:

- **Piper's German voices**: Thorsten (three models, one with eight speaking styles), Kerstin, Eva K,
  Karlsson, Ramona and Pavoque, about 0.5 GB, downloaded the first time a German word makes its clips
  (`wakesmith setup` leaves them out). Piper ships them as ONNX; wakesmith rebuilds them as PyTorch
  models so they run batched on the GPU like the English ones (55,000 clips in about 5 minutes on an
  RTX 5060 Ti; without a GPU, onnxruntime in parallel processes). Each is one speaker, so every clip
  gets its own speed, noise and a pitch shift (+/-12%). In a test, a model trained on seven of them
  caught the eighth, a voice it had never heard, 88% of the time (microWakeWord, cutoff 0.5); English
  voices reading German made it worse on that voice, so they aren't used. Still, record real takes:
  they matter even more here than in English. Piper's 236-speaker German voice (de_DE-mls-medium) is
  left out: it says nothing intelligible.
- **Sound-alikes** from one-letter-sound changes (umlauts included), checked with German espeak-ng so
  none is pronounced like the wake word. There is no German pronouncing dictionary behind them yet.
- **Whisper in German** for device clips and recording sessions, and `trained_languages: ["de"]` in
  the exported model files.
- **Everyday sentences** (if turned on) asked for in German. Common Voice isn't offered: the set
  wakesmith downloads is the English one.

Thorsten and Kerstin are CC0; Pavoque is CC BY-NC-SA 4.0; Eva K, Karlsson and Ramona come from the
M-AILABS Speech Dataset, whose terms Piper points to without stating them, so wakesmith treats them as
personal use only. The negative examples (other speech, noise) are the same as for English.

## Results from one household

**A custom two-word wake word, microWakeWord.** The same 163 held-out real clips (94 times someone said
it, 69 real false triggers of an earlier model, recorded on two days that were never trained on), scored
the way ESPHome runs the models:

| microWakeWord | False triggers (of 69) | Caught (of 94) |
|---|---|---|
| Earlier LiveKit-based recipe (v0.1) | 8 | 81 (cutoff 0.97) |
| **wakesmith** | 8 | **84** (cutoff 0.85) |
| **wakesmith** | 4 | **79** (cutoff 0.93) |

| openWakeWord | False triggers (of 69) | Caught (of 94) |
|---|---|---|
| Earlier LiveKit-based model, in an openWakeWord runtime | 2 | 36 (threshold 0.9) |
| Earlier LiveKit-based model, in an openWakeWord runtime | 7 | 68 (threshold 0.5) |
| **wakesmith** | 2 | **76** (threshold 0.5) |

The earlier openWakeWord model had been trained on audio at a different scale than the openWakeWord
runtime feeds it, so on a real runtime it lost about half its recall at strict thresholds.
wakesmith extracts features exactly as the runtime does.

**"Computer", openWakeWord, with Common Voice.** Tested on takes from Common Voice speakers it never
trained on, at threshold 0.5:

| openWakeWord "Computer" | Caught |
|---|---|
| A published community model | 56% |
| wakesmith, synthetic voices only | 28% |
| **wakesmith, + 795 Common Voice takes from 506 other speakers** | **76%** |

On a real Echo-style device's own saved clips, the wakesmith model fired on 2 of 43 wakes where the
community model fired on 30 at the same threshold (21 at the 0.99 it runs at on that device).

**Other microWakeWord engines can disagree.** Some devices run
[zserge/microwakeword](https://github.com/zserge/microwakeword), a pure-Go engine whose audio front
end approximates ESPHome's. `wakesmith test --frontend zserge` scores on that front end, and
exported models record the front end their cutoff was tuned on (the project's
`microwakeword.frontend`: `tflm` or `zserge`) in their metadata (`mww_feature_frontend`), so such
engines can run them on the matching one.

**microWakeWord against vsWakeWord.** vsWakeWord is Kiosk Satellite's own engine (a phoneme
recognizer plus a matcher); these rows use its bundled models. Both engines run as Kiosk Satellite
runs them (its own detector settings, default sensitivity), on 24 hours of audio that isn't the
wake word: audiobooks, meetings, house device clips, TV, MUSAN noise and MUSAN music (two thirds
with vocals).

| False triggers in 24 hours | vsWakeWord | microWakeWord |
|---|---|---|
| "Okay Nabu", each engine's official model | 1 | 0 |
| "Hey Jarvis", each engine's official model | 0 | 2 |
| A custom two-word wake word: vsWakeWord's bundled model, wakesmith's microWakeWord | 0 | 5 (all on house clips) |

| The custom wake word caught, of 94 test takes | vsWakeWord (bundled) | wakesmith microWakeWord |
|---|---|---|
| Quiet room | 45 | 87 |
| Over noise: 10 / 5 / 0 dB | 37 / 32 / 18 | 80 / 73 / 64 |
| Over music: 10 / 5 / 0 dB | 32 / 22 / 10 | 63 / 50 / 34 |

The bundled vsWakeWord model almost never fires by mistake, and misses about half the calls in a quiet
room and most of them with music on. The takes come from the same devices, which favors the
wakesmith model; the official-model rows don't have that bias.

**Why wakesmith doesn't make vsWakeWord models, for now.** wakesmith had an experimental vsWakeWord
trainer for a while (October 2026), and it was taken out for 0.3.0. vsWakeWord's real strength is that
it hardly ever fires by mistake: its bundled model for that wake word didn't fire once in the 24 hours
above or on 69 recordings that had fooled an earlier model, where wakesmith's microWakeWord fired 5
times in the 24 hours. The trouble is how many real calls it misses:

- **On a real device.** On a Samsung tablet running Kiosk Satellite, with the same people calling
  from around the same room, the bundled vsWakeWord model answered about 6 calls in 20.
  wakesmith's microWakeWord model, loaded into the same app as a custom wake word, answered about 9
  in 10, including from across the room with the speaker facing away. That matches the held-out
  takes above (45 of 94 against 87).
- **wakesmith's own vsWakeWord models** loaded and ran in Kiosk Satellite's own runtime, and the best
  one beat the bundled model, but still fell short: 74 of 94 takes with 2 of the 69 false triggers,
  where microWakeWord caught 83 with 4 at a strict cutoff. Using vsWakeWord as a second opinion on
  microWakeWord's detections did no better than simply raising microWakeWord's cutoff.
- **Kiosk Satellite already accepts microWakeWord models**, so its users get the higher catch rate in
  the same app without a second engine.

For a wake word that has to work when someone calls from across the room, missing half the calls
costs more than an occasional false trigger. If someone builds a better phoneme recognizer for it,
which is where the missed calls came from, vsWakeWord would be worth another look. Requests with
recordings are welcome.

One home, a few phrases, small test sets: read these as a direction, not a benchmark.

## Speed

Every heavy stage runs on the GPU; the original tools run most of them on the CPU. Same recipe, same
data, models scoring alike on test recordings:

| Stage | Original tools | wakesmith with a GPU |
|---|---|---|
| microWakeWord training, 20,000 steps | 13.6 min (its own trainer) | **3.2 min** (Arc Pro B70) · 7.5 min on the CPU alone |
| microWakeWord validation, each time | about 11 s | **about 0.4 s** |
| openWakeWord features, Standard project | 17.9 min (CPU) | **2.8 min** (Arc Pro B70) |
| openWakeWord training | 9.5 min (Keras, CPU) | **1.8 min** |
| Synthetic speech | 3-30 clips/s (CPU) | **about 80 clips/s** (RTX 5060 Ti), 50-130 per Arc card |
| Listening check (new, once per set of clips) | none | about 14 clips/s per RTX 5060 Ti: 30 min for 27,500 on one card |
| **A whole Standard run** (both model types) | **about an hour** | **15 minutes** (RTX 5060 Ti) |

Measured on a Ryzen 5 7600X with an Arc Pro B70, and on an i9-13900K with an RTX 5060 Ti; the whole-run
figures are both on the RTX 5060 Ti machine, before and after training moved to the GPU. The details
are under Hardware below. The whole-run time is without the listening check, which adds about half an
hour on one card the first time.

## Hardware

`wakesmith setup` looks at your PCI devices (on Linux and WSL2) before installing anything, picks the
matching PyTorch build, then checks the GPU really works and falls back to the CPU if not. On a Mac it
installs the standard build, and training uses the Apple GPU (MPS) when it finds one. `wakesmith doctor`
(and the Hardware page) shows what it found and the settings that follow: TTS batch size from GPU
memory, one generation process per GPU, and worker counts from free RAM. `--cpu` on `doctor`, `train` and
`serve` ignores the GPU.

| | Synthetic speech | microWakeWord training | Runs on |
|---|---|---|---|
| Intel Arc (XPU) | GPU, ~50-130 clips/s per card | GPU, ~3 min for 20k steps | 2 × Arc Pro B70, Ubuntu 26.04 |
| NVIDIA (CUDA) | GPU, ~80 clips/s on an RTX 5060 Ti | GPU, ~3 min for 20k steps | RTX 5060 Ti + i9-13900K, Windows 11 via WSL2 |
| Apple silicon (MPS) | GPU, ~60 clips/s | GPU, ~4.3 min for 20k steps | M1, 64 GB, macOS (a user's run) |
| AMD (ROCm) | GPU: supported Radeon cards on Linux | GPU | experimental |
| CPU only | ~3-30 clips/s | CPU, ~7 min for 20k steps (12 threads) | Ubuntu 24.04, 6 cores, 16 GB |

microWakeWord training runs in wakesmith's PyTorch port of its trainer, on the first GPU with at least
6 GB, else the CPU; microWakeWord itself still exports the model, so devices get the same streaming int8
file. Same recipe, same data: on a Ryzen 5 7600X + Arc Pro B70, 20,000 steps took 13.6 minutes in
microWakeWord's own trainer, 3.2 minutes on the GPU and 7.5 on the CPU alone, and the models scored alike
on held-out real recordings (runs of one recipe differ as much among themselves). The port builds
batches in worker processes and validates in ~0.4 s on a GPU (microWakeWord: ~11 s on the CPU).
`WAKESMITH_MWW_TRAINER=tf` runs microWakeWord's own trainer instead.

With every stage on the GPU, a full-size (Standard) ESPHome + openWakeWord run on the RTX 5060 Ti
machine took 15 minutes: synthetic speech 5.7, microWakeWord features 0.6 and training 2.9,
openWakeWord features 2.6 and training 3.1. Before training moved to the GPU the same run took about an
hour.

openWakeWord features use the same GPU: the CPU cores augment the clips and the GPU runs openWakeWord's
melspectrogram and speech-embedding models (ported to PyTorch, same features within float32 rounding).
On a Ryzen 5 7600X + Arc Pro B70 a Standard project's features took 2.8 minutes instead of 17.9 on the
CPU alone. `WAKESMITH_OWW_FEATURES=cpu` keeps them on the CPU. Finished features are reused while their
clips, recordings and settings are unchanged (delete `oww/features/stamp.json` to rebuild). The
openWakeWord head trains on the same GPU too, in a PyTorch port of the Keras recipe (same model,
optimizer, schedule and batches, started from the Keras model's weights, copied back into it for
export): 1.8 minutes instead of 9.5 on the 7600X, models scoring alike on held-out recordings. Without a
GPU it trains in Keras as before; `WAKESMITH_OWW_TRAINER=tf` keeps it there. TensorFlow, which
microWakeWord uses for features and export, is kept off the GPU (`WAKESMITH_TF_GPU=0` lets it try). More
cores make feature building and CPU training faster; microWakeWord's own trainer is mostly one busy
thread, so wakesmith gives TensorFlow at most 8 (`WAKESMITH_TF_THREADS` changes it). Close other big
programs (a local LLM, say) while training: worker counts follow free RAM, and below about 16 GB
microWakeWord's training runs out of memory (doctor and the page warn). If the PC resets or the GPU
driver crashes during the speech step, `WAKESMITH_TTS_BATCH=32` (or lower) makes smaller batches that
draw less GPU power. On a 13th/14th-gen Intel Core i7/i9, update the BIOS first: older microcode can
hard-reset these CPUs under load (one did, until its 2023 BIOS was updated). Under WSL2, give the Linux
VM at least 32 GB in `%UserProfile%\.wslconfig` (`[wsl2]` then `memory=48GB`): training holds ~17 GB and
reads ~20 GB of features, which run best from memory.

**Intel GPU note:** use Intel's compute runtime 26.35 or newer (with IGC 2.41 or newer). Version
26.05, which some distributions still ship, runs a few of PyTorch's GPU operations wrong (`nonzero`,
`unique` and everything built on them); the bad results cut synthetic clips short and can fault the
GPU. `wakesmith doctor` tests for it and names the fix. A crashed GPU job can leave the `xe` driver
stuck, after which anything that opens the GPU hangs until a reboot: wakesmith runs previews on the
CPU and times out GPU detection instead of hanging, and if `wakesmith doctor` says the GPU driver
isn't responding, reboot. A job that outgrows the card's memory spills into system RAM, so keep
`WAKESMITH_TTS_BATCH` at or below the default.

## Status

wakesmith trains the microWakeWord and openWakeWord models running on the Echo-style devices of one
household. It runs on Linux (Ubuntu 26.04 with two Intel Arc cards; a CPU-only Ubuntu 24.04 virtual
machine), on Windows 11 through WSL2 (with an NVIDIA card) and on macOS with Apple silicon (a user's
M1, every heavy stage on the Apple GPU). Reports from more Macs are welcome. English is the
language; German is experimental ([Other languages](#other-languages-experimental)).
Fixes and improvements are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licensing

wakesmith is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use it,
change it and share it, changed or not, for any noncommercial purpose (personal, hobby, research,
nonprofit, education). Commercial use isn't allowed. If you share it, pass the license and its
copyright notice along. Version 0.2.0 and earlier were released under Apache-2.0 and keep that
license. Code derived from other projects keeps its own license (MIT: the TTS code from
[piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) and a port of
zserge/microwakeword's frontend; Apache-2.0: the PyTorch ports of microWakeWord's and openWakeWord's
recipes); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Phonemes come from the `espeak-ng`
program, run as a separate process. The page bundles the Montserrat, Inter
and JetBrains Mono fonts (SIL Open Font License 1.1).

Training data is downloaded at setup, never bundled; `wakesmith doctor` and the Data & licenses page
list each item and its license. The default **personal** data profile uses datasets with
**non-commercial** terms (microWakeWord's negative sets: CC BY-NC 4.0; openWakeWord's ACAV100M features:
CC BY-NC-SA 4.0), so models trained with it are for personal use. The background talk (Google FLEURS) is
CC BY 4.0. Common Voice is CC0; the aligner that cuts phrases out of it (MMS, through torchaudio) has CC
BY-NC 4.0 weights. Whisper (large-v3-turbo, MIT, through Hugging Face transformers, or its
faster-whisper conversion, MIT, when that is installed) is downloaded the first time it listens, for the
listening check and device clips; it only decides which clips to use. Every export includes a
LICENSE-NOTE.txt listing what that model was trained on.

## Credits

[microWakeWord](https://github.com/kahrendt/microWakeWord) (Kevin Ahrendt),
[openWakeWord](https://github.com/dscripka/openWakeWord) (David Scripka),
[Piper](https://github.com/rhasspy/piper) and piper-sample-generator (Michael Hansen), [Mozilla
Common Voice](https://commonvoice.mozilla.org/) and its volunteers, torchaudio's MMS forced aligner
(Meta AI), [CMUdict](https://github.com/cmusphinx/cmudict), MUSAN, Google's
[FLEURS](https://arxiv.org/abs/2205.12446) (CC BY 4.0), and the MIT room impulse response survey.
The training recipe's masking, augmentation and real-clip handling follow [Wake Word
Studio](https://github.com/Wadim-dev/WakeWordStudio_ha).
