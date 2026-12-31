# wakesmith

![wakesmith: forge your own wake word](docs/images/banner.jpg)

Train your own wake word ("hey jarvis", "computer", anything). wakesmith makes models for
**ESPHome / Home Assistant Voice devices (microWakeWord)** and for **openWakeWord**.

It trains on synthetic speech plus real voices. Real voices can be your own takes, recorded right in
the browser. They can also be clips your devices saved, or volunteers from Mozilla Common Voice.

wakesmith detects your hardware and sets itself up for Intel Arc, NVIDIA, Apple silicon, AMD
(experimental) or a plain CPU. Every heavy stage runs on the GPU when there is one. Everything runs
locally, from a web page or the command line.

wakesmith is free for noncommercial use under the [PolyForm Noncommercial License](#licensing). Use
it, change it and share it, as long as no one makes money from it.

New to wake words? Start with [What it takes to make a good wake word](docs/making-a-good-wake-word.md).
It says what to record, how much, and how long each step takes.

What makes it different:

- Real voices are easy to add. Record takes in the browser, near, far, quiet or with the TV on, with
  a level meter and speaker names. Or point it at folders of clips your devices saved. For common
  words, add thousands of real strangers from Common Voice. Some takes are always kept aside, so the
  test is honest.
- The numbers are honest. Every model is scored on recordings it never trained on. It is scored the
  way the device runs it: ESPHome's audio front end, or openWakeWord's runtime. Every run is kept, so
  you can compare them side by side before you pick a cutoff.
- It is fast on a GPU, including Intel Arc. Synthetic speech, feature building and training run on
  the GPU for both model types. A full-size model takes about 15 minutes on an RTX 5060 Ti. The
  original tools took about an hour ([Speed](#speed)). As far as we know, it is the only trainer that
  uses Intel GPUs. It also runs on a CPU alone.
- No cloud, no Colab, no notebooks. One install, one command, one page in your browser.

> Looking for the earlier LiveKit-based recipe? It's tagged
> [`v0.1`](https://github.com/HuskerMinion/wakesmith/tree/v0.1).

**Contents:** [Quick start](#quick-start) · [How it works](#how-it-works) · [Real voices](#real-voices) · [Testing on a device's own engine](#testing-on-a-devices-own-engine) · [Second-stage verifier](#second-stage-verifier) · [Where the models run](#where-the-models-run) · [Other languages](#other-languages-experimental) · [Results from one household](#results-from-one-household) · [Speed](#speed) · [Hardware](#hardware) · [Status](#status) · [Licensing](#licensing)

## Quick start

You need:

| | |
|---|---|
| System | Linux, Windows 11 with WSL2, or macOS |
| Python | 3.10-3.12. TensorFlow and microWakeWord's dependencies have no packages for newer ones. uv fetches 3.12 for you. |
| RAM | 16 GB. microWakeWord's training holds its negative sets in memory. |
| Disk | 50 GB free (setup downloads about 25 GB), plus about 20 GB per project while it trains |
| Tools | `espeak-ng` and `git` |
| GPU | Optional: Intel Arc, NVIDIA, Apple silicon (training runs on its GPU, see [Status](#status)) or AMD (experimental) |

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

### Docker

The release workflow publishes versioned images to GitHub Container Registry. Append the suffix
for your backend to the release tag, for example `ghcr.io/huskerminion/wakesmith:vX.Y.Z-cpu`.
The suffixes are `-cpu` (x86-64 and ARM64), `-cuda128`, `-xpu`, and `-rocm72` (experimental).
The ROCm image is available for releases where its build succeeds.

Use the registry image in place of the local tag in the `docker run` commands below, or build
from a checkout with Docker BuildKit.
The GPU examples use Linux on x86-64. For Apple GPU acceleration, use the native macOS
installation above.

**CPU (x86-64 or ARM64)**

```bash
docker build -t wakesmith:cpu .
docker run -d --init --shm-size=1g --name wakesmith -p 127.0.0.1:8765:8765 \
  -v wakesmith-data:/data wakesmith:cpu
```

**NVIDIA (CUDA 12.8)**

Install a compatible NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the Docker host.

```bash
docker build --build-arg WAKESMITH_ACCEL=cuda -t wakesmith:cuda .
docker run -d --init --shm-size=1g --name wakesmith --gpus=all -p 127.0.0.1:8765:8765 \
  -v wakesmith-data:/data wakesmith:cuda
```

**Intel Arc (XPU)**

Install the [Intel GPU driver](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) on
the host. The image includes Intel's userspace compute runtime. Use your GPU's render node in
place of `renderD128` if it differs.

```bash
docker build --build-arg WAKESMITH_ACCEL=xpu -t wakesmith:xpu .
docker run -d --init --shm-size=1g --name wakesmith --device /dev/dri \
  --group-add "$(stat -c %g /dev/dri/renderD128)" -p 127.0.0.1:8765:8765 \
  -v wakesmith-data:/data wakesmith:xpu
```

**AMD (ROCm 7.2, experimental)**

Use a [ROCm-compatible host and driver](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.1/how-to/docker.html).
Adjust `renderD128` to match your GPU if needed.

```bash
docker build --build-arg WAKESMITH_ACCEL=rocm -t wakesmith:rocm .
docker run -d --init --shm-size=1g --name wakesmith --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -p 127.0.0.1:8765:8765 -v wakesmith-data:/data wakesmith:rocm
```

**Docker Compose**

Use [compose.example.yaml](compose.example.yaml) with a local CPU build or set
`WAKESMITH_IMAGE` to a release image.

```bash
docker compose -f compose.example.yaml up -d
docker compose -f compose.example.yaml logs wakesmith
```

Both examples give training workers 1 GiB of shared memory. For NVIDIA in Compose 2.30 or
later, add `gpus: all` to the `wakesmith` service and select the CUDA image. For Intel, add
`devices: ["/dev/dri"]` and list the render node's numeric group ID under `group_add`. For
AMD, add `devices: ["/dev/kfd", "/dev/dri"]` and list both the KFD and render group IDs.
The `stat` commands above show how to get those IDs on the host.

**Startup settings**

Set these with `docker run -e NAME=value` or in the Compose project's `.env` file.

| Variable | Container default | What it controls |
|---|---|---|
| `WAKESMITH_HOST` | `0.0.0.0` | Interface the web server listens on inside the container |
| `WAKESMITH_PORT` | `8765` | Web server port inside the container |
| `WAKESMITH_HTTPS` | `0` | Set to `1` to serve HTTPS with a self-signed certificate |
| `WAKESMITH_CPU` | `0` | Set to `1` to force CPU even in a GPU image |

Compose publishes to `127.0.0.1:8765` by default. Set `WAKESMITH_HOST_PORT` to change the
published port or `WAKESMITH_BIND_IP` to publish on a LAN interface. With `docker run`,
set the same addresses and ports in `-p HOST_IP:HOST_PORT:WAKESMITH_PORT`.

Run `docker logs wakesmith` and open the printed URL with `localhost` in place of `0.0.0.0`.
Use the published host port and keep the `?token=…` part. Check the accelerator with
`docker exec wakesmith wakesmith doctor` or `docker compose -f compose.example.yaml exec wakesmith wakesmith doctor`.

Each image already includes its Python packages. Download the training assets (about 25 GB) once
with `docker exec wakesmith wakesmith download`. The named volume keeps the assets, projects,
model caches and UI token. To update or switch backends, rebuild the desired image and replace
the container using the same volume.

The first GPU build can download several gigabytes of Python packages. BuildKit reuses the
dependency layers after application code changes and caches Python downloads when a dependency
layer needs to run again. Release builds import a registry cache for each backend, so a version
bump with identical dependencies can reuse the install layers on a fresh CI runner. On first
publication, a maintainer can [make the GHCR package public](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility#configuring-visibility-of-a-package)
to allow anonymous pulls.

### Updating

When a new version is out, press **Update** on the Hardware page. wakesmith downloads the wheel from
the Releases page and checks it against the sha256 GitHub lists. Then it installs it next to your
PyTorch and restarts itself. It waits while anything is training or queued. If it can't restart by
itself, the page says to start it again.

To see that a new version is out, it asks GitHub when you open the page, about twice a day. You can
turn that off on the same page.

To update by hand, run `uv tool install --python 3.12` on the newer wheel with `--force`. Then run
`wakesmith setup` again. The reinstall starts a fresh environment without PyTorch, and setup puts the
right build back. The data stays.

### From another computer or a phone

Run `wakesmith serve --host 0.0.0.0` and open the link it prints. The link carries an access token,
which stays the same between restarts. Keep it to your LAN.

Recording in the browser needs the microphone. Browsers only allow that on localhost or HTTPS, so add
`--https`. It uses a self-signed certificate; accept the browser's warning once.

Changes are refused from pages of other sites. Behind a reverse proxy, keep the Host header as the
browser sent it.

### Windows (WSL2)

Use WSL2 (Ubuntu) and run the same commands inside it. NVIDIA's Windows driver gives WSL2 CUDA, and
wakesmith finds the card through `nvidia-smi` there. This is tested on an RTX 5060 Ti. The page opens
in your Windows browser at the printed link.

In the NVIDIA Control Panel, set Manage 3D Settings > **CUDA - Sysmem Fallback Policy** to **Prefer No
Sysmem Fallback**. Otherwise a job that runs out of video memory spills into system memory. It slows
until Windows resets the GPU, and it can freeze the PC.

If something else on Windows already uses port 8765, add `--port 8780`. Give the Linux VM enough memory
too (see [Hardware](#hardware)).

### Disk space and archiving

You can archive a project you aren't training with `wakesmith archive PROJECT` or Hardware > Storage.
Archiving removes what training can make again by itself, mainly its features. It keeps recordings,
results and models. The next Train rebuilds the features first. `wakesmith storage` lists what each
project uses and could free.

Projects idle for 14 days are archived automatically. Change that on the Storage panel; 0 turns it
off. Projects with a model marked offered or live are never archived automatically. Synthetic clips
are only removed on request (`--clips`), and never while another project links to them.

### One run at a time

One training run uses the whole machine, so runs go one at a time. While one is running, the Train
button of another wake word reads **Queue this run**.

Queued runs start one after another, in the order shown in the Queue panel. The panel is on the Wake
words and Training pages. The queue keeps going while `wakesmith serve` is stopped.

When a run finishes, fails or is stopped, the page shows a notice the next time you look at it. **Tell
me when runs finish** in the Queue panel adds a desktop notification.

## How it works

![Your wake words](docs/images/dashboard.png)

1. **What is it for?** Pick ESPHome voice satellite, Home Assistant (openWakeWord), an Echo-style
   or other device, or "just trying it out". That sets the model type, the export and the defaults.
2. **The phrase.** Type it and press *Hear it* to hear it in a synthetic voice. You get a list of
   sound-alikes the model must learn to ignore ("commuter" for "computer"). The page warns about
   phrases that are too short, too long, or everyday words.

   ![New wake word](docs/images/new-wake-word.png)

3. **Real voices** (optional, and the biggest gain): record takes here, add folders, or Common Voice.
4. **Train.** You see live progress for every stage, the time left as measured on your machine, and
   live RAM and GPU memory.

   | Size | With a GPU | On six CPU cores |
   |---|---|---|
   | Quick test | about 8 minutes | about 20 minutes |
   | Standard | about 15-30 minutes (15 on an RTX 5060 Ti) | |

   Standard is the page's size. A project made with `wakesmith new` trains one candidate instead (see
   [Settings](#settings)).

   A Standard run trains three microWakeWord candidates and keeps the best one. With two or more GPUs
   and the free memory for them, candidates train side by side, one per card. An NVIDIA card with
   under 5 GB free is left alone.

   To pick the best, wakesmith splits your held-out recordings in half. On the first half, it keeps
   the candidate that catches the most at a matched number of false triggers. Each candidate gets its
   own cutoff for a few false-trigger budgets, from 0.4% to 4% of the other clips. This matters because
   runs of one recipe differ a lot. At one fixed cutoff, the seed that scores lowest overall always
   looks best.

   Two checks can pass over a candidate while another is left:

   - It typically fires before the phrase ends.
   - It wakes by mistake more than 25% more often, and more than 3 more times, on held-out
     non-phrase clips played 12 dB quieter than at normal level (`quiet_check` under
     `microwakeword:`). It needs at least two scored candidates. Firing early counts first: a
     candidate that fires on time is never passed over for one that fires early. This one is a guard. In one house,
     runs of one recipe woke by mistake 77-116 times on quiet audio, against 76 at normal level. But
     in the three runs that tested the check, the combined models stayed level with or without it.

   The kept candidate's results come from the other half, which played no part in choosing. So the
   choice doesn't flatter them.

   Once that half holds at least 8 held-out takes recorded on a device (*Takes recorded on a device*),
   takes caught are counted on those alone. A run recorded on purpose keeps every call, while device
   clips are only the calls the old model caught. The test shows them as their own set.

   Start another run while one is going and it waits in the queue. Finished and failed runs show a
   notice, in the browser too if you allow it.

   ![Training progress](docs/images/training.png)

   **Listening check.** A synthetic voice often says a sound-alike one letter away from the phrase
   ("hey jarvus" for "hey jarvis") exactly like the phrase. Trained as "not the phrase", it teaches the
   model to ignore its own wake word.

   So before the features, Whisper listens to every sound-alike take. It leaves out those whose whole
   transcript is the phrase. A take that only contains it ("hey jarvis is") stays.

   In a test on one wake word, Whisper heard 7% of them as the phrase. Three models trained without
   those caught 71-76% of real calls at up to 3 false triggers. Three trained with them caught 41-71%.
   The models trained without them had the same or fewer false triggers in hours of talk.

   The check needs a GPU and Whisper's first download. Without them it's skipped and tried again on the
   next run. It takes about half an hour for a Standard set on one card, once: the clips stay checked
   for retrains and new versions. The Training page shows how many were left out. Turn it off with
   `check_negatives: false` under `samples:` in `project.yaml`.

   **Training recipe.** microWakeWord models train with the changes that held up best on real calls.
   They come from a side-by-side test of recipes: wakesmith's earlier one, Wake Word Studio's, and
   another community trainer's settings. The recipe uses:

   - masking (SpecAugment): two short stretches and two narrow bands are blanked in each example, so
     the model can't lean on any one moment or pitch
   - a little more EQ, pitch and color noise
   - a gain sweep inside some clips
   - real read speech ([FLEURS](https://huggingface.co/datasets/google/fleurs)) as background, as well
     as MUSAN
   - 0.10-0.21 s of quiet after the phrase, so the model fires 20-50 ms sooner
   - a loudness between -24 and +6 dB for each training clip

   microWakeWord's own loudness range, -45 to 0 dB, makes most clips very quiet. The model then learns
   that quiet sound leans toward the phrase. In one house's tests, the cutoff was set on normal-level
   audio. Three models trained at -45 to 0 dB woke by mistake 96-135 times on the same audio played
   12 dB quieter, against 76 at normal level. Three models trained at -24 to +6 dB caught as many calls
   on the quiet audio as at normal level, and woke by mistake 77-116 times. At normal level they caught
   196-200 of 242 calls, against 184-190. A range of -12 to +6 went too far: fewer false wakes, but
   quiet calls were missed. Change the range with `min_gain_db` and `max_gain_db` under
   `microwakeword:`. A wake word whose features are built already gets the new range when it trains
   again from *Features*.

   Real clips are trained as their own set, with 3 copies and weight 2.0. Real false triggers weigh 1.5
   and cost 3x a missed call. Both have their quiet cut out first, with WebRTC voice detection.

   One household's devices saved 97 calls and 447 other clips. On those, the middle of 8 candidates
   caught 24 calls at up to 5 false wakes with the earlier recipe, and 45-56 with this one (four runs).
   At up to 20 false wakes it was 58 against 70-75.

   Each piece is a `project.yaml` setting:

   - `microwakeword: spec_augment, speech_background, min_trailing_s, max_trailing_s, min_gain_db,
     max_gain_db`
   - `real: copies, negative_copies, sampling_weight, negative_weight, negative_penalty, trim_silence`
   - openWakeWord keeps its own real-clip copies, as before: `openwakeword: real_copies` 10,
     `real_negative_copies` 5

   New wake words get them all. A wake word made with an earlier wakesmith keeps the real-clip copies
   saved in its `project.yaml`, and microWakeWord's weight. That holds for both model types: `real:` for
   microWakeWord, `openwakeword:` for openWakeWord. It gets the rest on its next training run.

   Experimental settings:

   | Setting | What it does |
   |---|---|
   | `positive_augmentation: clear` under `microwakeword:` | Gives the synthetic phrase clips their own, lighter augmentation: background 5-10 dB under the phrase, more room echo, less EQ and distortion. The quiet before and after each clip is trimmed first. `standard`, the default, treats them like every other set. |
   | `augmentation: clear` under `real:` | The same for your real wake-phrase clips |
   | `variety: wide` under `samples:` | Also generates slower speech, and reads each phrase with punctuation ("hey, jarvis", "hey jarvis?"), for pauses and intonation closer to real calls. It applies to clips generated from then on. For a project whose clips are made already, train again from the first stage (*Generate*) to use it. |

   `clear` keeps microWakeWord's own loudness range, -45 to 0 dB. `min_gain_db` and `max_gain_db`
   don't apply to it.

5. **Results and export.** Results shows caught and false triggers at every cutoff. They are broken
   down by test set (your recordings, device clips, sound-alikes...), so a weak spot shows even when
   the totals look fine. Every run is shown side by side.

   Then export a `.tflite` with its manifest for ESPHome, plus a YAML snippet, and/or an openWakeWord
   `.tflite`. The Models list keeps every exported model with its checksum, cutoff and numbers. Mark
   one offered or live as it moves to your devices.

   **Misses hide.** A false wake is loud. A missed call is silent: the person just says it again. And
   device clips only hold calls a model fired or nearly fired on. So a test made mostly of device clips
   counts the misses short, and a recipe tuned on it can look better than it is. Results says so when
   that's the case. Takes from *Record a room* give a fair count, because the phone hears every call.

   **Combined model.** A Standard run trains three microWakeWord candidates. wakesmith can also average
   them into one model: Advanced > "Combine the candidates", or `wakesmith combine PROJECT`. Runs from
   different seeds make different mistakes, so averaging can smooth them out. Whether it helps depends
   on the round.

   On one household's held-out recordings, allowing the same 5 false triggers, one combined set caught
   more than its best single candidate:

   | Takes | Combined | Best single candidate |
   |---|---|---|
   | said nearby | 21 | 18 |
   | said far away | 144 | 123 |
   | said over TV | 186 | 163 |

   Another round's combined model did no better than its best single one. So check it on Results
   before choosing it. It is tested next to the single model there. Export it with
   `wakesmith export PROJECT --combined`. It is about 3x the size, with 3x the tensor arena, and uses
   only the operator types a single model uses.

   Some device runtimes load at most 256 operators per model, about 3 candidates' worth. So by default
   wakesmith combines at most the kept candidate and the next 2 best, and it refuses a combined model
   over that limit.

   A new Standard run keeps the previous round's candidates and combined model in `mww/*.previous`.
   That is their weights, models and recipe, a few hundred KB each.
   `wakesmith combine PROJECT --previous` combines that round.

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

Projects live in `~/.local/share/wakesmith/projects/<name>/`, one folder each. All settings are in
`project.yaml`. The page sets the common ones. A few you set in the file. In the table,
`microwakeword.candidates` means `candidates:` under `microwakeword:`.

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

Environment variables:

| Variable | What it does |
|---|---|
| `WAKESMITH_HOME` | moves the downloaded data (default `~/.local/share/wakesmith`) |
| `WAKESMITH_PROJECTS` | moves the projects (default `<home>/projects`) |
| `WAKESMITH_CPU=1` | `--cpu` for every command |
| `WAKESMITH_MAX_JOBS` | allows more than one run at once (default 1) |
| `WAKESMITH_LLM_URL`, `WAKESMITH_LLM_MODEL`, `WAKESMITH_LLM_KEY` | set the AI assistant's server |
| `WAKESMITH_EXPERIMENTAL_LANGUAGES=1` | turns on German |
| `WAKESMITH_DEVICE_ENGINE` | the bench's engine |

The tuning ones (`WAKESMITH_TTS_BATCH` and others) are under [Hardware](#hardware).

### AI assistant (optional)

On the Hardware page, you can point wakesmith at a language model you run yourself. Anything with an
OpenAI-style `/v1/chat/completions` works: llama.cpp, Ollama, LM Studio, vLLM. It helps in three
places. It is off until you turn it on. Nothing is sent anywhere else, and audio never is.

| Where | What it does |
|---|---|
| Training: why it stopped | wakesmith's own checks always name the common failures: out of memory, disk full, a GPU runtime problem, a missing download. *Explain this failure* sends the failed stage's log lines to your model for a plain-language cause and what to try. |
| Results: advice | Your results table goes to the model. It suggests a cutoff, whether to ship, and what to record next. It only advises, and shows the numbers it was given. |
| Everyday sentences (experimental, off) | The model writes ordinary sentences that use words of your phrase without saying it ("can you hand Jarvis the dishes" for "hey jarvis"). The synthetic voices speak them as not-the-phrase clips. Set the number of clips on the Training page. |

## Real voices

Synthetic speech gets you a working model. Real voices from the rooms your devices sit in make it
good. They are also the only honest test.

### Record in the browser

Open Real voices > Record here. Each take gets a prompt: close, across the room, TV on, quietly, and
so on. A level meter shows the input, and recording stops by itself when you finish. Give each
speaker a name. Every fourth take is kept aside for testing, and you can switch any take between
train and test. The microphone is recorded raw, with no echo canceling or automatic gain, so it is
closer to what a device hears.

![Recording takes in the browser](docs/images/record.png)

### Record a whole room

With several wake words, you don't have to open each one. *Record a room* makes one recording for
all of them.

1. Name the room and who's speaking, and tick the wake words.
2. Put the phone next to the device and press Start.
3. Follow the script on the page. You can print it. It asks for ten seconds of quiet, then three
   claps from the middle of the room, then each wake word three times from each spot. Say the spot
   out loud first ("across the room").
4. Press Stop. wakesmith finds the takes, transcribes them with Whisper and guesses what each one
   is. Whisper runs on the GPU unless a training run is using it.
5. Listen, fix the guesses and press *Send to the wake words*.

The page keeps the screen on and uploads the audio every ten seconds, so nothing is lost if it
closes.

Each take goes to its own wake word, with the room and spot as its condition. Every fourth one is
kept aside for testing. Room sound and other talk go to every wake word as not-the-phrase clips. One
wake word is never used as a not-the-phrase clip for another. Sending twice adds nothing twice.

The claps become this house's own room echoes. Turn on *Use this house's room echoes* on a wake
word's Training page (`microwakeword.house_rirs`), and training mixes them in as often as the
standard set.

From the command line: `wakesmith room list|split|send`.

### Folders

You can add clips your devices saved, or any WAV files. Other rates and stereo, such as 44.1 kHz
recordings, are converted to 16 kHz mono as they are read.

```
my_positives/
  labels.csv     optional: a "file" column (paths relative to this folder); other columns show on
                 the review page
  HELDOUT.txt    optional: one path per line. Never trained on: these are what you're scored on
  kitchen/clip-0001.wav ...   any length, any subfolders
```

The best negatives are what fooled an earlier model. Have your current wake word engine save a few
seconds of audio whenever it scores above a low threshold, then label those clips.

Hold out whole days, not random clips. Clips from one day share voices and noise, and sometimes the
same utterance is caught twice. A random split flatters the score.

### Mozilla Common Voice

Common Voice (CC0) helps with phrases made of common words. wakesmith finds the takes whose
transcript contains your phrase and cuts the phrase out with forced alignment. Then it splits them
by speaker. 40% of the speakers are a test set it never trains on. You can add the rest to training.

`wakesmith commonvoice-download` fetches Common Voice 17.0 English once, about 47 GB. The first
training run with it cuts the phrase out, which takes about 10 minutes. Later runs reuse the cuts.

Single common words have plenty: "computer" has 1,216 takes from 859 speakers. Two-word wake phrases
usually have none, and the page tells you so.

![Common Voice takes for a phrase](docs/images/common-voice.png)

### Device clips: the next round

The best negatives are what fooled the current model. Devices that save a clip when they fire
collect them for you.

Real voices > Device clips imports a folder of such clips. It reads the `.json` next to each clip,
with `at`, `device`, `model` and `score`. Then it transcribes the clips with Whisper in the
background. Whisper is installed with wakesmith. When faster-whisper, Home Assistant's engine, is
installed, wakesmith uses it.

Clear false alarms label themselves. A clip whose transcript has none of the phrase's words is
labeled "not the phrase". If the model fired on it, it waits for you instead, because a call is
often written down as "Yeah." or "Okay.". The exception: if Whisper listens again and clearly hears
no call, the clip is labeled "not the phrase" and marked *auto*.

The rest wait under *Listen*, because only a person can tell a call from the TV saying the phrase.
*Listen* puts the most useful clips first:

1. Clips where Whisper and the model disagree: Whisper heard the phrase in a near miss, or only part
   of it in a wake.
2. Clips nearest the cutoff.
3. Last, a sound another device saved too, since hearing the first one usually settles it.

*Quick check* plays them one at a time in that order. Press Y for the phrase, N for not the phrase,
L to leave it out.

Whisper listens again to a clip where it heard only part of the phrase. This time it listens for
the phrase itself, which tells a call it wrote down as "Yeah." from talk. Where it is sure, the clip
shows *Whisper listened: the phrase?* (or not the phrase). In Quick check, Enter accepts that. It is
only a suggestion until you do. On one two-word phrase's clips that a person had labeled, about 60%
of these clips got a suggestion, and 98-99% of those agreed with the person. A sync also listens
again to unclear clips from before 0.4.15. For a word without a sync folder, use *Listen again to N
unclear clips*, where Transcribe is.

*Label clear calls by themselves* is under *Sync automatically* and is off by default. When on,
clips where Whisper heard the whole phrase are labeled "the phrase" too, marked *auto*. That
includes clips already waiting when you turn it on. Use it only where no TV or speaker in the house
says the phrase. `wakesmith clips accept PROJECT --phrase` does it once.

Your labels stay yours. A label you set replaces an *auto* one. A label you clear by hand stays
cleared, and that clip waits for you. Transcribe (`clips transcribe`) labels the clear clips just as
a sync does.

Each clip shows what the device saved it as (wake, near miss, mistake, noise) and its file name.
Hover to see the full path to the original.

| Control | What it does |
|---|---|
| *Device* | With clips from more than one device, narrows the list and Quick check to one device. |
| *Saved as* | Narrows the list to one kind. |
| *Deleted clips* | Lists the deleted clips, with the original's path and whether it was removed. |
| Trash button | Press twice to delete a clip for good. It leaves training at once, and the next import or sync skips it. Not available while the word is training or syncing. |
| Scissors button | Trims a clip: drag where it starts and ends, play the part kept, save. The clip itself stays whole. *Use the labeled clips* trains and tests on the part kept, so press it again after trimming clips it already used. |

When the labels are done:

1. Choose where the held-out days start. A clip saved within a minute of a take recorded on the
   device goes the way that take goes.
2. Press *Use the labeled clips*. It won't run while a job of the word runs. It says so; use it
   after.
3. Press *Retrain from recordings*.

Or let *New version* do all of that (below).

From the command line: `wakesmith clips import|transcribe|accept|status|apply PROJECT ...`.

### Sync automatically

To keep up without doing that by hand, fill in *Sync automatically* on the same tab:

- the folder new clips arrive in
- the start of the `model` name your devices write for this word, since a shared folder holds every
  word's clips
- optionally, the time the current model went live

Then pick how syncs happen:

| Option | What it does |
|---|---|
| *Sync now* | Brings in only the clips not seen before and transcribes them. |
| *Every day at* | Runs the same for every wake word with a folder set, as a systemd user timer. Where there is none, in a container for example, the page says so and gives the cron line to use instead: `wakesmith clips sync-all`, through `docker exec` in Docker. |
| *As clips arrive* | On by default. While wakesmith is running, syncs a word a minute after a device sends it a clip through *Device upload* (below). For a burst, it syncs a minute after the last clip, but at most 10 minutes after the first. A word whose own job is running syncs when the job ends. |

Two words on one device share a folder. Give each its own model name, and each takes only its clips.

The folder is only read. Each clip is copied in, so once it is listed its original isn't needed any
more. When the folder is wakesmith's own *Device upload* folder, you can turn on *Deleting a clip
removes its original too*. It is off by default. It deletes the original's .wav and .json along with
the clip, unless another wake word syncing from that folder hasn't brought it in yet.

The Wake words card shows how many clips wait for you.

From the command line:

- `wakesmith clips sync PROJECT [--from DIR] [--model-prefix NAME] [--since TIME] [--transcribe-device auto|cpu|xpu:N|cuda:N] [--save]`
- `wakesmith clips sync-all`
- `wakesmith clips schedule [--at 03:30] [--off] [--status]`. The log is `clips-sync.log` next to the
  projects.

With `auto`, Whisper uses the GPU only while no other wakesmith job runs. A wake word whose own job
is running is skipped until the next run.

### Receiving clips from TECHO5 devices

Instead of copying clips off the devices, let them send each clip as they save it:

1. On the Hardware page, under *Device upload*, press *Create token* and copy it. It is shown once;
   wakesmith keeps only a fingerprint of it. The token lets a device add training takes, so give it
   only to your own devices.
2. On the device's setup page, choose *Send wake clips to* → *wakesmith*. Paste the URL shown next to
   the token, paste the token itself, and press *Test*.
3. Clips arrive in the *Save clips in* folder as `<device>/<kind>/<name>.wav` with their `.json`. This
   is the same layout as the device's own clip folder. Set a wake word's *Sync automatically* folder
   to it, and Sync picks them up.

Devices need to reach wakesmith, so start it with `--host 0.0.0.0` (your LAN only). With `--https`,
the device has to accept wakesmith's self-signed certificate. *Revoke* turns the inbox off again.
*Create a new token* replaces the old one.

Any other device can send to it too. Send `POST /api/clips` with `Authorization: Bearer <token>` and a
multipart form with two parts:

- `audio`: a 16 kHz mono 16-bit WAV, at most 2 MB.
- `meta`: JSON with `name`, `device`, `kind`, `at` in UTC like `2026-10-12T21:33:01Z`, `model`, and
  optionally `slot`, `score`, `cutoff`.

`GET /api/clips/ping` checks a token.

| `kind` | Use it for |
|---|---|
| `wake`, `nearmiss`, `mistake`, `noise` | A clip saved when the model fired or nearly did. |
| `gated` | A clip the device's speech gate held back. |
| `take` | A take recorded on purpose (below). |
| `ambient` | Room audio recorded on purpose. No `model`. Up to 24 MB a file, which is 10 minutes with room to spare, and at most 2 GB kept per device. Stored under `<device>/ambient/` for scoring tools and never imported as a clip. |

| Answer | Meaning |
|---|---|
| 200 `{"ok": true, "stored": "<path>"}` | Stored. It adds `"duplicate": true` when that device already sent a clip of that name. Sending again is harmless. |
| 400 | Audio or meta it can't use. The message says which. |
| 401 | Missing or wrong token. |
| 413 | A clip over 2 MB, room audio over 24 MB, or a device past its 2 GB of room audio. |
| 503 | Other uploads have kept every slot (4) busy for 30 s. Send it again. |
| 408 | The upload itself stalled for 60 s or took over 5 minutes. Send it again. |

### Takes recorded on a device

A device can also send takes of the phrase recorded on purpose, when a person starts a run of
captures on the device. Send them with `kind` = take and `word` (the wake word's model name) in place
of `model`. These fields are optional:

- `run`: one id per run. Without one, a device's takes less than 10 minutes apart count as one run,
  and a take without `at` is timed by when its file arrived.
- `index`: the capture's number.
- `frame` and `front`: which audio the device recorded.

Sync puts takes straight into that word's recordings (*Record here*), with no listening needed. It
works a run at a time. By default, *Takes recorded on a device* under *Sync automatically* holds the
first run out for the test, trains on the next, and so on. It can also train on every run, or hold
every run out.

A run recorded on purpose keeps every capture with speech in it. So a held-out run counts missed
calls honestly, which clips saved when a model fired can't.

How runs and clips are split:

- Each run keeps the role it got when its first take came in. A run recorded at the same time on
  another device gets that run's role. "At the same time" means its take is within 10 s of one there.
  A take of a call that another device recorded in the other role isn't brought in.
- A device clip saved within a minute of a take from the same device goes with that take, to training
  or to the test. From another device that heard it, the window is 10 s. The clip may be the same
  call, which mustn't be trained on in one and tested in the other. A clip saved between a training
  take and a test take is left out of both.
- The split follows the takes as they are now. A training run that includes *Your recordings* checks
  the clips in use again. A run that builds the features prepares the recordings first. Features and
  models built from other recordings are built again before anything is tested. The test never scores
  a model on recordings it wasn't trained beside. A run that starts later notes when the clips in use
  changed since, and says to train again from *Your recordings*.

### Who's speaking

*Mark who's speaking* (Device clips) walks the clips one at a time and records who says each one.
Press 1-9 for the names, 0 for someone else, X for can't tell. This is for tools that tell voices
apart; training doesn't use it. When `devices/speaker_order.txt` lists clip ids (a voice tool's
suggestions), it walks only those.

A project folder keeps these names, and each clip's original file path, on your machine. Keep that
in mind before sharing a project folder.

### Versions

Every round of training is a version of its wake word (v1, v2, ...), with a short note on what it
tried. The wake words page shows one row per word and folds out its versions.

*New version* makes the next round in one step. Find it in a word's ⋯ menu, or run
`wakesmith version PROJECT`. It takes the recipe, recordings and synthetic voices of the version
before, plus its device clips and any new ones. It keeps the newest day aside for the test, then
trains.

After its test, the model on your devices is scored on the same held-out clips. Results then says in
one sentence whether the new version is better, and how sure that is. To get that, the test clips are
drawn again at random 1,000 times, with both models on the same draws. The sentence gives the share
of draws where the new version still comes out better. Under 80%, it says the result is too close to
call.

A slider there turns each cutoff into calls missed and false alarms a day. The line under each word
on the wake words page says what to do next.

### Review labels

After a first run, *Build review list* finds the recordings the model disagrees with. These are
usually labeling mistakes. Mark what was really said, then press *Retrain from recordings*. Held-out
clips are never moved, so scores stay comparable between runs.

## Testing on a device's own engine

wakesmith's test rebuilds a device's audio front end in Python, and the steps after it are its own.
For a truer score, use the device's wake engine built as a scoring program. None ships with
wakesmith; the TECHO5 project's `vpwake` test binary is one. With it, `wakesmith bench` scores with
the real thing. It compares models at the same number of false wakes as a baseline, such as the
model on your devices:

```
export WAKESMITH_DEVICE_ENGINE=/path/to/vpwake
wakesmith bench clips.tsv live=live.tflite new=new.tflite --baseline live --cutoff 0.79 \
  --separate playing=0.75 --front zserge --gain 0 --gain -12
```

`clips.tsv` lists one clip per line:

1. a name
2. the path to a 16 kHz mono WAV
3. the label: `call`, `miss` for a call the device missed, or `false`
4. optionally, a group. Without one, the group is the part of the name before `|`.

The baseline's false wakes at its cutoff set the budget. Every other model gets the lowest cutoff
that stays within it. The table shows the calls each model catches per group. A group given with
`--separate` is matched on its own. Use it for clips that devices judge with their own threshold,
such as clips recorded while something was playing.

| Option | What it does |
|---|---|
| `--front` | The front end to score on: `zserge`, or `exact` (TFLite Micro's, also taken as `tflm`). Give it twice for both. Each model is scored without its front-end tag, so this decides. |
| `--engine` | Gives the engine instead of the variable. |
| `--prime` | Seconds of lead-in the engine hears before each clip (3). |
| `--save` | Also writes the tables as JSON. |

Scores are cached by model, clip list (with each file's size and time), engine build, front end and
gain. Adding a model scores only that one.

The engine is run with these environment variables:

| Variable | Meaning |
|---|---|
| `VPWAKE_LIST` | A file of name TAB WAV path. |
| `VPWAKE_DIR`, `VPWAKE_ID` | A folder with `<id>.json` and the model it names. |
| `VPWAKE_HA` | `0` zserge, `1` exact. |
| `VPWAKE_PRIME` | Seconds of lead-in. |
| `VPWAKE_OUT` | The file it writes: one line per clip, name TAB peak score. |

## Second-stage verifier

A wake word model listens all the time, so it has to be small. That means it fires on some sounds
that only come close. A verifier is a second small model that runs once each time the wake word
fires. It looks at the 2.1 seconds around the fire and says yes or no. On a no, the device stays
quiet.

With a verifier, the wake word can listen more readily and still wake by mistake less. A lower
cutoff lets quiet calls get through to be checked. On one household's devices, over three and a half
days, a verifier let through 14 false wakes. The wake word model alone at its usual cutoff would have
given 56. No call went unanswered. A verifier doesn't catch calls the wake word model misses; only a
better model does that.

Train it on Results with **Train a verifier**, or:

```
wakesmith verifier PROJECT
```

It takes 15 to 30 minutes on a GPU. It learns from the project's clips and, above all, from your
devices' own labeled clips (**Real voices**). It needs some of those. In our tests, a verifier trained
mostly on generated speech, with the real clips cut down to the phrase, did worse than none.

A verifier only fits the wake word model and front end it was trained with. Train it again after
every new model or front end change. Results says when one no longer fits, and Export leaves it out.

Export puts it next to the wake word model as `<name>.verifier.tflite` and `<name>.verifier.json`.
The device has to support it; TECHO5 is adding it. What a device does with it:

1. It keeps the int8 features the wake word model reads.
2. When the model fires at feature frame N, it waits for frames up to N + 10. It takes the last 210
   frames (2.1 s, oldest first) and appends 33 rows of zeros.
3. It runs the verifier: input int8 `[1, 243, 1, 40]`, output uint8.
4. The wake goes ahead when the output is 128 or more. On any error, or no answer in time, it goes
   ahead anyway.

`verifier.json` names:

- the exported wake word model's sha256 (`wake_model_sha256`), so a device can refuse a verifier made
  for another model
- its own sha256 (`verifier_sha256`)
- the front end it expects
- a suggested wake word cutoff, when one was given (`--first-stage-cutoff`)

## Where the models run

| Where | What to use |
|---|---|
| ESPHome voice satellites (Home Assistant Voice PE and others) | The microWakeWord `.tflite` with its `.json` manifest, plus a YAML snippet. |
| Home Assistant with openWakeWord (the Wyoming add-on) | The openWakeWord `.tflite`. |
| Kiosk Satellite / the Voice Satellite card | The microWakeWord export (`.json` + `.tflite`) loads there as a custom wake word as it is. A wakesmith microWakeWord model has run on a tablet with Kiosk Satellite. |
| Other microWakeWord engines (see [below](#results-from-one-household)) | Exported models record the audio front end they were trained on. |

## Other languages (experimental)

Eine Anleitung auf Deutsch: [docs/deutsch.md](docs/deutsch.md).

German wake words are off by default. Turn them on with the switch on the **Data & licenses** page.
The New wake word page then has a Language choice. From the command line, set
`WAKESMITH_EXPERIMENTAL_LANGUAGES=1`, then run `wakesmith new "hallo computer" --language de`.

A German word gets Piper's German voices: Thorsten (three models, one with eight speaking styles),
Kerstin, Eva K, Karlsson, Ramona and Pavoque. They are about 0.5 GB, downloaded the first time a
German word makes its clips. `wakesmith setup` leaves them out.

Piper ships them as ONNX. wakesmith rebuilds them as PyTorch models, so they run batched on the GPU
like the English ones: 55,000 clips in about 5 minutes on an RTX 5060 Ti. Without a GPU, they run in
onnxruntime in parallel processes. Each voice is one speaker, so every clip gets its own speed, noise
and a pitch shift (+/-12%).

In a test, a model trained on seven of them caught the eighth, a voice it had never heard, 88% of the
time (microWakeWord, cutoff 0.5). English voices reading German made it worse on that voice, so they
aren't used. Still, record real takes. They matter even more here than in English. Piper's
236-speaker German voice (de_DE-mls-medium) is left out because it says nothing intelligible.

A German word also gets:

- Sound-alikes from one-letter-sound changes, umlauts included. They are checked with German
  espeak-ng so none is pronounced like the wake word. There is no German pronouncing dictionary
  behind them yet.
- Whisper in German for device clips and recording sessions, and `trained_languages: ["de"]` in the
  exported model files.
- Everyday sentences in German, if turned on.

Common Voice isn't offered, because the set wakesmith downloads is the English one. The negative
examples (other speech, noise) are the same as for English.

| Voices | License |
|---|---|
| Thorsten, Kerstin | CC0 |
| Pavoque | CC BY-NC-SA 4.0 |
| Eva K, Karlsson, Ramona | From the M-AILABS Speech Dataset. Piper points to its terms without stating them, so wakesmith treats them as personal use only. |

## Results from one household

One home, a few phrases, small test sets: read these as a direction, not a benchmark.

### A custom two-word wake word

All rows use the same 163 held-out real clips: 94 times someone said the wake word, and 69 real
false triggers of an earlier model. They were recorded on two days that were never trained on. The
models are scored the way ESPHome runs them.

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
runtime feeds it. So on a real runtime, it lost about half its recall at strict thresholds.
wakesmith extracts features exactly as the runtime does.

### "Computer", openWakeWord, with Common Voice

Tested on takes from Common Voice speakers it never trained on, at threshold 0.5:

| openWakeWord "Computer" | Caught |
|---|---|
| A published community model | 56% |
| wakesmith, synthetic voices only | 28% |
| **wakesmith, + 795 Common Voice takes from 506 other speakers** | **76%** |

On a real Echo-style device's own saved clips, the wakesmith model fired on 2 of 43 wakes. The
community model fired on 30 at the same threshold, and on 21 at 0.99, the threshold it runs at on
that device.

### Other microWakeWord engines can disagree

Some devices run [zserge/microwakeword](https://github.com/zserge/microwakeword), a pure-Go engine
whose audio front end approximates ESPHome's. `wakesmith test --frontend zserge` scores on that front
end. Exported models record the front end their cutoff was tuned on in their metadata
(`mww_feature_frontend`). It comes from the project's `microwakeword.frontend`: `tflm` or `zserge`.
So such engines can run them on the matching one.

### microWakeWord against vsWakeWord

vsWakeWord is Kiosk Satellite's own engine: a phoneme recognizer plus a matcher. These rows use its
bundled models. Both engines run as Kiosk Satellite runs them, with its own detector settings and
default sensitivity. The audio is 24 hours that isn't the wake word: audiobooks, meetings, house
device clips, TV, MUSAN noise and MUSAN music (two thirds with vocals).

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

The bundled vsWakeWord model almost never fires by mistake. But it misses about half the calls in a
quiet room, and most of them with music on. The takes come from the same devices, which favors the
wakesmith model. The official-model rows don't have that bias.

### Why wakesmith doesn't make vsWakeWord models, for now

wakesmith had an experimental vsWakeWord trainer for a while (October 2026). It was taken out for
0.3.0.

vsWakeWord's real strength is that it hardly ever fires by mistake. Its bundled model for that wake
word didn't fire once in the 24 hours above, or on 69 recordings that had fooled an earlier model.
wakesmith's microWakeWord fired 5 times in the 24 hours. The trouble is how many real calls
vsWakeWord misses.

On a real device, a Samsung tablet running Kiosk Satellite, the same people called from around the
same room. The bundled vsWakeWord model answered about 6 calls in 20. wakesmith's microWakeWord
model, loaded into the same app as a custom wake word, answered about 9 in 10. That included calls
from across the room with the speaker facing away. It matches the held-out takes above: 45 of 94
against 87.

wakesmith's own vsWakeWord models loaded and ran in Kiosk Satellite's own runtime. The best one beat
the bundled model, but still fell short: 74 of 94 takes with 2 of the 69 false triggers. microWakeWord
caught 83 with 4 at a strict cutoff. Using vsWakeWord as a second opinion on microWakeWord's
detections did no better than simply raising microWakeWord's cutoff.

Kiosk Satellite already accepts microWakeWord models. Its users get the higher catch rate in the same
app without a second engine.

For a wake word that has to work when someone calls from across the room, missing half the calls
costs more than an occasional false trigger. The missed calls came from the phoneme recognizer. If
someone builds a better one, vsWakeWord would be worth another look. Requests with recordings are
welcome.

## Speed

Every heavy stage runs on the GPU. The original tools run most of them on the CPU. Both columns use
the same recipe and the same data, and the models score alike on test recordings.

| Stage | Original tools | wakesmith with a GPU |
|---|---|---|
| microWakeWord training, 20,000 steps | 13.6 min (its own trainer) | **3.2 min** (Arc Pro B70) · 7.5 min on the CPU alone |
| microWakeWord validation, each time | about 11 s | **about 0.4 s** |
| openWakeWord features, Standard project | 17.9 min (CPU) | **2.8 min** (Arc Pro B70) |
| openWakeWord training | 9.5 min (Keras, CPU) | **1.8 min** |
| Synthetic speech | 3-30 clips/s (CPU) | **about 80 clips/s** (RTX 5060 Ti), 50-130 per Arc card |
| Listening check (new, once per set of clips) | none | about 14 clips/s per RTX 5060 Ti: 30 min for 27,500 on one card |
| **A whole Standard run** (both model types) | **about an hour** | **15 minutes** (RTX 5060 Ti) |

Measured on a Ryzen 5 7600X with an Arc Pro B70, and on an i9-13900K with an RTX 5060 Ti. Both
whole-run figures are from the RTX 5060 Ti machine, before and after training moved to the GPU. The
whole-run time is without the listening check, which adds about half an hour on one card the first
time. The details are under Hardware below.

## Hardware

On Linux and WSL2, `wakesmith setup` looks at your PCI devices before installing anything and picks
the matching PyTorch build. Then it checks that the GPU really works, and falls back to the CPU if
not. On a Mac it installs the standard build, and training uses the Apple GPU (MPS) when it finds
one.

`wakesmith doctor` and the Hardware page show what it found and the settings that follow:

- TTS batch size, from GPU memory
- one generation process per GPU
- worker counts, from free RAM

`--cpu` on `doctor`, `train` and `serve` ignores the GPU.

| | Synthetic speech | microWakeWord training | Runs on |
|---|---|---|---|
| Intel Arc (XPU) | GPU, ~50-130 clips/s per card | GPU, ~3 min for 20k steps | 2 × Arc Pro B70, Ubuntu 26.04 |
| NVIDIA (CUDA) | GPU, ~80 clips/s on an RTX 5060 Ti | GPU, ~3 min for 20k steps | RTX 5060 Ti + i9-13900K, Windows 11 via WSL2 |
| Apple silicon (MPS) | GPU, ~60 clips/s | GPU, ~4.3 min for 20k steps | M1, 64 GB, macOS (a user's run) |
| AMD (ROCm) | GPU: supported Radeon cards on Linux | GPU | experimental |
| CPU only | ~3-30 clips/s | CPU, ~7 min for 20k steps (12 threads) | Ubuntu 24.04, 6 cores, 16 GB |

### microWakeWord training

microWakeWord training runs in wakesmith's PyTorch port of its trainer. It uses the first GPU with
at least 6 GB, else the CPU. microWakeWord itself still exports the model, so devices get the same
streaming int8 file.

With the same recipe and data on a Ryzen 5 7600X + Arc Pro B70, 20,000 steps took 13.6 minutes in
microWakeWord's own trainer. The port took 3.2 minutes on the GPU and 7.5 on the CPU alone. The
models scored alike on held-out real recordings; runs of one recipe differ as much among themselves.
The port builds batches in worker processes and validates in ~0.4 s on a GPU. microWakeWord takes
~11 s on the CPU. `WAKESMITH_MWW_TRAINER=tf` runs microWakeWord's own trainer instead.

With every stage on the GPU, a full-size (Standard) ESPHome + openWakeWord run on the RTX 5060 Ti
machine took 15 minutes:

| Step | Minutes |
|---|---|
| Synthetic speech | 5.7 |
| microWakeWord features | 0.6 |
| microWakeWord training | 2.9 |
| openWakeWord features | 2.6 |
| openWakeWord training | 3.1 |

Before training moved to the GPU, the same run took about an hour.

### openWakeWord features and training

openWakeWord features use the same GPU. The CPU cores augment the clips, and the GPU runs
openWakeWord's melspectrogram and speech-embedding models. These are ported to PyTorch and give the
same features within float32 rounding. On a Ryzen 5 7600X + Arc Pro B70, a Standard project's
features took 2.8 minutes instead of 17.9 on the CPU alone. `WAKESMITH_OWW_FEATURES=cpu` keeps them
on the CPU.

Finished features are reused while their clips, recordings and settings are unchanged. Delete
`oww/features/stamp.json` to rebuild.

The openWakeWord head trains on the same GPU too, in a PyTorch port of the Keras recipe. It uses the
same model, optimizer, schedule and batches. It starts from the Keras model's weights, and they are
copied back into it for export. It took 1.8 minutes instead of 9.5 on the 7600X, with models scoring
alike on held-out recordings. Without a GPU it trains in Keras as before. `WAKESMITH_OWW_TRAINER=tf`
keeps it there.

### CPU, memory and stability

TensorFlow, which microWakeWord uses for features and export, is kept off the GPU.
`WAKESMITH_TF_GPU=0` lets it try.

More cores make feature building and CPU training faster. microWakeWord's own trainer is mostly one
busy thread, so wakesmith gives TensorFlow at most 8 threads. `WAKESMITH_TF_THREADS` changes it.

Close other big programs, such as a local LLM, while training. Worker counts follow free RAM. Below
about 16 GB, microWakeWord's training runs out of memory; doctor and the page warn.

| Problem | Fix |
|---|---|
| The PC resets or the GPU driver crashes during the speech step | `WAKESMITH_TTS_BATCH=32` (or lower) makes smaller batches that draw less GPU power. |
| 13th/14th-gen Intel Core i7/i9 | Update the BIOS first. Older microcode can hard-reset these CPUs under load. One did, until its 2023 BIOS was updated. |
| WSL2 | Give the Linux VM at least 32 GB in `%UserProfile%\.wslconfig` (`[wsl2]` then `memory=48GB`). Training holds ~17 GB and reads ~20 GB of features, which run best from memory. |

### Intel GPU note

Use Intel's compute runtime 26.35 or newer, with IGC 2.41 or newer. Some distributions still ship
version 26.05. It runs a few of PyTorch's GPU operations wrong: `nonzero`, `unique` and everything
built on them. The bad results cut synthetic clips short and can fault the GPU. `wakesmith doctor`
tests for it and names the fix.

A crashed GPU job can leave the `xe` driver stuck. After that, anything that opens the GPU hangs
until a reboot. wakesmith runs previews on the CPU and times out GPU detection instead of hanging.
If `wakesmith doctor` says the GPU driver isn't responding, reboot.

A job that outgrows the card's memory spills into system RAM, so keep `WAKESMITH_TTS_BATCH` at or
below the default.

## Status

wakesmith trains the microWakeWord and openWakeWord models running on the Echo-style devices of one
household. It runs on:

- Linux: Ubuntu 26.04 with two Intel Arc cards, and a CPU-only Ubuntu 24.04 virtual machine
- Windows 11 through WSL2, with an NVIDIA card
- macOS with Apple silicon: a user's M1, with every heavy stage on the Apple GPU. Reports from more
  Macs are welcome.

English is the language. German is experimental ([Other languages](#other-languages-experimental)).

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
