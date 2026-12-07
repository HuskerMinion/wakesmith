## What's new in 0.4.14

**German voice downloads work again.** The German voice thorsten-medium was replaced upstream on
2026-11-09, so a new install failed its checksum. The voices and datasets wakesmith downloads from
Hugging Face now come from a fixed version of their source, so a later change there can't break new
installs.

**A better pick among candidates.** Candidates are now compared at matched false-trigger rates (each
at its own cutoff, for a few false-trigger budgets) instead of at one fixed cutoff, where the
candidate that caught the least often looked best. With at least 8 held-out takes recorded on a
device in the pick half, the pick counts the takes each candidate catches first.

**Combined models that more devices can run.** The combined model now averages its candidates with
one concatenation and one fully connected layer, ops a single microWakeWord model already uses, so
device runtimes that load only those can run it. By default it takes the kept candidate and the next
2 best, and it is refused when it would need more than 256 operators. A combined model built
before 0.4.14 keeps the old layout: run *Combine* (`wakesmith combine`) again and export it again for
devices; one over 256 operators (4 or more candidates) is refused when you export it (a training
run exports the kept candidate instead, with a warning), so combine 3.

**The front end travels with the model.** The exported microWakeWord model records the front end its
cutoff was tuned on (the project's `microwakeword.frontend`, `tflm` or `zserge`) in its metadata
(`mww_feature_frontend`), so engines that offer both can run it where the cutoff holds. The tag
is the front end the candidates were picked on, even if the setting changes later (for a pick
made before 0.4.14, the current setting).

**Device clips.** The Device clips list shows what each clip was saved as and its file name (clips the
speech gate held back show as "held back"), and filters by kind; deleted clips are listed. A device clip
saved within a minute of a take recorded on that device (10 s on another one) goes with that take, to
training or to the test (it may be the same call; one between a training take and a test take is left
out), checked again for the clips in use by every training run that includes *Your recordings* (a run
that builds the features prepares the recordings first, features and models built from other recordings
are built again before anything is tested, and the test never scores a model on recordings other than
the ones it was trained beside), so the split can differ from 0.4.13's; a take run recorded at the same
time on two devices gets one role (a take of a call another device recorded in the other role isn't
brought in). *Use the labeled clips* is now refused while a job of that word runs (use it after the job
ends). A word syncing from the Device upload folder can also remove a deleted clip's original. Device
upload now accepts clips the device's speech gate held back, and room audio (up to 10 minutes a file, 2
GB per device) kept for scoring only, never imported for training. An upload can now also get 503 (every
slot busy for 30 s) or 408 (stalled for 60 s, or over 5 minutes): send it again. *Mark who's speaking*
records who says each clip, one clip at a time (keys 1-9, 0, X), for tools that tell voices apart;
training doesn't use it.

**Without systemd** (in a container, say), the daily sync control says so plainly and gives the cron
line to use instead.

**Experimental settings** (defaults unchanged): `microwakeword.positive_augmentation: clear` and
`real.augmentation: clear`, a lighter augmentation for the wake phrase clips that trims only the quiet
at each clip's ends; `samples.variety: wide`, slower and punctuated synthetic speech, for clips
generated from then on (train again from *Synthetic speech* to use it on an existing word).

Models and features built by 0.4.13 or older are built again on the first training run after updating
that prepares *Your recordings* (a full retrain of that wake word); until then they stay as they are.

To update: the Update button on the Hardware page, or by hand:
`uv tool install --python 3.12 --force ./wakesmith-0.4.14-py3-none-any.whl`, then `wakesmith setup`.

Earlier: a fair test from device takes, candidates that fire too soon passed over and training that leaves a full GPU alone in
[0.4.13](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.13), device clips as they arrive, sorting, deleting and trimming them, and takes recorded on
the device in [0.4.12](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.12),
a training recipe that catches about twice as many real calls, recordings at any sample rate and the
"misses hide" note in
[0.4.11](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.11), the device inbox in
[0.4.10](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.10), candidates on every GPU at once and a kept candidate that catches calls in
[0.4.9](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.9), the listening check, the Real voices guide and updating from the page in
[0.4.8](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.8), a smith at the forge while you train and `test --model` keeping the project's results in
[0.4.7](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.7), Macs with Apple silicon and the folder summary in
[0.4.6](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.6), Also written as, play buttons that show what's playing and the version's folder in
[0.4.5](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.5), Wake words page menu fixes in
[0.4.4](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.4), macOS training fixes (workers, RAM, open-file limit) in
[0.4.3](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.3), macOS job start and Training page fixes in
[0.4.2](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.2), install fixes in
[0.4.1](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.1), German wake words (experimental) in
[0.4.0](https://github.com/HuskerMinion/wakesmith/releases/tag/v0.4.0).
