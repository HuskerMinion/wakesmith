## What's new in 0.4.18

### Fewer false wakes on quiet audio

wakesmith now trains each clip at a loudness between -24 and +6 dB. Before, it used microWakeWord's
range of -45 to 0 dB. That made most training clips very quiet, so models learned that quiet sound
leans toward the wake word.

In one house's tests, three models trained the old way woke by mistake 96–135 times on audio played
12 dB quieter, against 76 at normal level. Trained the new way, they woke by mistake 77–116 times, and
they caught as many quiet calls as normal ones. At normal level they caught 196–200 of 242 calls,
against 184–190 before.

You can change the range with `min_gain_db` and `max_gain_db` under `microwakeword:`. A wake word gets
the new range the next time it trains from *Features*.
Until then, a verifier keeps training at the range its wake word model learned at, and says so.

### A quiet check when picking candidates

When you hold out clips, wakesmith now also scores each candidate on the held-out clips 12 dB quieter.
It passes over a candidate that wakes by mistake clearly more there, about 25% more than at normal
level. Turn it off with `quiet_check: false` under `microwakeword:`. It is a guard: in our tests the
combined models came out about the same with or without it.

### Fixes

- A feature build now stops with a clear message when microWakeWord isn't installed. Before, it hung.
- `wakesmith doctor` and `wakesmith serve` now report free disk space before setup has made the data
  folder. They measure the nearest folder that exists.

### Docs

The README and the other docs are rewritten to be shorter and easier to read.

## What's new in 0.4.17

**wakesmith starts again with PyTorch 2.16.** PyTorch 2.16, released in December 2026, dropped a feature
the built-in voice generator still used, and `wakesmith setup` installs the newest PyTorch on a Mac, on a
computer with an Intel graphics card and wherever it picks the CPU (no supported graphics card, or
`--cpu`), so on a new install the page (`wakesmith serve`), training, `wakesmith archive` and `storage`
stopped as they started, with "module 'torch.jit' has no attribute 'script'", and `wakesmith version`
made the new version but stopped before training it (delete that version on the page, in its ⋯ menu, and
run `wakesmith version` again: training it as it is would skip the new clips and the held-out day).
Setup, `wakesmith doctor` and the other commands still ran. Now the generator doesn't use that feature,
and gives the same voices: in our tests on a CPU the voices came out bit for bit the same as in 0.4.16 on
the same PyTorch, and trained models and verifiers scored the same on 2.16 as on 2.15. An NVIDIA or AMD
install whose graphics check passed wasn't affected (one whose check failed got the CPU build, and was).

## What's new in 0.4.16

**A second-stage verifier.** A small second model that double-checks each wake: the device runs it once
whenever the wake word fires and stays quiet when it says no, so the wake word can listen more readily
and still wake by mistake less. On one household's devices it let through 14 false wakes in three and a
half days where the wake word model alone would have given 56, and no call went unanswered. Train it on
Results with *Train a verifier* (or `wakesmith verifier PROJECT`); it needs some of your devices' own
clips labeled under Real voices. Export puts it next to the wake word model; one built for another
model or front end is left out, and Results says so. The device has to support it (TECHO5 is adding it). See
[Second-stage verifier](README.md#second-stage-verifier).

**A crash is no longer reported as running out of memory.** When a library inside a job crashed (a
"double free" in TensorFlow's export, a segmentation fault), the failure page could say the system ran
out of memory, because it read the word "killed" in a line of wakesmith's own code quoted in the log. It
now says a library crashed. Only a "Killed" the way the shell writes it counts as the system stopping
the job, and `std::bad_alloc` and "Cannot allocate memory" count as running out of memory.

## What's new in 0.4.15

**How sure the verdict is.** After a new version's test, Results says not only whether it is better than
the model on your devices but how sure that is: the test clips are drawn again at random 1,000 times
(both models on the same draws, the cutoff picked again each time), and the sentence says in what share
of the draws the new version still comes out better. Under 80% it says the result is too close to call,
and the wake words page says so too.

**The most useful clips first under Listen.** *Listen* and *Quick check* now start with the clips where
Whisper and the model disagree (Whisper heard the phrase in a near miss, or only part of it in a wake),
then those nearest the cutoff; a sound another device saved too comes last.

**Whisper listens again to unclear clips.** For a clip where Whisper heard only part of the phrase, it
listens again for the phrase itself, which tells a call written down as "Yeah." from talk. Where it is
sure, the clip shows *Whisper listened: the phrase?* (or not the phrase), and in Quick check Enter
accepts it. A sync also listens again to unclear clips from before this version; on the page, *Listen
again to N unclear clips* does it for a word without a sync folder. If listening again fails (Whisper
can't load, out of memory), the sync goes on, says why, and tries those clips again next time.

**Fewer clips labeled "not the phrase" by mistake.** A clip the model fired on is no longer labeled "not
the phrase" just because Whisper heard none of the words: a call is often written down as "Yeah." or
"Okay.". It waits under *Listen*, unless Whisper, listening again, clearly hears no call; then it is
labeled "not the phrase" and marked *auto*. This also applies to such clips still waiting from an
earlier version. Labels already set are kept.

**Label clear calls by themselves (optional, off by default).** With *Label clear calls by themselves*
on (under Sync automatically), clips where Whisper heard the whole phrase are labeled "the phrase" without
a listen, marked *auto*. Turning it on labels the clips waiting now too. Leave it off if a TV or speaker
in the house says the phrase. `wakesmith clips accept PROJECT --phrase` does the same once.

**Your labels stay yours.** A label you set replaces an *auto* one. A label you clear by hand stays
cleared: the clip waits for you and is never labeled again by itself (for labels cleared from this
version on).

**Transcribe labels the clear clips too.** `wakesmith clips transcribe` (and Transcribe on the page) now
labels the clear clips as a sync does.

**`wakesmith bench`: compare models on a device's own wake engine.** If you have a device wake engine
built as a scoring program (see [Testing on a device's own
engine](README.md#testing-on-a-devices-own-engine)), `wakesmith bench` scores your models with it (the
device's own front end, smoothing and lead-in, on the zserge or exact front end, at any input gain) and
compares them at the same false-wake count as a baseline model, such as the one on your devices: calls
caught per group of clips, with groups such as clips recorded while something was playing matched at
their own cutoff. wakesmith's own test stays the quick one; the bench is the check before a model goes
to devices. No engine ships with wakesmith.
