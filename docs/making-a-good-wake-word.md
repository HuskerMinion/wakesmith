# What it takes to make a good wake word

About 200 real calls gets a usable wake word, and about 800 gets close to the best. This guide says what to expect before you start: what to record, how much, and how long each step takes.
The numbers come from tests on one household's own wake word, rebuilt from scratch many times with
different amounts of recordings.

## The short version

- A wake word trained only on synthetic voices is a starting point, not a finished word. It hears real
  voices too quietly to work at a normal cutoff.
- Real calls fix that. About 200 calls gets a usable word, about 800 gets close to the best, and about
  2,000 matched our household's live word.
- Words trained on fewer than about 800 calls hear quiet speech less well. From 800 calls up, quiet
  calls are caught as well as normal ones.
- Everyone who will use the word needs to record calls. A word trained on one person's voice missed most
  calls from the other person.
- Record room audio (talk, TV) along with the calls, not instead of them. A modest amount is enough.
- Keep your most recent two weeks of labeled clips out of training, so wakesmith can test its
  candidates on them. Train 5 candidates and combine them. Single runs vary a lot, and the test picks
  the good ones.
- Tell wakesmith which audio front end your devices use, so the test scores the way your devices hear.

## Step by step

| Step | What you do | Your time | Computer time |
|---|---|---|---|
| 1. Make the project | Install wakesmith, type the phrase | 15 min | |
| 2. First model | Train with synthetic voices only | | 20–40 min with a GPU |
| 3. Record calls | Say the wake word in your rooms, every person in the home | about 1 h per 200 calls, over a few days | |
| 4. Record room audio | Normal talk, TV, music in the same rooms | a few minutes to set up | runs by itself |
| 5. Label | Check each clip is a call or not | 1–2 s per clip | |
| 6. Train again | Hold out the last two weeks, 5 candidates, combined | 5 min | about 15–30 min with a GPU |
| 7. Try it | Call it from each room, near and far, quiet and loud | 30 min | |
| 8. Improve | Label its false wakes and misses after a week, train again | 30 min a round | |

Your-time figures are estimates. Computer times are from a PC with one mid-range GPU.

### 1. Make the project

Type the phrase. wakesmith suggests sound-alikes to reject and makes thousands of synthetic takes.

### 2. First model

This model is for getting started. It scores real calls very low. It would need a cutoff near 0.03 to catch them, and that isn't safe on a device. Use it to get going, not as the finished word.

### 3. Record calls

This is the real work, and it is what makes the word good.

| Calls recorded | What to expect | Cutoff it needs, ESPHome | Cutoff on our devices |
|---|---|---|---|
| none | Catches most calls only at a very low cutoff. Not usable as is. | 0.04–0.11 | 0.03–0.09 |
| 25 | Catches more calls than none, but still needs a very low cutoff. | 0.08–0.13 | 0.08–0.18 |
| 50 | About the same as 25. | 0.08–0.12 | 0.09–0.37 |
| 200 | Usable. Misses more quiet calls. | 0.18–0.26 | 0.41–0.56 |
| 800 | Close to the best. Quiet calls are fine. | 0.42–0.48 | 0.38–0.68 |
| about 2,000 | Matched our household's live word. | 0.51–0.54 | 0.72–0.80 |

Each row counts every call you recorded, the two held-out weeks included (step 6).

The cutoff depends on the device's audio front end. The same model needs a different cutoff on ESPHome than on our devices. Use the table to know roughly where you'll land. Pick your own cutoff after
a week of use, by how many false wakes a day you get.

Spread the calls across everyone who will use the word, and across the rooms where it listens. In our
test, a word trained on 240 calls from one person caught most of that person's calls but well under half
of the other person's. Part of that gap is rooms, because each person mostly used different rooms.

### 4. Record room audio

Normal life in the same rooms: conversation, TV, music, short replies like "yeah" and "okay". Those short
replies are the most common false wakes we saw.

Room audio only helps once you have calls. Room audio with no calls made the word worse than recording
nothing: it caught about 10% fewer calls. With 50 calls, a little room audio did as well as a lot.

### 5. Label

Every clip needs a label: a call, or not a call. Don't treat clips as "not a call" without listening.
Calls made while music or speech was playing often sound unclear, and in our data most of those were
real calls.

### 6. Train again

Change three settings before you train again.

1. Hold out recent clips. On the Device clips page, set "hold out from" to about two weeks before
   your newest clip. wakesmith doesn't train on those clips. It uses half of them to pick its best
   candidates and the other half to report honest results. Hold out whole days, not random clips.
2. Train 5 candidates and combine them. Runs of the same recipe differ a lot. With 5 to choose from,
   wakesmith leaves out the weak ones and combines the best 3. Combined models were steadier and
   better than single ones at every level we tried.
3. Set the front end your devices use: `frontend` under `microwakeword:`, `tflm` for ESPHome. Then
   candidates are scored the way your devices hear.

In our test, these three settings together beat training on every clip with 3 candidates. That held even though the held-out clips weren't trained on. We changed them together, so we can't say
which one matters most.

### 7. Try it

Call it from every room, near and far, in a normal voice and quietly, with the TV on and off. Rooms
differ: one room in our test rejected far more of its own calls than another.

Calls made while the device plays music or speaks score lower, and playback brings more false wakes.
If your device allows it, give it a separate cutoff while it plays. Ours use 0.75 while playing.

If more than one device can hear you, check that only one answers. On our devices that needs the same
word on every device.

### 8. Improve

After a week of use, label its false wakes and missed calls and train again. Each round adds the
calls that matter most. Move the "hold out from" date forward each time, so the test is always the
newest two weeks.

## How good can it get?

Our household's live word was trained on about 2,000 labeled calls over two months, plus extra steps
that stock wakesmith doesn't have. The path above, with about 1,650 calls trained on and two weeks
held out, matched it. We compared at the same number of false wakes, on calls from the weeks after
training:

| | Calls caught of 490 | Same, 12 dB quieter |
|---|---|---|
| Live word | 418 | 427 |
| Path above, 3 runs | 408–435 | 420–440 |

Two of the three runs beat the live word, and all three caught about as many calls on the standard
ESPHome front end.

All three runs held up when people spoke 12 dB more quietly. They caught as many calls, and woke by mistake about as often as the live word: 66–81 times against 76. Earlier runs without the held-out test sometimes woke by mistake up to 50% more on quiet audio. wakesmith now checks each candidate on quieter audio and passes over one that gets worse. If yours wakes by mistake more when the room is quiet, train again.

With fewer calls, false wakes on quiet audio stayed low at every step, but quiet calls were missed
more. On our devices, words from 200 calls or fewer caught 7–53 fewer of 242 test calls when people
spoke 12 dB more quietly. From 800 calls up, they caught as many.

## What we couldn't test

- Takes recorded on a phone or computer. All our calls were captured by the devices themselves.
- Children, accents, and homes other than ours. Our calls come from two adults.
- Distance. We have no measured distance data.

Treat the numbers above as a guide for a similar home, not a promise.
