# Roadmap

Updated 2026-11-30. Results so far are in [final_report.md](final_report.md) and the [hand-pose log](../experiments/hand_pose/README.md).

## This week

- **Presentation, December 3** (in class, 4:00 to 7:20 pm). At most 4 min 30 s per team, strictly timed, then 30 s to switch laptops, no questions. It should cover the problem and motivation, the approach, progress and results, challenges and remaining work, with figures and short videos rather than text-heavy slides.
- **Report, December 6**, 11:59 pm Pacific, PDF on Brightspace: six pages of written content, plus references and appendices. Draft: [report/report.md](report/report.md).
- **Title:** *Learning to Play Ukulele with Robot Hands*.

Order of work:

1. RL scores from the three seeds on the development and training changes; the held-out changes once, after we agree the setup is frozen.
2. Slides, with the RL numbers filled in.
3. The report.

Fly Me to the Moon was recalibrated with a 10× stiffer arm on 2026-11-30: 41 of 69 changes on cue (was 24) and 98.2% of notes. The changes still late are limited by finger travel (hand-pose log, step 71).

## How the chord list was reached

The table was frozen on 2026-11-23 with **28 chords** ([chords/chord-table.md](chords/chord-table.md)), all with soft fingertip pad A: every open chord except D and Eb, plus barre Dsus2. All 28 pass the sound rule and the strict rule. The steps before the freeze:

1. **Am7** (0 0 0 0) was added to check that calibration accepts a chord with no pressed strings. It adds changes where every finger lifts.
2. **Failed chords were retried** using the contact measurements (hand-pose log, step 37). For Dm and Fm, the finger at the nut-side end of a shared fret landed on the fret-1 wire or the nut; a larger nut-side margin (6 mm, against 3 mm on the bridge side) fixed Dm. D and Dsus2 jam before the fingers reach the strings. Dsus2 later passed as a barre (one finger across two strings); D still fails, including with the big-hand fingerings in [research/ukulele-technique.md](research/ukulele-technique.md).
3. **Barre chords** needed new code: one finger on several strings, the middle segment allowed to press, and a flat-finger target. Chosen to test:

| Chord | Frets (G C E A) | Shape | Why |
|---|---|---|---|
| Gmaj7 | 0 2 2 2 | one finger across C, E, A at fret 2 | Same shape as Cm one fret lower |
| Cm | 0 3 3 3 | one finger across C, E, A at fret 3 | Pairs with Gmaj7 |
| Bb | 3 2 1 1 | index across E and A at fret 1, middle C2, ring G3 | Partial barre, very common |
| B7 | 2 3 2 2 | index across all four strings at fret 2, middle C3 | Full barre within fret 3 |
| D (barre form) | 2 2 2 0 | one finger across G, C, E at fret 2 | The big-hand fix for D |
| Gm7 | 0 2 1 1 | index across E and A at fret 1, middle C2 | Small partial barre |
| Eb | 0 3 3 1 | ring finger across C and E at fret 3, index A1 | The ring finger covers two strings |

4. **Fret 4** was added because the songs need Em, Fmaj7, E and C#m. The ukulele model already had five frets, so only the policy's goal input changed (one-hot over frets 0 to 4, 20 numbers instead of 16). Bm, the barre E and B use fret 4 too and were tested with the barre chords.

Barre chords get their own hand placement (two more forearm slides of up to 30 mm, `barre_place.py`). Fm was handled with the planner keeping fingers off the palm; E by spreading the pressing fingers slightly before landing. Barre chords were closed on 2026-11-23 (hand-pose log, step 55): the hand cannot bend its fingertip joint backward, which they need.

## Held-out chord changes

Chosen before any new chord change was run: every directed change among the RL chords is labelled by structure and split into training, development and final held-out changes with matched controls. Result: 518 / 66 / 66 ([rl-fretting.md](rl-fretting.md), "Human-like setup").

## Songs

Songs are for evaluation and the demo, not for training: training on whole songs would skew the data toward common changes. They add a long-horizon test (dozens of changes in a row), a realistic mix of changes, and a natural held-out case (a song never practised as a whole, made of practised changes).

**Song pool.** Seven songs from Ultimate Guitar ukulele charts, chosen to cover different chords, progressions, speeds and strums:

| Song | Chart | Strum | What it adds |
|---|---|---|---|
| Fly Me to the Moon (Frank Sinatra) | [335196](https://tabs.ultimate-guitar.com/tab/frank-sinatra/fly-me-to-the-moon-chords-335196) | island strum `D.DU.UDU` | 12 chords, jazz changes |
| Death Bed (Powfu) | [3119621](https://tabs.ultimate-guitar.com/tab/powfu/death-bed-coffee-for-your-head-ukulele-3119621) | `D DU UDU UDU UDU`, once per chord | One loop; Gmaj7 to Cm barre pair |
| Hey, Soul Sister (Train) | [1443848](https://tabs.ultimate-guitar.com/tab/train/hey-soul-sister-ukulele-1443848) | | E, B, C#m |
| Stand By Me (Ben E. King) | [73005](https://tabs.ultimate-guitar.com/tab/ben-e-king/stand-by-me-chords-73005) | `D.mD..m.` with mutes | F#m, D |
| Viva la Vida (Coldplay) | [1383292](https://tabs.ultimate-guitar.com/tab/coldplay/viva-la-vida-ukulele-1383292), capo 1 | `d.d.d.dd.d.dd.d.` ([chart](songs/viva-la-vida-strum.md)) | Bm, steady driving rhythm |
| Riptide (Vance Joy) | [1391193](https://tabs.ultimate-guitar.com/tab/vance-joy/riptide-ukulele-1391193), capo 1 | `D.D..UDU` | Fmaj7 in the bridge, fastest changes |
| Can't Help Falling in Love (Elvis Presley) | [1482967](https://tabs.ultimate-guitar.com/tab/elvis-presley/cant-help-falling-in-love-ukulele-1482967) | waltz `D.dudu` per 3/4 bar | B7, the only 3/4 song and the slowest |

The seven songs use 23 chords. Count on Me and Love Story were considered and dropped.

**Demo set.** The demo plays only sections whose chords are in the frozen table. D is played as Dsus2 (2 2 0 0, a common substitute). Death Bed (needs Gmaj7 and Cm) and Hey, Soul Sister (needs B) are left out because of the barre limit.

| Song | What we play | Chords | Tempo |
|---|---|---|---|
| Fly Me to the Moon | whole song | Am Dm7 G7 Cmaj7 F Dm E7 A7 C E Fm G | 120 BPM |
| Riptide | the loop (bridge not written yet) | Am G C | 160 BPM (fails from 170) |
| Stand By Me | whole song | A F#m Dsus2 E | 118 BPM |
| Viva la Vida | intro, verses, interludes, outro (choruses need Bm) | C Dsus2 G Em | 138 BPM |
| Can't Help Falling in Love | intro and verses (middle section needs B7) | C G Em Am F | 67 BPM |

The demo uses 17 chords, none of them barre chords. Riptide and Viva la Vida match the recording's key only with a capo, which matters when singing over the track.

**Voice.** We plan to publish a few songs in two versions, music only and with our singing, to show the timing is good enough to sing with. A vocal recording of a song under copyright is a cover; check what is allowed where it is posted.

## Project webpage

A public page for what the presentation and report cannot hold, built once results are ready: the problem in manipulation terms, the testbed, the human-like grip with pictures (including failures), the chord table, results with matched controls, song videos, future work and how to reproduce the results. Style: light background with the ukulele's wine red and the dark fretboard tone.

## After the project

Bendable strings, as a separate experiment: [future/deformable-strings.md](future/deformable-strings.md).
