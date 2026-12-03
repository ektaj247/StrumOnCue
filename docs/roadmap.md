# Roadmap

Results: [project-notes.md](project-notes.md). Experiments: [experiment-plan-v3.md](experiment-plan-v3.md).

## This week

- **Presentation, December 3** (in class, 4:00 to 7:20 pm). At most 4 min 30 s per team, strictly timed, then 30 s to switch laptops, no questions. It should cover the problem and motivation, the approach, progress and results, challenges and remaining work, with figures and short videos rather than text-heavy slides.
- **Report, December 6**, 11:59 pm Pacific, PDF on Brightspace: six pages of written content, plus references and appendices. Draft: [report/report.md](report/report.md).
- **Title:** *Learning to Play Ukulele with Robot Hands*.

Experiments done: RL v3 and the timing stage, strumming RL, held-out evaluation and the two-hand songs ([rl-levels.md](rl-levels.md)). Left: the report.

## Chord list

Frozen 2026-11-23: 28 chords ([chords/chord-table.md](chords/chord-table.md)), every open chord except D and Eb plus barre Dsus2, all with soft fingertip pad A. Barre chords were closed because the hand cannot bend its fingertip joint backward (hand-pose log, step 55). Fret 4 is included, so the policy's goal input covers frets 0 to 4.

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
