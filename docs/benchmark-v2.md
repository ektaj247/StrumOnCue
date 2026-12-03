# Benchmark v2

Drafted 2026-11-29; its patterns, tempos and split are what strumming RL trains and tests on ([strum/strum_patterns.py](../strum/strum_patterns.py), [rl-strumming.md](rl-strumming.md)).

The first benchmark (`manifests/benchmark_v1.json`) has 4 chords, 3 patterns and 3 tempos. Since then the chord table was frozen at 28 chords and the demo songs brought five more patterns and five more tempos. On 2026-11-29 we decided to cover all strum patterns and tempos used in the demo, where feasible, plus patterns that add value, and three extra test factors: whether the arm placement moves in a change, look-ahead, and instrument shift. This is the proposal; the held-out chord changes are chosen separately, before any new change is run ([roadmap.md](roadmap.md), section 2). Nothing here is in the RL task yet: patterns and tempo enter it with the timing stage ([experiment-design.md](experiment-design.md), section 7).

## What the fretting hand actually faces: the window

For the fretting hand a pattern and a tempo matter through one number: the window, the time from the end of the last stroke of one chord to the moment the first stroke of the next reaches the strings. Measured for the scripted player (`experiments/hand_pose/song_player.py`, 2026-11-28/29): an easy change (no arm move) is ready in about 130 ms; the hardest so far, C→Dsus2 with an arm move, needs about 250 ms.

Shortest window per pattern and tempo (ms), with a chord change at the start of every cycle (and at slot 8 for P6):

| Pattern | 67 | 70 | 90 | 102 | 110 | 118 | 120 | 138 |
|---|---|---|---|---|---|---|---|---|
| P1, P5, P8 (gap before the change) | 823–3509 | 784–3356 | 594–2594 | 515–2280 | 472–2109 | 435–1961 | 427–1927 | 362–1666 |
| P2, P3, P4, P6, P7 (a stroke in the slot before) | 375 | 356 | 260 | 221 | 200 | 181 | 177 | **144** |

Every combination is feasible for easy changes; a change with an arm move needs a window of about 250 ms or more (P2–P7 at 90 BPM or slower).

## Patterns (8): the three of v1, the demo's, and one that adds a new case

| | Pattern | Slots | From | What it adds |
|---|---|---|---|---|
| P1 | `D.D.D.D.` | 8 | v1 | Downstrokes only, on the beat: generous windows |
| P2 | `DUDUDUDU` | 8 | v1 | Densest: a stroke in every slot, the shortest windows |
| P3 | `D.DU.UDU` | 8 | v1; Fly Me to the Moon | Syncopated island strum |
| P4 | `D.D..UDU` | 8 | Riptide | A rest in the middle of the bar, then three strokes into the change |
| P5 | `D.mD..m.` | 8 | Stand By Me | **Mutes** (the strumming hand stops the strings); a long, quiet window before each change |
| P6 | `d.d.d.dd.d.dd.d.` | 16 | Viva la Vida | Two-bar cycle, two downstrokes in a row, a change half a beat before the bar (anticipation) |
| P7 | `D.dudu` | 6 | Can't Help Falling in Love | **3/4 meter**: a different cycle length |
| P8 | `D.......` | 8 | Riptide pre-chorus (single held strums) | One strum held for a whole bar: tests holding a chord long without drifting, and the widest window |

Considered and not added: swung eighths (Fly Me to the Moon is a swing tune) as a timing modifier on P3 rather than a new pattern (later, if time allows); fingerpicking (a different right hand).

## Tempos

All demo tempos, plus v1's: training levels 70, 90, 110, 120 BPM (67 ≈ 70, 118 ≈ 120 merged); held-out tempo values 102 (between training levels) and 138 (faster than any training tempo). The strumming hand plays every pattern at these tempos with every note on time (alternating strokes up to at least 240 BPM, back-to-back downstrokes up to 160, mutes up to 138; hand-pose log, step 62).

## Three test factors (2026-11-29)

| Factor | Levels | Why | Built |
|---|---|---|---|
| **Arm placement move** in a chord change | yes / no (slide over 1 mm or wrist over 0.02 rad) | The slowest part of a change is the per-chord wrist tilt and forearm slide, not the fingers. Of the 756 directed changes among the 28 chords, 494 move the arm, 262 do not. A clean difficulty label | `song_player.py` labels every change (`arm_move`) |
| **Look-ahead**: how long before a change the next chord is known | full / 250 ms / 150 ms | Songs need the next chord early; the RL policy will see it as an observation (Synchronize Dual Hands uses five chords ahead) | `song_player.py --lookahead`; RL observation at the timing stage |
| **Instrument shift**, unknown to the hand | 0, 1, 2 mm along / across the strings / off the fretboard | Robustness; open-loop plans cannot adapt, a learned closed-loop policy can | `song_player.py --shift-mm` |

Scripted player on Riptide (8 bars): look-ahead 250 and 150 ms both 5 of 5 changes on cue; shift up to 2 mm along the strings or 1 mm across or off the fretboard: all notes right; 2 mm across the strings: 2 of 5 changes fail, 10 notes wrong.

The five demo songs (hand-pose log, step 69) confirm the arm factor: every change without an arm move was on cue (75 of 75); of those with one, 23 of 112 at default settings.

## Held-out design (proposal)

1. **Unseen chord changes** (chosen by structure, matched to training changes of the same kind; now also matched on arm move yes/no).
2. **Unseen pattern × change combinations**, as v1's P3-into-F.
3. **Unseen pattern × tempo combinations** (for example P6 at 120).
4. **Unseen tempo values** 102 and 138.
5. **Songs** as long held-out tests, each at its own tempo and pattern.

Size: with about 30 training changes, 8 patterns and 4 training tempos, 960 training tasks before held-out removal; the RL task samples them, so the count does not change training time per iteration.

## Measures

The sound rule decides whether each chord sounds right; beside it, contact cleanliness, force margin and the ready margin (how long before the strum the new chord is right), the "on cue" measure ([risks.md](risks.md), entry 6).
