# Project notes

Details behind the report ([report/report.md](report/report.md)). Next experiments: [experiment-plan-v3.md](experiment-plan-v3.md). CSCI 645, Fall 2026, Ekta Jichkar and Jithin Rajan. Report due December 6 (six pages plus references and appendices).

## Status

| Part | Status | Source |
|---|---|---|
| Ukulele model, note detector | Done | `strum/ukulele.py`, `strum/strumming.py` |
| Scripted player, first setup (palm down, four chords) | 10/10 training changes; both hands 240/240 notes | [ik-planner-coverage.md](experiments/ik-planner-coverage.md) |
| Human-like grip (palm under the neck, real gravity, soft pads) | Done | [hand-pose log](../experiments/hand_pose/README.md) |
| Chord table | 28 chords (27 of 29 open, barre Dsus2); barre chords limited by the hand (1 of 14 as built, 6 of 14 with a backward-bending fingertip) | [chords/chord-table.md](chords/chord-table.md) |
| Strumming hand | Any pattern and demo tempo, every note within ±5 ms | hand-pose log, steps 60, 63 |
| Songs, both hands, with sound | Five songs; changes on cue 75/75 without an arm move, 23/112 with one | hand-pose log, steps 61–71 |
| RL v2, fretting (26 chords, 518/66/66) | Three seeds; dev sound 44.7%, no gap to matched training changes; 12 chords never learned | [rl-fretting.md](rl-fretting.md), [rl-results.md](rl-results.md) |
| RL v3, timing stage, strumming RL, held-out | Planned | [experiment-plan-v3.md](experiment-plan-v3.md) |

## Scripted player

**First setup** (palm down, native MuJoCo 3.1.4):

| Check | Result |
|---|---|
| Hold each chord 60 s | 4/4, 100% contact |
| Joint drift over 60 s | 0.11° (30.6° before the J1 = J2 coupling) |
| Ten training changes at 2.0, 1.0, 0.6, 0.4 s | 10/10 each |
| Same at 0.2 s | 7/10 |
| Two hands, C–Am–C, 10 cycles | 240/240 notes, mean onset error 3.77 ms |

**Human-like grip.** What it took, each found by a failed check: a searched forearm pose (knuckles 29 mm from the nut); the fingertip aim point moved 3.0 mm to the real contact spot; idle fingers moving out of the way; the standard G fingering; a forearm slide along the neck and a per-chord wrist tilt; 3 mm from fret wires for fingers sharing a fret (6 mm on the nut side); fingers spread slightly before landing for crowded chords. Steps 1–59 of the hand-pose log.

**Songs:**

| Song | BPM | Notes F1 | Changes on cue |
|---|---|---|---|
| Riptide (loop) | 160 | 1.000 | 5/5 |
| Stand By Me | 118 | 1.000 | 48/48 |
| Can't Help Falling in Love (intro, verses) | 67 | 1.000 | 26/26 |
| Viva la Vida (no choruses) | 138 | 0.972 | 11/15 |
| Fly Me to the Moon (10× stiffer arm) | 120 | 0.982 | 41/69 |

The changes still late need 210–320 ms of finger travel against a 177 ms window.

## RL

Task, reward, checks and the run log: [rl-fretting.md](rl-fretting.md). Tables: [rl-results.md](rl-results.md). Run 1 (palm down, four chords): 80% of changes held, every change into G failed. v2 (human-like grip, 26 chords): see the status table.

Ideas from published work not yet tested: a two-stage curriculum with a finger-speed limit and per-chord weighting (Biomimetics 2026 piano curriculum); a reward for keeping open strings clear, and look-ahead and tempo variation for songs (Synchronize Dual Hands, arXiv 2409.16629). Telling the policy which finger goes where is v3-assign.

## Presentation (December 3)

At most 4 min 30 s, strictly timed, no questions. Seven slides: problem, approach, chords, songs, RL, challenges and next steps. Deck: https://claude.ai/artifact/P4z6iksaiHbhZYc59VaMGJ

## Changelog

- 2026-10-21/22: repository; first C-chord hold on CARC; scripted strumming and note scoring.
- 2026-11-09: parameterized ukulele, J1 = J2 coupling, IK planner; four chords and ten training changes pass.
- 2026-11-10: RL environment; three evaluation faults found in review and fixed; Run 1.
- 2026-11-12: Run 2 changes (hold periods, capped exploration noise).
- 2026-11-19 to 21: human-like grip, 4/4 chords and 240/240 notes; swinging strumming hand; upright scene; forearm slide and wrist tilt; 18 of 23 chords with real gravity.
- 2026-11-21 to 23: nut-side margin fixes Dm; fret-4 chords; barre support; E and Fm pass (27 of 29 open chords); barre chords closed after the backward-bending fingertip test (1 vs 6 of 14); floor removed from physics scenes.
- 2026-11-23: chord table frozen (28 chords, soft pad A); sound rule becomes the main score; demo set chosen.
- 2026-11-28: strum pattern player (±5 ms); song player with ready margin; 45 ms velocity feed-forward makes changes ready on time.
- 2026-11-29: sound synthesis and videos; contact strumming experiment; all five songs recorded; arm move identified as the slow part of a change.
- 2026-11-30: title *Learning to Play Ukulele with Robot Hands*; Riptide at 160 BPM; Fly Me to the Moon 41/69 with a 10× stiffer arm; RL v2 trained (three seeds); sound rule and ready time in the RL evaluation; report and slides drafted.
- 2026-12-01: RL v2 scored with the sound rule on dev and train: no generalization gap, 12 chords never learned (two failure kinds); v3 plan.

## Reproducing

From the repository root; each run needs a new output folder.

```bash
python -m unittest discover -s tests -t . -v

# scripted player, first setup
python -m strum.fretting calibrate --placements assets/fretting_seed_v1 --output outputs/holds
python -m strum.fretting coverage --run outputs/holds --output outputs/coverage
python -m strum.fretting transition --run outputs/holds --cycles 10 --two-hands --output outputs/two-hand

# songs (human-like grip)
python experiments/hand_pose/song_player.py riptide --video

# RL on CARC
sbatch slurm/fret_train.sbatch
sbatch --export=ALL,CHECKPOINT=<model_N.pt>,SPLIT=dev slurm/fret_eval.sbatch
python scripts/rl_results.py outputs/rl-eval-* --markdown docs/rl-results.md --json outputs/rl-results.json
```
