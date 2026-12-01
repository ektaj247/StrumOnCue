# RL for the fretting hand

A PPO policy learns to move the fretting fingers from one chord to the next. This page describes the task, the success rule, the reward, the checks we ran and the training runs. How the jobs run on CARC and how results are scored is in [experiment-design.md](experiment-design.md).

**Status (2026-11-30).** The task runs on the human-like setup. The smoke test passed and three seeds are trained. The self-check during the smoke test showed that the policy's range for the coupled fingertip tendon (0 to 2) left out most chords' holding commands (2.0 to 2.67), so the range now covers the actuators' full span (commit `c4e1cc9` on `jith`, which also fixes a crash in the batched evaluation). Scores go in the run log below once the evaluations are in.

The fretting hand is a modified Shadow Hand: the upstream left hand with each finger's two outer joints (J1 and J2) coupled. Results are for that model.

## The task (human-like setup, since 2026-11-29)

**Chords.** 26 chords: the 28 in the frozen table minus Am7 (all strings open, nothing to place) and the barre Dsus2 (one finger on two strings; the contact rules assume one fingertip per string). Frets 0 to 4.

**Policy.** The policy controls the 12 finger actuators (sideways, base and coupled outer joint for each of four fingers) at 50 Hz. The actor sees joint angles and speeds, fingertip positions, its previous action and the target chord as the fret on each string (one-hot over frets 0 to 4, 20 numbers). It is never told which finger goes where. The critic also sees fingertip-to-target errors, contact forces and timers.

**Episodes.** Each episode lasts 9 s and starts holding a chord. Every 2.5 to 3.5 s the target changes. With probability 0.25 the new target is the current chord, so the policy also learns to hold a chord it already has.

**Arm placement is scripted.** The wrist, thumb, little-finger base (LFJ5) and the forearm's slide, shift and lift take the target chord's calibrated command when the target changes, and their position motors (kp 3000, kv 150) carry the arm there. This keeps the question on the fingers and the action at 12 numbers. 418 of the 650 changes include an arm move (a slide over 1 mm or a wrist turn over 0.02 rad).

**Scene.** The hand is built from a frozen calibrated scene (`outputs/holds-final/<chord>/scene.xml`; all 26 use the same model apart from markers and start pose): forearm under the neck on three slide joints, real gravity, J1 = J2 coupling, soft fingertip pad A, no floor. The ukulele is rebuilt from `strum.ukulele` and matches the frozen one to 4e-14 m.

**Split** (`manifests/rl_split_v2.json`, made by `python -m strum.rl_table split`, seed 20261129). Every directed change is labelled by its structure: fingers kept in place, fingers that move or land, fingers that lift, and whether the arm moves (44 groups). In each group of five or more changes, 10% (at least one) form the final held-out set and as many again the development set; smaller groups train only. Result: **518 training, 66 development and 66 held-out changes** (43 of the held-out changes move the arm). Every held-out change has training changes of exactly its structure, and every chord appears in training as both start and target. The development set can be scored as often as needed; the held-out set is scored once, after the setup is frozen.

**Chord table** (`assets/rl_chords_v2.json`, made by `python -m strum.rl_table export`). For each chord: the calibrated start pose after settling for 1 s in native MuJoCo (all 26 still held, with no unwanted contact), the full holding command and where each fingertip pad sits.

**Does the frozen scene run in MuJoCo Warp?** We checked before building the task (MuJoCo and MuJoCo Warp 3.8.1, as on CARC). C, G, Em, Dm7, E7 and Fmaj7 held for 2 s from their calibrated pose natively and in Warp, at 2 ms and at the RL's 4 ms step, with the same contacts in all three. Speed on a laptop RTX 4060: about 74,000 physics steps per second with 4096 copies.

## Success rule

Training uses the strict contact rule: every assigned fingertip presses its string inside its fret with at least 0.01 N, and no other hand contact reaches 0.01 N. An assigned fingertip may also touch the fretboard inside its own fret, anywhere across the neck. For one second after a target change, contacts that belong to the previous chord are not counted as unwanted.

A chord change is **held** when the target chord is correct for at least 95% of the final second before the next change, and **clean** when, in addition, there was no unwanted contact in that period. Evaluation also scores the sound rule and the ready time ([experiment-design.md](experiment-design.md), section 6).

How contact is measured in the RL environment:

- Unwanted force is checked at every 4 ms physics step and the largest value in each 20 ms policy step is used, so short contacts still count. Whether the chord is correct is checked once per policy step.
- Forces come from mjlab contact sensors: the strongest contact per fingertip and string, and the 16 strongest contacts on the whole hand. Unwanted force is the hand total minus the permitted fingertip contacts. More than 16 contacts marks the step as overflow and counts it as not correct (`Metrics/chord/contact_overflow`; typical counts are 1 to 3).
- If a fingertip touches its own string at two points, only the stronger counts as permitted. This errs on the strict side.
- The simulation is MuJoCo Warp with a 4 ms step; the scripted player uses native MuJoCo at 2 ms. Final numbers should be confirmed by replaying the policy in native MuJoCo, which sees every contact.

## Reward

| Term | Weight | Meaning |
|---|---:|---|
| reach | 1.0 | assigned fingertips near their fretted position (4 cm scale) |
| reach_fine | 1.0 | same, 6 mm scale |
| clear | 0.5 | unused fingertips at least 15 mm above the fretboard |
| contacts | 1.0 | fraction of assigned fingers on the right string and fret |
| chord_ok | 3.0 | whole chord correct, no unwanted contact |
| unwanted | -1.0 | unwanted contact force |
| action_rate | -0.01 | change in action between steps |

## Files

- `strum/rl_table.py`: makes the split and the chord table.
- `strum/rl/chords.py`: loads the chord table; `MAX_FRET = 4`.
- `strum/rl/scene.py`: the hand and ukulele entities.
- `strum/rl/mdp.py`: actions (including the scripted arm), chord command, contact bookkeeping, observations, rewards.
- `strum/rl/env_cfg.py`: environment and PPO settings. Tasks `Strum-Fret-Shadow` (training changes), `Strum-Fret-Shadow-Dev` and `Strum-Fret-Shadow-Heldout`.
- `scripts/rl_selfcheck.py`: contact bookkeeping checks; `slurm/fret_train.sbatch` runs them before training and stops if any fails.
- `scripts/rl_train.py`, `scripts/rl_play.py`, `scripts/rl_eval.py`, `scripts/rl_results.py`, `slurm/fret_train.sbatch`, `slurm/fret_eval.sbatch`.

## Checks on the first version (CPU, mjlab 1.4.0, 2026-11-10)

- The ukulele's collision geometry matches the calibrated native scene; after reset, fingertip markers match the chord table to 0.0001 mm.
- The self-check passes all five tests. With the bookkeeping bugs below restored, two of them fail, so they catch what they should.
- Replaying the scripted planner through the policy's action interface on the ten training changes: held 100%, clean 100%.
- Two PPO iterations ran and saved checkpoints; `rl_eval.py` scored one at 0%, as expected for an untrained policy.

**Fixes after a code review (2026-11-10).** A review of commit dc99086 found three real faults, all fixed before Run 1: the contact summary could describe the previous target after a reset inside a step; the whole-hand sensor kept only eight contacts and overflow went unnoticed; and `rl_eval.py` could score a rollout on what happened after an early reset. Rollouts that end early now count as failures.

## Run log

### Run 1, "pilot" (2026-11-10, palm-down setup)

First setup: four chords (C, G, Am, F), frets 0 to 3, hand above the fretboard, ten training changes with Am→G and F→C held out. W&B run koxffwpk, checkpoint `2026-11-10_01-57-50_pilot/model_2999.pt`. 4096 environments, 3000 iterations, 1 h 46 min on one A40 (about 46,000 steps/s). No NaN terminations, no sensor overflow.

At the end of training (with exploration noise): chord correct 75.5% of the time, changes held 72.7%, clean 57.9%. The exploration noise rose from 0.50 to 3.10.

Evaluation without noise, 256 rollouts per change (CARC job 14035653):

| Change | Held | Clean | Median time to chord |
|---|---:|---:|---:|
| Am→C | 1.000 | 0.863 | 0.08 s |
| Am→F | 1.000 | 0.992 | 0.08 s |
| C→Am | 1.000 | 0.863 | 0.08 s |
| C→F | 0.988 | 0.840 | 0.10 s |
| C→G | 0.000 | 0.000 | never |
| F→Am | 1.000 | 0.988 | 0.02 s |
| F→G | 0.000 | 0.000 | never |
| G→Am | 1.000 | 0.863 | 0.02 s |
| G→C | 1.000 | 0.828 | 0.08 s |
| G→F | 0.992 | 0.621 | 0.06 s |
| All | 0.798 | 0.686 | |

Every change that does not end in G is held almost every time; both changes into G always fail. G is the only three-finger chord and the only one with two fingers on one fret. The scripted planner does all ten changes, so this is a learning problem, not a reach problem. Times to chord are short because the model's finger actuators are strong for their link masses (up to 1 N·m on links of a few grams), which also explains why "clean" lags "held": fast moves clip a neighbouring string or finger.

### Changes after Run 1 (2026-11-12)

1. **Hold periods.** With probability 0.25 the new target is the current chord, so the policy practises keeping a correct G instead of only discovering it. Holds are scored separately (`Metrics/chord/hold_success`).
2. **Exploration noise capped** to [0.02, 0.5], with the entropy coefficient lowered from 0.003 to 0.001.
3. **Evaluation diagnostics.** For a change held less than 95% of the time, `rl_eval.py` prints how often each finger was correct, each fingertip's distance from its target and how often there was unwanted contact.

These were never run on the palm-down setup; they carry over into the human-like setup. Because two training changes were made at once, a later improvement cannot be credited to one of them alone.

### Human-like setup, three seeds (2026-11-30)

Scores to be added: development and training changes by arm move, then the held-out changes once.

## Ideas from published work, not yet in

Listed with sources in [final_report.md, section 7.7](final_report.md): telling the policy which finger presses which string, a two-stage curriculum with a finger-speed limit, extra weight for multi-finger chords, a reward for keeping open strings clear, and look-ahead and tempo variation for songs. Each changes the reward or observation, so any of them must go in before the held-out evaluation.
