# RL for the fretting hand

A PPO policy moves the fretting fingers from one chord to the next. cluster jobs and scoring: [experiment-design.md](experiment-design.md). Tables: [rl-results.md](rl-results.md). Next runs: [experiment-plan-v3.md](experiment-plan-v3.md).

**Summary.** Held-out sound, run once: v2 40.9%, v3-assign 63.7%, v3-full (assign + posture) 73.8%, v4 80.9%, v4+timing 89.5%, v4+cue 90.0%, v5 83.7%, v3-residual 100% (three seeds; five for v4, v4+cue and v5). A change scores what its destination chord scores in training: all 14 policies within 0.6 points on dev and 0.4 on held-out. The main failure is a reward trap on chords that put the middle finger on the G string. The on-cue reward lifts changes into them from 56% (v4) to 81% (v4+cue, train + dev) and teaches A minor in 4 of 5 seeds; v4+cue loses E minor in 3 of 5 seeds, v4+timing in none of 3. Paying as much without a deadline (v4+outcome) lifts them only to 61%. Knowing the strum deadline adds nothing detectable over the same reward without it. Chords never practised: Em7 and Csus4 mostly compose; G does not (the hand touches a string that should ring), and Dm is weak even when trained on. Results by level for v2 and v3: [rl-levels.md](rl-levels.md); rounds 4 and 5: [rl-results-round4.md](rl-results-round4.md), [rl-results-round5.md](rl-results-round5.md); details in the run log.

The fretting hand is a modified Shadow Hand: the upstream left hand with each finger's two outer joints (J1 and J2) coupled. Results are for that model.

## The task (human-like setup, since 2026-11-29)

**Chords.** 26 chords: the 28 in the frozen table minus Am7 (all strings open, nothing to place) and the barre Dsus2 (one finger on two strings; the contact rules assume one fingertip per string). Frets 0 to 4.

**Policy.** The policy controls the 12 finger actuators (sideways, base and coupled outer joint for each of four fingers) at 50 Hz. The actor sees joint angles and speeds, fingertip positions, its previous action and the target chord as the fret on each string (one-hot over frets 0 to 4, 20 numbers). It is never told which finger goes where. The critic also sees fingertip-to-target errors, contact forces and timers.

**Episodes.** Each episode lasts 9 s and starts holding a chord. Every 2.5 to 3.5 s the target changes. With probability 0.25 the new target is the current chord, so the policy also learns to hold a chord it already has.

**Arm placement is scripted.** The wrist, thumb, little-finger base (LFJ5) and the forearm's slide, shift and lift take the target chord's calibrated command when the target changes, and their position motors (kp 3000, kv 150) carry the arm there. This keeps the question on the fingers and the action at 12 numbers. 418 of the 650 changes include an arm move (a slide over 1 mm or a wrist turn over 0.02 rad).

**Scene.** The hand is built from a frozen calibrated scene (`outputs/holds-final/<chord>/scene.xml`; all 26 use the same model apart from markers and start pose): forearm under the neck on three slide joints, real gravity, J1 = J2 coupling, soft fingertip pad A, no floor. The ukulele is rebuilt from `strum.ukulele` and matches the frozen one to 4e-14 m.

**Split** (`manifests/rl_split_v2.json`, made by `python -m strum.rl_table split`, seed 20261129). Every directed change is labelled by its structure: fingers kept in place, fingers that move or land, fingers that lift, and whether the arm moves (44 groups). In each group of five or more changes, 10% (at least one) form the final held-out set and as many again the development set; smaller groups train only. Result: **518 training, 66 development and 66 held-out changes** (43 of the held-out changes move the arm). Every held-out change has training changes of exactly its structure, and every chord appears in training as both start and target. The development set can be scored as often as needed; the held-out set is scored once, after the setup is frozen.

**Chord table** (`assets/rl_chords_v2.json`, made by `python -m strum.rl_table export`). For each chord: the calibrated start pose after settling for 1 s in native MuJoCo (all 26 still held, with no unwanted contact), the full holding command and where each fingertip pad sits.

**Does the frozen scene run in MuJoCo Warp?** We checked before building the task (MuJoCo and MuJoCo Warp 3.8.1, as on the cluster). C, G, Em, Dm7, E7 and Fmaj7 held for 2 s from their calibrated pose natively and in Warp, at 2 ms and at the RL's 4 ms step, with the same contacts in all three. Speed on a laptop RTX 4060: about 74,000 physics steps per second with 4096 copies.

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

Evaluation without noise, 256 rollouts per change (cluster job 14035653):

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

### First runs on the human-like setup: seeds 42, 1 and 2 (2026-11-30, commit `c4e1cc9`)

The first runs on the setup above. Run names `v2-s42`, `v2-s1`, `v2-s2` in W&B project `strum-on-cue`; checkpoints `logs/rsl_rl/strum_fret/2026-11-30_11-21-18_v2-s<seed>/model_2999.pt`, copied to the cluster's project storage.

**What broke before it ran** (found on CPU before the first cluster job, mjlab 1.4.0, MuJoCo Warp 3.8.1; both fixed in `c4e1cc9`):

1. *The policy could not reach 24 of the 26 chords.* The action mapped the coupled-distal tendon target onto 0 to 2.0, the range used for the palm-down hand. In the human-like grip 24 chords hold with a tendon command between 2.0 and 2.67, so even the calibrated command was clipped and the fingertips lifted 5 to 24 mm off the strings within 0.5 s. Self-check 1 failed for those 24 chords (Am and Dsus2 passed). Native MuJoCo at the RL's 4 ms step and implicitfast integrator held every chord tested, which ruled out the physics settings. Fix: `FretActionCfg.tendon_range` is now the tendon actuators' full control range, 0 to 3.1415. All 26 chords then held 100% of the time in self-check 1.
2. *The batched evaluation crashed on its second batch.* A contact buffer was replaced by a new tensor inside `torch.inference_mode`, and the next batch's reset, outside it, could not write to it. Fix: the buffer is updated in place. Checked with a 66-change dev evaluation in four batches, the last one padded.

**Smoke test** (cluster job 15124411, debug A40, 1024 environments, 20 iterations): self-check passed on the GPU, no NaN terminations, 1.22 s per iteration.

**Training** (jobs 15131803, 15131805, 15131807; one V100 each, 4096 environments, 3000 iterations): 2 h 46 min, about 28,600 steps/s, 2.8 to 3.4 s per iteration. Self-check passed on the GPU in all three. No NaN terminations, no sensor overflow. The A40, A100 and L40S queues were full on 2026-11-30, so the runs used V100s; the GPU type changes speed, not the result.

Training-time metrics at the end, seed 42 (with exploration noise): chord correct 55.6% of the time, chord changes held 28.7%, clean 3.4%, holds kept 14.0%, mean unwanted force 0.80 N, mean action noise 0.38. Over training, changes held rose from 0.13 at iteration 300 to 0.29 at 3000 and was still rising slowly; clean stayed between 0.02 and 0.05 throughout.

**Development changes** (`rl_eval.py --split dev`, 66 changes never trained on, 256 rollouts each, no exploration noise):

| Seed | Job | Held | Clean | Terminated early |
|---|---|---:|---:|---:|
| 42 | 15143800 | 0.443 | 0.082 | 0 |
| 1 | 15143801 | 0.451 | 0.106 | 0 |
| 2 | 15143802 | 0.347 | 0.117 | 0 |
| Mean | | 0.414 | 0.102 | |

**Reading.** Held varies by seed (0.35 to 0.45, mean 0.41); clean is low in all three (0.08 to 0.12, mean 0.10). Failures are mostly stray contact, not wrong notes. In the failing dev changes listed by seed 1's evaluation, each required finger was on its string and fret 87 to 100% of the judged second (mostly above 95%), with its pad 2 to 7 mm from the calibrated spot, well inside a fret. But unwanted contact was present 7 to 13% of that second, and a change counts as held only if the whole chord is correct with no unwanted contact for 95% of it. The low hold rate has the same cause. More training alone is unlikely to fix this: clean did not improve over the 3000 iterations.

**Next** (proposed, not yet decided): record which shapes the unwanted contact involves (another string, the fretboard outside the finger's fret, or another finger), then make one change for the next run based on that, most likely a stronger unwanted-contact penalty. Decided on dev results only; the held-out split is untouched.

### Sound rule and training split, same three seeds (2026-12-01, commit `33df59d`)

Six evaluations of the three checkpoints above (cluster jobs 15187325 to 15187330: dev and train for seeds 42, 1 and 2; 256 rollouts per change, no exploration noise), scored with the sound rule (`strum/sound_rule.py`, the main score) as well as the strict rule. Full tables in [rl-results.md](rl-results.md), made by `scripts/rl_results.py`. No early terminations, no sound-sensor overflow.

| Split | Changes | Sound | Held | Clean | Ready ≤ 0.221 s |
|---|---:|---:|---:|---:|---:|
| Dev | 66 | 44.7% ± 12.3 | 41.4% ± 5.7 | 10.2% ± 1.8 | 25.4% ± 3.0 |
| Train, matched to dev's structure | 477 | 41.4% ± 8.6 | 37.8% ± 3.9 | 11.6% ± 1.6 | 24.3% ± 3.9 |
| Train, all | 518 | 40.6% ± 8.5 | 36.8% ± 3.6 | 11.1% ± 1.2 | 24.3% ± 3.9 |

Mean over seeds, ± the spread between seeds. Sound on dev by seed: 52.9% (seed 1), 50.7% (seed 42), 30.6% (seed 2).

**Reading.**

1. *No generalization gap.* Dev scores at least as well as matched training changes on every measure. What the policy fails on dev, it also fails in training.
2. *The target chord decides most of the result.* On dev and train alike, five target chords never sound right (Am, C#m, Dm7, E, Em: 0%) and six more stay under 12% (A, F, Dm, Fmaj7, Amaj7, F#m), while six sound right 99 to 100% of the time (C, C7, Cmaj7, Em7, A7, Csus4). Every chord with the middle finger on the G string is in the failing group (Dsus2 sounds right 41% of the time but is held only 3%); the other two, E and Em, both need fret 4 on the C string. Am, one finger and no arm move, fails every time.
3. *This revises the reading of the first runs.* "Failures are mostly stray contact" holds for chords the policy has learned. But about 12 of the 26 chords it never learns, and that is the largest single loss. For the chords it has learned, timing is not the limit: C, C7 and Cmaj7 are ready within 0.221 s about 80 to 100% of the time.
4. *Arm move and finger count overlap with this.* 23 of dev's 43 arm-move changes go to one of those 12 chords, against 3 of the 23 changes without an arm move. Part of the arm-move gap (sound 31% against 70%) is the target chord, not the arm move.
5. *Seeds learn different chords.* The large spread on G (65.6% ± 56.8), Gsus2, Dsus2 and Caug means a seed either finds a chord or does not, which points at exploration.

**Next** (proposed, to decide with Ekta): read the per-finger diagnostics for the changes to Am already in the six `results.csv` files (is the middle finger off its string, on the wrong string, or blocked by the index finger?), then make one change for the next run aimed at that, for example sampling the failing target chords more often in training. This replaces the earlier proposal of a stronger unwanted-contact penalty as the first change. The pattern shows on the training split, so choosing a fix from it does not use the held-out split, which stays untouched.

**Am diagnostics** (from the six `results.csv` files: all 23 changes into Am, three seeds). The middle fingertip sits 2.9 to 3.3 mm from its calibrated spot, so it does reach the G string at fret 2. But it presses correctly only 44 to 56% of the judged second, and unwanted contact is present 25 to 48% of it. The numbers barely change with the source chord, so each policy goes to the same wrong Am shape every time. Am fails on contact quality, not on reach: the same cause as the first runs' failures, much stronger. Before choosing the change for the next run, record which geoms the unwanted contact involves for Am (the C string, the fretboard, or another finger).

### 2 ms physics and the hidden shift, v2 (2026-12-02)

The two-hand scene runs at 2 ms, as strumming needs. v2 seed 42 on dev, 32 rollouts, at 4 and 2 ms: sound 50.0% and 51.1% (paired +1.2 points [+0.1, +2.3]), strict held 43.6% and 43.3%, clean 8.6% and 7.2%; no change moves by more than 25 points ([rl-songs.md](rl-songs.md)). The fretting runs stay at 4 ms.

Hidden shift across the strings, dev sound by seed (42, 1, 2), current scoring code:

| Shift across | Seed 42 | Seed 1 | Seed 2 | Calibrated holds |
|---|---:|---:|---:|---:|
| none | 50.7% | 52.9% | 30.6% | 26/26 |
| 1 mm | 56.0% | 54.1% | 30.1% | 20/26 |
| 2 mm | 55.4% | 53.7% | 34.7% | 6/26 |

The learned policy is not hurt where the calibrated holds fail, likely because it presses with the whole pad, and a shift can cancel its own placement bias (seed 42 improves). The planned test (v3-shift 20 points above v2 under a 2 mm shift) cannot show an effect. Next: larger shifts in both directions (±4 and ±6 mm across, ±1 mm off the fretboard) for v2, v3-touch, v3-shift and v3-touch+shift, reported as exploratory.

### v3 conditions, three seeds each (2026-12-02)

Seven conditions from [experiment-plan-v3.md](experiment-plan-v3.md), each v2 plus one change, seeds 42, 1 and 2, 3000 iterations on cluster V100s (training jobs 15274699 to 15274719). v3-long continues each v2 run to 6000 iterations; its last checkpoint is `model_5998.pt`, because a resumed run counts on from iteration 2999. All 21 runs passed the self-check on the GPU and finished; no scoring job failed. Scored on dev (256 rollouts per change) and train (64), plus dev under a hidden 1 and 2 mm shift across the strings for touch, shift and touch+shift. Full tables in [rl-results.md](rl-results.md).

| Condition | Dev sound | Dev 95% CI | Train sound | Train 95% CI | Dev, change from v2 | Seeds better than v2 | Dev, arm moves | Dev ready ≤ 0.221 s |
|---|---:|---|---:|---|---:|---:|---:|---:|
| v2 | 44.9% ± 12.3 | [35.5, 54.4] | 40.6% ± 8.5 | [37.4, 44.1] | | | 31.2% | 25.2% |
| v3-residual | 99.6% ± 0.6 | [99.0, 100.0] | 100.0% ± 0.0 | [100.0, 100.0] | +54.7 | 3/3 | 99.4% | 95.7% |
| v3-assign | 69.2% ± 5.1 | [60.6, 76.7] | 62.2% ± 5.0 | [59.1, 65.5] | +24.3 | 3/3 | 58.1% | 33.1% |
| v3-posture | 61.4% ± 5.1 | [53.1, 69.2] | 54.4% ± 3.7 | [51.5, 57.6] | +16.5 | 3/3 | 49.6% | 29.9% |
| v3-long | 53.5% ± 16.6 | [44.6, 62.4] | 47.7% ± 11.7 | [44.6, 51.1] | +8.6 | 3/3 | 41.7% | 29.2% |
| v3-touch | 51.9% ± 10.3 | [42.3, 60.8] | 44.4% ± 9.6 | [41.2, 47.9] | +7.0 | 2/3 | 39.9% | 30.2% |
| v3-shift | 45.4% ± 8.0 | [35.9, 54.9] | 40.5% ± 3.9 | [37.4, 43.9] | +0.5 | 2/3 | 33.6% | 25.8% |
| v3-touch+shift | 42.6% ± 4.1 | [33.3, 51.8] | 37.4% ± 3.9 | [34.4, 40.9] | −2.3 | 1/3 | 30.6% | 23.6% |

Mean over seeds ± the spread between seeds; the change from v2 is over the same three seeds. Dev sound under the hidden shift (none / 1 mm / 2 mm): v2 44.9 / 46.8 / 47.9%, v3-shift 45.4 / 46.5 / 47.0%, v3-touch 51.9 / 54.4 / 57.4%, v3-touch+shift 42.6 / 42.9 / 44.2%.

**Reading.**

1. *The limit is learning, not physics or timing.* v3-residual (calibrated command plus a learned correction) sounds right on 99.6% of dev and 100% of train, every target chord included, and is ready within 0.221 s 95.7% of the time on dev, arm moves included (94.9%). Every chord and fast changes are reachable in this setup; the learned policies fail by not finding the hold.
2. *Telling the policy where each finger goes is the best learned change.* v3-assign improves every seed, on dev and train, with intervals that exclude v2's, and roughly doubles dev sound on arm-moving changes (58.1% against 31.2%).
3. *Posture helps less.* v3-posture improves every seed; its train interval excludes v2, its dev interval overlaps v2's by about a point.
4. *v2 was somewhat undertrained.* Doubling training adds 8.6 points on dev, within the planned control prediction (under 10); v3-assign and v3-posture beat it at half the training.
5. *Touch and shift do not help.* v3-touch is within the seed spread of v2, and v3-shift and v3-touch+shift match or trail it, with or without a hidden shift. No condition loses sound under a 2 mm shift, so this test cannot show a benefit (see the shift entry above). Larger shifts do: see the hidden-shift sweep below.
6. *Still no generalization gap.* Every condition scores at least as well on dev as on matched training changes, except v3-residual, which is at the ceiling on both (99.6% and 100%).
7. *Timing remains the gap for learned policies.* Ready within 0.221 s rises from 25% (v2) to 33% at best (v3-assign), against 96% for v3-residual.

Per-chord verdicts on the two failure kinds (plan predictions for assign, posture and touch) are to be read from the target-chord tables in [rl-results.md](rl-results.md).

**Next** (to decide together): v3-full. Proposed: `v3-assign+posture`, three seeds, with v3-residual reported as the upper bound. Held-out still untouched.

### Held-out, run once (2026-12-03)

v3-assign is the best learned condition on dev; v2 is the baseline, v3-residual the upper bound. Held-out split (66 changes, never used for any choice), 256 rollouts per change, three seeds, on the laptop (`rl_eval.py`, same code as on the cluster):

| | Train | Dev | Held-out | Held-out vs v2, paired [95% interval] | Held-out, arm moves | Held-out ready ≤ 221 ms |
|---|---:|---:|---:|---|---:|---:|
| v2 | 40.6% | 44.9% | 40.9% ± 10.1 | | 34.8% | 23.1% |
| v3-assign | 62.2% | 69.2% | 63.7% ± 4.8 | +22.8 [+18.4, +27.2] | 57.8% | 30.7% |
| v3-residual | 100.0% | 99.6% | 100.0% ± 0.0 | +59.1 [+49.6, +67.9] | 100.0% | 97.7% |

The dev gain of v3-assign holds on held-out (+24.3 on dev, +22.8 on held-out), and held-out is within the train-to-dev range: still no generalization gap. Timing is unchanged by assign (ready ≤ 221 ms 23% → 31%).

**Launched** (Jithin's account, V100, 2026-12-03 ~01:25): v3-full = `v3-assign+posture` and level 2 = `v3-assign+posture+chordout` (3000 iterations, three seeds each); level 3 = `v3-assign+timing` and its control `v3-assign` continued without the deadline (1000 iterations from v3-assign, three seeds each). Smoke-tested locally first: two training iterations of the level 2 variant, and widening plus resuming for level 3.

### v3-full and level 2: unseen chords (2026-12-03)

v3-full = `v3-assign+posture`; level 2 = the same trained without every change into or out of Em7, Csus4, G and Dm (`+chordout`). 3000 iterations, three seeds each, V100. Dev: v3-full 77.3% (+32.4 [+26.6, +38.0] over v2), above v3-assign (69.2%) and the v3-assign control continued to 4000 iterations (72.6%), so v3-full is the policy chosen on dev. Held-out, run once: 73.8% ± 3.3 (+33.0 [+27.5, +38.6] over v2), the dev gain kept as for v3-assign. Level 2, the chordout split (every change into or out of the four chords, 64 rollouts per change):

| Changes into | Contacts | v3-full (trained on them) | Never saw them, seeds 42 / 1 / 2 | Difference |
|---|---:|---:|---|---:|
| Em7 | 2 | 100% | 85% (98 / 100 / 57) | −15 |
| Csus4 | 2 | 100% | 83% (88 / 85 / 78) | −16 |
| G | 3 | 100% | 11% (29 / 4 / 0) | −89 |
| Dm | 3 | 50% | 16% (1 / 12 / 36) | −33 |
| Out of any of the four | | 72–75% | 64–68% | −5 to −9 |

The prediction (each chord within 15 points of v3-full) failed. The two-finger chords mostly compose from contacts seen in other chords; the three-finger chords fail in every seed, although G is Em7 plus the ring finger on E3. Leaving an unseen chord is nearly free. This is the project's first composition penalty: sequencing known contact sets costs nothing (level 1, songs), but a new set of three simultaneous contacts does not compose from its parts.

Later evidence narrows this (round 5 results below): Dm puts the middle finger on the G string, which v4 misses even when trained on Dm (46%), so most of Dm's drop is that trap; for G, v4 still reaches its places but touches a string that should ring.

### Level 3: told the strum deadline (2026-12-03)

`v3-assign+timing` (sees the time to the next strum, paid for holding the chord from then on) and the control, `v3-assign` continued for the same 1000 iterations without the deadline; both from v3-assign's checkpoints, three seeds, V100. Dev, 128 rollouts per change; each timing evaluation tells every change one deadline. Ready within the deadline (sound rule):

| Told deadline | Parent v3-assign | Control (+1000 it.) | v3-assign+timing | Timing − control [95%] |
|---|---:|---:|---:|---|
| 114 ms | 24.7% | 29.4% | 26.1% | −3.4 [−6.5, −0.5] |
| 144 ms | 30.0% | 33.5% | 32.1% | −1.4 [−4.1, +1.0] |
| 177 ms | 31.5% | 34.6% | 33.6% | −1.0 [−3.4, +1.2] |
| 221 ms | 33.1% | 35.9% | 35.3% | −0.6 [−2.8, +1.4] |
| 260 ms | 33.6% | 36.6% | 35.6% | −0.9 [−2.9, +0.9] |
| 435 ms | 35.0% | 38.1% | 36.8% | −1.3 [−3.1, +0.4] |

T1 (+10 points over parent and control at 177–260 ms) failed: the timing policy gains about 2 points over its parent, and the control gains about 3 without any deadline, so the gain is extra training. Knowing when the strum comes does not make the hand ready sooner; reaching and settling the chord is the limit (v3-residual, which starts from the calibrated pose, is ready within 221 ms 96% of the time). T2 (arm-moving changes below 10% at 114 ms) failed the other way: 13%. T3 (sound within 5 points of the parent) held: +3.6. Without the control, the +2 would have read as a timing effect.

### Hidden-shift sweep, exploratory (2026-12-03)

The ukulele moved without telling the policy, one direction at a time: across the strings −6, −4, −2, −1, +4 and +6 mm, off the fretboard ±1 mm. v2, v3-touch, v3-shift (trained under random shifts of ±2 mm across) and v3-touch+shift, three seeds, dev, 64 rollouts per change (`outputs/rl-eval-dev-local-shift-*`, 96 evaluations, laptop).

| Shift | v2 | v3-touch | v3-shift | v3-touch+shift |
|---|---:|---:|---:|---:|
| none | 44.9% | 51.9% | 45.4% | 42.6% |
| −1 mm across | 44.5% | 47.5% | 44.4% | 41.8% |
| −2 mm across | 40.8% | 38.9% | 43.1% | 42.0% |
| −4 mm across | 24.3% | 20.5% | 35.7% | 36.5% |
| −6 mm across | 15.6% | 9.4% | 23.7% | 21.2% |
| +4 mm across | 47.3% | 56.8% | 47.9% | 44.9% |
| +6 mm across | 41.1% | 53.0% | 47.0% | 44.6% |
| ±1 mm off the fretboard | 44.4–45.4% | 50.9–52.7% | 45.0–46.5% | 42.2–42.3% |

Paired over the same changes [95% bootstrap]:

| Comparison | −4 mm | −6 mm |
|---|---|---|
| v3-shift − v2 | +11.5 [+7.9, +15.3] | +8.1 [+4.4, +11.8] |
| v3-touch − v2 | −3.8 [−7.2, −0.3] | −6.2 [−10.9, −2.0] |
| v3-touch+shift − v3-shift | +0.7 [−3.9, +5.6] | −2.5 [−7.0, +2.2] |

1. *Only one direction hurts.* Every policy loses sound when the ukulele moves 4–6 mm one way across the strings (v2: −20.6 points at 4 mm); the other way and off the fretboard cost little or nothing.
2. *Practice under shifts helps where the hand breaks, beyond the range practised.* v3-shift was trained on ±2 mm and keeps 11.5 points more than v2 at 4 mm and 8.1 at 6 mm; its loss at 4 mm is −9.7 points against v2's −20.6.
3. *Touch does not help the hand correct.* v3-touch loses more than v2 on the harmful side, and adding touch to shift training changes nothing. Its gain on the harmless side (+9.4 at +4 mm) matches its gain without a shift.

Exploratory: shifts and directions were not chosen before the runs, and the harmful direction has not been traced to a geometric cause.

## v3 conditions (2026-12-02)

Built in `strum/rl` and selected with `VARIANT` in the cluster jobs ([experiment-plan-v3.md](experiment-plan-v3.md)):

| Variant | Change |
|---|---|
| v3-assign | Policy input: each finger's pad-to-target vector and whether it is used (16) |
| v3-touch | Policy input: fingertip contact forces, ±20% gain error and 0.02 N noise (21) |
| v3-posture | Reward toward the calibrated finger joint angles (weight 1, σ 0.3 rad) |
| v3-residual | Action = calibrated finger command + correction (±0.3 rad, tendon ±0.5) |
| v3-arm | Five more actions: corrections to the scripted arm placement (±10 mm, ±0.1 rad) |
| v3-chordout | Trained without Em7, Csus4, G, Dm; scored with `--split chordout` |
| v3-shift | Training only: each episode the ukulele moves by a hidden random amount (±2 mm along and across, ±1 mm off the fretboard) |

Combinations with `+`, e.g. `v3-touch+posture`. Checked locally (RTX 4060): the self-check passes for every condition, a zero correction holds all 26 chords in v3-residual and v3-arm, and each trains and evaluates.

**Hidden instrument shift** (`rl_eval.py --shift-mm x y z`; self-check 6): the ukulele moves, the policy's inputs stay in the old frame. Calibrated holds under a shift: 26/26 at 2 mm along the strings, 22/26 at 1 mm off the fretboard, 20/26 at 1 mm across, 6/26 at 2 mm across.

**Pressing force:** every evaluation now reports each rollout's weakest press (`weakest_press_N`).

## v4 and the adaptive chord curriculum (2026-12-04)

`v4` = v3-assign + v3-posture + `v3-adapt`, the full finger command (not residual). `v3-adapt` (training only): each new target is drawn among the allowed training successors with weight 0.1 + (1 − recent success into that chord), success per target chord being an exponential average over finished changes (rate 0.05). v2's seeds either found a chord or never did (G 65.6% ± 56.8), which points at exploration; this samples the chords a policy is failing more often. The split, hold periods and evaluation are unchanged (checked: 150 steps with fast target changes, every change within the training split; W&B `Metrics/chord/adapt_worst_chord` is the lowest per-chord estimate).

Runs (`bash slurm/submit_v4.sh`, 6000 iterations, seeds 42, 1, 2): v4; v4+timing (for songs: the song scene now tells it the time from each chord switch to the next stroke, 128 to 376 ms in Riptide and Viva la Vida, inside the 100 to 450 ms it trains on); v4+chordout (level 2); v3-assign+posture at the same length, the control for the curriculum. Dev evaluation for all, train for v4 and v4+timing, chordout for v4+chordout. Level 5 song excerpts with both learned hands (v4+timing with strum-v2 and with strum-v2-ref, same seed) are queued behind them (`slurm/song_eval.sbatch`).

Checked locally (CPU): self-check 1 to 7 pass for v4+timing; PPO runs two iterations for v4+timing; a two-hand song plays end to end with v4+timing and strum-v2-ref checkpoints.

## Round 5: v5 and v4+cue (2026-12-05)

Round 4 (v4 runs, three seeds, 6000 iterations, dev sound rule): control v3-assign+posture 81.9%, v4 84.0%, v4+timing 91.9% (matched training changes 90.3%); the adaptive curriculum adds about 2 points, within the seed spread. In the songs (level 5) v4+timing is the limit: A, F#m, C#m and Em are learned by some seeds only, and Am within Riptide's 128 ms in 42% of rollouts.

| Variant | Change | Question |
|---|---|---|
| `v3-fast` | Training chord changes every 1.2 to 3.5 s (songs change about every 1.5 s); with timing or cue, the on-cue reward weight 4 instead of 2 | Faster changes in songs |
| `v5` | v4+timing+fast, seeds 42, 1, 2, 3, 4 | Level 5 with both hands learned |
| `v3-cue` | Deadlines and the on-cue reward of v3-timing, but the policy is not told the time | Level 3 control: is v4+timing's gain the reward or knowing the deadline? (v4+cue against v4+timing) |

Runs: `bash slurm/submit_v5.sh`. Checked locally (CPU): self-check passes for v5 (1 to 7) and v4+cue (1 to 6; 7 applies only with the time input); PPO runs for v5.

### Round 4 and 5 results (2026-12-05)

Three seeds per variant. Round 6 (below) adds seeds 3 and 4 for v4 and v4+cue and revises several of these numbers.

Dev sound rule, mean ± s.d. over seeds (3; v5: 5): v4 84.0 ± 2.6, v4+timing 91.9 ± 5.9, v4+cue 94.1 ± 5.4, v5 82.4 ± 5.0. Intervals: 95% bootstrap, paired over the same changes, and where stated also resampling seeds.

- **A reward trap.** Policies rewarded for reaching and touching (v2 to v4) fail the chords that put the middle finger on the G string, the farthest from the palm (10 of 26 chords; v4: 54% of changes into them, train + dev). A minor, one finger on that string, sounds in 1 of 30 such policies; Cmaj7, one finger on the near string, in all of them. For v3-full, success falls with the distance from the palm to the farthest pressed string (Spearman −0.79) more than with the number of fingers (−0.39). A hand short of the far string still collects the reach, clearance and posture rewards and most of the contact share.
- **The on-cue reward removes it.** After the deadline the policy gets +2 per step while the chord is right and −2 while it is not. No episode ends early, so this equals +4 × chord right plus a constant the policy cannot change. v4+cue − v4, training changes: +37 points [24, 50] into middle-finger chords, −3 [−8, +4] into the rest; A minor 0% → 100% in every seed. Dev: +10.1 [5.1, 15.5], [2.2, 18.0] with seeds resampled; every v4+cue seed (88.1–98.7%) beats every v4 seed (81.1–86.2%). v4+timing − v4: +7.9 [3.2, 13.1], [−0.5, +15.6] with seeds resampled. Whether the deadline matters or only the larger weight on the whole chord is open.
- **Knowing the deadline.** v4+cue − v4+timing: +2.2 [−6.9, +11.3] with seeds resampled. Nothing detectable.
- **The cost.** In 2 of 3 v4+cue seeds E minor is lost entirely (the index finger never reaches A2); v4+cue leaves 2–7 chords half-learned against 10–12 for v4, but loses whole ones.
- **Curriculum.** v4 − v3-assign+posture, both 6000 iterations: +2.1 [−0.2, +4.9].
- **v5** (changes every 1.2–3.5 s, on-cue weight 4): dev 82.4%, below v4+timing; it is the best of these policies in songs ([rl-songs.md](rl-songs.md)).
- **Level 2 with v4** (v4+chordout): Em7 75%, Csus4 95%, G 21%, Dm 17%; trained with them, v4 scores 100%, 100%, 100%, 46%. G unseen against G trained on: fingers reached 97% against 100%, weakest press 3.1 against 3.7 N, the hand on a string that should ring for 16% of the hold against 0%, stray-free holds 1% against 47%. Leaving an unseen chord: 82% against 79% on dev.

## Round 6 (2026-12-05)

Runs: `bash slurm/submit_v6.sh` (its header lists every job). New variant `v3-outcome`: chord bonus weight 7 instead of 3, no deadlines; v4+outcome gets the +4 for the whole chord that the on-cue reward gives, from the switch on.

| Question | Runs | Written before the results |
|---|---|---|
| Does the destination still decide the score? | Held-out, once: v4, v4+cue, v4+timing (3 seeds), v5 (5) | Predicted from each destination's training mean: 80.0%, 95.6%, 89.8%, 83.6% |
| Is the song gap the physics step? | Dev at 2 ms for every policy with song results | If 2 ms falls far below 4 ms for the policies that fail in songs, yes; if not, the next suspect is starting each change from the policy's own grip |
| Does the on-cue fix reach unseen chords? | v4+cue+chordout (3 seeds) | Dm high and G low: the fix carries over and G's gap is composition. G high: G's failure was also the trap. Dm low: the fix is learned chord by chord |
| How often is a whole chord lost? | v4 and v4+cue, seeds 3 and 4 | Rates over 5 seeds |
| Is the deadline needed, or only the weight? | v4+outcome (3 seeds) | Middle finger on G about 0.9 and A minor about 1.0: the weight. Like v4: the deadline gating |

### Round 6 results (2026-12-06)

Raw output: [rl-summary-round6.txt](rl-summary-round6.txt) (`scripts/rl_round6_summary.py`). Intervals: 95% bootstrap, paired over the same changes, resampling seeds where stated.

| Question | Result | Prediction |
|---|---|---|
| Does the destination still decide the score? | Held-out on the seeds trained when the prediction was written: v4 80.0%, v4+cue 95.5%, v4+timing 89.5%, v5 83.7%. With five seeds: v4 80.9%, v4+cue 90.0% | Held (each within 0.3 points) |
| Is the song gap the physics step? | Dev at 2 ms against 4 ms: 10 of 11 policy seeds within 1.4 points; v5 seed 4 drops 7.1 | Not the physics step; next suspect: starting each change from the policy's own grip |
| Does the on-cue fix reach unseen chords? | v4+cue+chordout: Dm 0% in every seed (94% trained on it); G 57% (21% for v4+chordout), still on an open string for 14% of the hold; in 2 of 3 seeds another unseen chord mostly lost | Dm low: the fix is learned chord by chord |
| How often is a whole chord lost? | E minor on dev, per seed: v4+cue 0.00, 0.00, 0.79, 0.00, 0.99 (lost in 3 of 5); v4 never below 0.49; v4+timing keeps it in all 3 | Rates over 5 seeds |
| Is the deadline needed, or only the weight? | v4+outcome: middle-finger chords 61% (+5.5 [−5.6, +16.6] over v4), below v4+cue (−20.6 [−35.1, −6.1]); A minor in 2 of 3 seeds | Like v4 on the trapped chords: the deadline matters, not only the weight |

- **Five seeds.** Dev, mean ± s.d.: v4 84.8 ± 2.9, v4+cue 89.4 ± 7.7, v5 82.4 ± 5.0 (v4+timing 91.9 ± 5.9, three seeds). v4+cue − v4 on dev: +4.6 [−2.9, +12.6] with seeds resampled, within seed noise; on the first three seeds it was +10.1, and seeds 3 and 4 are the weakest.
- **The trap fix holds on every split.** v4+cue − v4, changes into middle-finger chords, seeds and changes resampled: +26 [13, 40] train, +18 [2, 35] dev, +25 [9, 41] held-out. Other chords: −4 [−9, +1]. A minor is learned in 1 of 35 training runs without the deadline reward (v2 to v4); Cmaj7, one finger on the near string, in 33 of 35.
- **The explanation is incomplete.** If a near-miss were simply paid too well against the whole chord, v4+outcome's larger chord bonus should have helped about as much as the on-cue reward. It did not, and why the timing of the reward matters is open.
- **Level 3, readiness.** Ready within 144 ms on dev: v4+timing − v4 +23 points [12, 33]; v4+cue − v4 +16 [−0.4, +34], held-out +19 [3, 36]. v4+timing − v4+cue: +6 [−12, +25] ready, +2.5 [−7, +12] sound. Even v4+timing has only 62% of dev changes ready within 144 ms, against 92% that sound right after 3 s. The destination chord also predicts readiness within 144 ms, to within 1.6 points (v4, v4+cue, v4+timing, v5).

## Ideas from published work, not yet in

A two-stage curriculum with a finger-speed limit, extra weight for multi-finger chords, a reward for keeping open strings clear, look-ahead and tempo variation for songs ([research/published-work.md](research/published-work.md)). Telling the policy which finger goes where is v3-assign.
