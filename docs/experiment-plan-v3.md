# Experiment plan v3

## Question

Can a learned dexterous policy reach multi-finger contact configurations on time, and carry that skill to combinations of chord, chord change, rhythm and tempo it never trained on? Where it fails, is it the basic skill or the combination?

## Compositional generalization, by level

| Level | New at test time | Experiment | Status |
|---|---|---|---|
| 1 | Chord changes between practised chords | 518 / 66 / 66 split | v2: dev 44.7% vs matched training 41.4% (sound rule); failures are basic skills, not composition |
| 2 | Chords never seen: Em7, Csus4, G, Dm | v3-chordout: trained without them; each of their string–fret contacts and finger assignments appears in at least two training chords | to run |
| 3 | Chord change × deadline (pattern, tempo) | Timing stage: the fretting policy sees the time to the next strum | to build |
| 4 | Rhythm × tempo | Strumming RL: held-out tempos 102 and 138, held-out pattern × tempo pairs | to build |
| 5 | Whole songs | Both learned hands together on the demo songs | last |

Every level reports two numbers side by side: success on the basic skills involved (holding each chord, single strokes) and on the new combination.

## Fretting v3

**v2 failure kinds** (per-finger diagnostics, six evaluations):

| Kind | Chords | Symptom |
|---|---|---|
| 1. A finger never placed | Em, C#m, Dm7, E, Amaj7 | One finger stays 11–18 mm off target; the others land |
| 2. Finger placed, bad contact | Am, A, F, Dm, Fmaj7, F#m, Dsus2 (all: middle finger on G2) | Fingertip within 3–6 mm, correct 49–89% of the time, stray contact 13–36% |

**Conditions** (v2 plus one change; three seeds; dev and train evaluation):

| Run | Change | Hypothesis | Prediction |
|---|---|---|---|
| v3-long | 6000 iterations | Control | Dev sound +<10 points; kind 1 still 0% |
| v3-assign | Actor sees each finger's pad-to-target vector and assignment | Kind 1 is missing information | Kind 1 > 50%; kind 2 within 10 points of v2 |
| v3-posture | Reward toward the calibrated finger joint angles | Kind 2 is an under-specified posture | Kind 2 +30 points; clean +10 points |
| v3-touch | Actor sees fingertip contact forces (±20% gain error, 0.02 N noise) | Kind 2 needs contact feedback | Kind 2 +30 points |
| v3-residual | Action = calibrated command + residual | Upper bound: learning, not physics | Every chord > 80%; slow changes remain those with an arm move |
| v3-full | Best of the above combined | | |
| v3-chordout | v3-full trained without Em7, Csus4, G, Dm | Level 2 | Those chords within 15 points of their v3-full score |
| v3-shift | Ukulele moved by a hidden random amount each episode (±2 mm along and across, ±1 mm off the fretboard) | Practising with an uncertain object pose | Under a 2 mm hidden shift across the strings, sound +20 points over v2 |
| v3-touch+shift | Both | Touch is what lets the policy correct | Under that shift, above v3-shift and v3-touch |

A hypothesis holds if its prediction holds on dev and train with intervals excluding v2. The final policy is chosen on dev; the held-out split is then run once for v2 and that policy.

**Built alongside** (evaluated on every condition, no extra training):

| Test | How | Question |
|---|---|---|
| Hidden instrument shift | `rl_eval.py --shift-mm x y z`: the ukulele moves; the policy's inputs stay in the old frame. v2, v3-touch, v3-shift and v3-touch+shift form a 2×2 (touch × trained with shifts) | Does touch let a policy cope with an object that moved? Calibrated holds: 6/26 at 2 mm across |
| Pressing force | Every evaluation reports each rollout's weakest press | How close to the 1–3 N a real string needs? |
| Force probe | `experiments/hand_pose/force_probe.py`: push each calibrated chord harder | Which placements stay right under force |
| Arm control | v3-arm: the policy also corrects the scripted arm placement (5 more actions) | Can it make arm-moving changes faster? Run after v3-full |

**Measures:** sound rule, strict held and clean, ready time, per-finger diagnostics, unwanted contact on strings versus other parts, chords learned (of 26, target score above 50%), by failure kind, target chord and arm move; bootstrap intervals over changes and the seed range.

## Timing stage

The fretting policy additionally sees the time until the next strum. The reward pays for the chord sounding right at the strum and penalizes it sounding wrong then. Training windows 114–435 ms from patterns P1–P8 at 70, 90, 110 and 120 BPM. Held out: 102 and 138 BPM, and change × pattern pairs chosen by the split rule.

## Strumming RL

| Part | Design |
|---|---|
| Scene | Right Shadow Hand on its stage and elbow hinge, ukulele with finger–string contact pairs (from `strum_contact.py`); strings open |
| Actions | Elbow hinge, stage lift, wrist (2), fingers (12) |
| Observations | Joint state, strum-point position and speed, last action, next 4 strokes (time to it, down/up/mute, firm/soft) |
| Notes | A pluck: a finger pressing a string with ≥ 0.05 N lets go while sweeping; a mute: all strings ≥ 0.05 N. Checked every physics step |
| Reward | Correct pluck within ±25 ms +1, wrong −0.5, missed −2, strum point near the string at the expected time, mute term, action-rate penalty |
| Split | Train: P1–P8 at 70, 90, 110, 120 BPM. Held out: 102 and 138 BPM, P6 at 120 and pairs chosen by the same rule. Dev: P5 at 110, P7 at 90 |
| Measures | Pluck F1, onset error, mute success, top tempo with F1 ≥ 0.95 per pattern |
| Baseline | Scripted swinging strummer: every note within ±5 ms (geometric), 96–100% from contact |

Hypotheses: F1 ≥ 0.95 and onset error within ±10 ms on training combinations; under 5 points lost at 102 BPM, more at 138; back-to-back downstrokes faster than the scripted elbow swing (above 160 BPM).

Build: export the scene and check the scripted strummer gives the same notes in it; mjlab task with per-step pluck detection; self-check replaying the scripted strummer (F1 ≥ 0.95); evaluation script; three seeds.

## Compute

Local RTX 4060 (mjlab, 1024 environments): building, self-checks, short runs, evaluation and videos. CARC: the full three-seed runs.
