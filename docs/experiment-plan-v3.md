# Experiment plan v3

## Question

Can a learned dexterous policy reach multi-finger contact configurations on time, and carry that skill to combinations of chord, chord change, rhythm and tempo it never trained on? Where it fails, is it the basic skill or the combination?

## Compositional generalization, by level

| Level | New at test time | Experiment | Status |
|---|---|---|---|
| 1 | Chord changes between practised chords | 518 / 66 / 66 split | Done. No gap for any of 14 policies (within 0.6 points of the destination prediction); held-out sound v2 40.9%, v3-full 73.8%, v4+cue 90.0%, v3-residual 100% |
| 2 | Chords never seen: Em7, Csus4, G, Dm | v3-chordout: trained without them; each of their finger–string–fret contacts appears in at least one training chord | Done. v3-full: Em7 and Csus4 compose (85%, 83%); G and Dm do not (11%, 16%). v4: 75%, 95%, 21%, 17%. G's fingers reach their places but touch a string that should ring; Dm is weak even when trained on (v4: 46%) |
| 3 | Chord change × deadline | Timing stage (v3-timing): the fretting policy sees the time to the next strum | Done. Knowing the deadline: no gain over a control trained as long (v3), nor over the same reward without it (v4+timing against v4+cue: +6 points [−12, +25] ready within 144 ms, +2.5 [−7, +12] sound; five seeds of v4+cue). Rewarding the chord after the deadline makes changes faster (v4+timing − v4: +23 points [12, 33] ready within 144 ms) and lifts middle-finger chords 56% → 81% (v4 → v4+cue) |
| 4 | Rhythm × tempo | Strumming RL: held-out tempos 102 and 138, held-out pattern × tempo pairs | Done. No gap: residual F1 0.995–0.999; from scratch, strum-v1 plays no notes, strum-v2 (dense stroke rewards) 0.996–0.999 |
| 5 | Song excerpts | Both learned hands together on the demo songs | Done. Residual hands, 8 bars: song F1 0.90–0.99 (scripted player 0.95–1.00). Full-command hands (v5, strum-v2-ref), shorter excerpts: 0.75, chord right at 52% of strokes (v4+cue 36%, v4+timing 31%); readiness on isolated changes does not predict readiness in songs |

Every level reports two numbers side by side: success on the basic skills involved (holding each chord, single strokes) and on the new combination. Each prediction below is marked held or failed in [rl-levels.md](rl-levels.md).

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

`v3-assign+timing`: v3-assign is the condition chosen on dev. Each target change gets a strum deadline; the policy observes the time left until it, and from the deadline on is paid +1 for each step the chord is right and −1 for each step it is not (weight 2). Training deadlines are uniform in 100–450 ms, the span of the demo songs' change windows. It continues from that condition's trained checkpoint (`scripts/rl_add_inputs.py` adds the new input with zero weights, so the policy starts exactly as before; checked: identical actions), 1000 iterations, three seeds. Evaluation tells every change the same deadline (`rl_eval.py --deadline-ms`), once per song window (114, 144, 177, 221, 260, 435 ms), on the dev changes: never-practised changes under a deadline is the composition. Baselines: the parent policy, which never sees a deadline, and a control, the parent continued for the same 1000 iterations without the deadline (`v3-assign` resumed): v3-long showed extra training alone adds about 9 points.

| | Prediction |
|---|---|
| T1 | Ready within the window, dev: +10 points over the parent and over the control at 177, 221 and 260 ms |
| T2 | At 114 ms, changes that move the arm stay below 10% for both: the arm needs 210–320 ms |
| T3 | Sound held, dev: within 5 points of the parent (no loss of chord quality) |

## Strumming RL

| Part | Design |
|---|---|
| Scene | Right Shadow Hand on its stage and elbow hinge, the experiment's finger–string contact, ukulele from the chord table; strings open (`assets/strum_scene_v1.xml`) |
| Actions (18) | Stage x, y, z, elbow hinge, wrist (2), fingers J4, J3 and coupled J0 (12); thumb held. 100 Hz, physics 2 ms |
| Observations | Joint state, strum point, press force per string (±20% gain error, 0.02 N noise), next 4 strokes (time to it, down/up/mute, soft), last action |
| Notes | A finger part pressing a string with ≥ 0.05 N lets go while the hand sweeps (≥ 0.05 m/s); presses of one string within 60 ms are one note. A hit is within ±50 ms of an expected note of the same string and direction. A mute: every string ≥ 0.05 N during its 60 ms hold. Checked every physics step |
| Reward | Hit +1, timing up to +0.5, extra note −0.5, missed note −1, mute ±2; the strum point following the scripted strummer's path; hand on the neck or body, string pressed above 10 N, action rate |
| Split | Train: 26 pairs of P1–P8 × 70, 90, 110, 120 BPM. Dev: P5 at 110, P7 at 90. Held-out pairs: P6 at 120, P2 at 90, P4 at 70, P7 at 110 (each pattern and tempo trained in other pairs). Held-out tempos: all patterns at 102 and 138 |
| Conditions | strum: the policy produces the whole motion. strum-residual: swing and height are the scripted strummer's command plus a learned correction, every action a small correction (zero correction plays F1 1.000). strum-residual-shift: with the hidden ukulele shift of v3-shift, so both hands can be tested on one moved instrument. Three seeds each |
| Measures | Note F1, hit and extra rates, onset error, mutes landed, soft-to-firm loudness; bootstrap intervals over pairs, seed range |

The path term makes strum imitation plus task reward: the policy never sees the path, so held-out pairs and tempos test whether it produces the motion for combinations it did not practise. Locally it does not yet: with the path rewarded only during strokes, then at all times, then with the swing's velocity lead built into the action, 300-iteration runs learn to be on the right side between strokes but lag 35 mm behind every sweep (0 notes). strum-residual-shift, 100 local iterations under random shifts: F1 0.94, 99% of notes, mutes 5%.

**Scripted baseline** (contact strummer, replayed through the policy's actions; training pairs):

| Hidden shift | Note F1 | Mutes |
|---|---|---|
| none | 0.998 (plain MuJoCo: 1.000) | 12/12 |
| 2 mm along the strings | 0.998 | 12/12 |
| 2 mm across | 0.998 | 0/12 |
| 1 mm toward the hand | 0.947 (112 extra notes) | 12/12 |
| 1 mm away from the hand | 0.791 (35% missed) | 0/12 |

Measured before the velocity lead moved into the action; not re-measured under shift.

**Predictions:**

| | Prediction |
|---|---|
| S1 | Training pairs: F1 ≥ 0.95, mutes ≥ 90%, onset error ≤ 15 ms (scripted replay: 11.5 ms) |
| S2 | Held-out pairs: within 5 F1 points of training pairs with the same pattern |
| S3 | Held-out tempos: within 5 points at 102 BPM (between trained tempos); 5–20 points lost at 138 (beyond them) |
| S4 | 1 mm away from the hand: strum-residual-shift F1 ≥ 0.90 with mutes ≥ 50%; strum-residual falls with the script (half held: 0.993 with every mute; strum-residual did not fall, 0.918) |
| S5 | strum (whole motion) reaches F1 ≥ 0.5 on training pairs within 2000 iterations |

Riptide is played at 160 BPM, above every training tempo, so in the songs (level 5) it is an extrapolation in tempo as well as a composition.

## Compute

Local RTX 4060 (mjlab, 1024 environments): building, self-checks, short runs, evaluation and videos. Cluster: the full three-seed runs.
