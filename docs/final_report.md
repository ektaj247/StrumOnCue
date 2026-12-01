# Project notes for the report

CSCI 645, Fall 2026. Ekta Jichkar and Jithin Rajan. Project name: Strum on Cue. Report due December 6 (11:59 pm Pacific, PDF on Brightspace): six pages of written content, then unlimited pages of references and appendices.

The report itself is drafted in [report/report.md](report/report.md). This file collects the details behind it: status, method notes, results, ideas, the presentation plan and a changelog. The project is about robot manipulation; music is the testbed ([manipulation.md](manipulation.md)). What comes next: [roadmap.md](roadmap.md). Risks and trade-offs of each choice: [risks.md](risks.md). Index of all docs: [README.md](README.md). It starts from the proposal ([Final_Project_Proposal.pdf](Final_Project_Proposal.pdf)) and records where the project has gone since, including work beyond the proposal.

---

## 0. Status at a glance

Last updated: 2026-11-30. Presentation: December 3 (4 min 30 s). Report: December 6.

| Part | Status | Source |
|---|---|---|
| Ukulele model with parameters (frets, strings, press points) | Done | [strum/ukulele.py](../strum/ukulele.py) |
| Note detector (fret press, string crossing, F1 scoring) | Done | [strum/strumming.py](../strum/strumming.py) |
| Benchmark v1: 108 tasks, 81 train, 27 held out | Defined; v2 drafted with all demo patterns and tempos | [manifests/benchmark_v1.json](../manifests/benchmark_v1.json), [benchmark-v2.md](benchmark-v2.md) |
| Scripted player, first setup (palm down, four chords) | Done: 10/10 training changes; both hands 240/240 notes | [ik-planner-coverage.md](experiments/ik-planner-coverage.md), [geometry-ek-two-hand.md](experiments/geometry-ek-two-hand.md) |
| Human-like fretting grip (palm under the neck, real gravity, soft fingertip pads) | Done as an experiment | [experiments/hand_pose/README.md](../experiments/hand_pose/README.md) |
| Chord table (frozen 2026-11-23) | **28 chords** pass physics under the sound rule (main score) and the strict rule: 27 of 29 open chords (D and Eb fail) and barre Dsus2. Barre chords are closed: this hand cannot bend its fingertip joint backward on its own (1 of 14 feasible as built, 6 of 14 with that one freedom) | [chords/chord-table.md](chords/chord-table.md); hand-pose log steps 24–59 |
| Strumming hand: any pattern (down, up, mute) at any demo tempo | Done: every note, onsets within ±5 ms; real-contact strumming as an experiment | hand-pose log, steps 60, 63, 67 |
| Songs with both hands and synthesized sound | Done: five demo songs recorded. Every chord change without an arm move on cue (75/75); with an arm move 23/112 at default settings. Fly Me to the Moon improved with a stiffer arm (section 6.2) | hand-pose log, steps 61–69, 71 |
| Sound from detected notes, videos with sound | Done: plucked-string synthesis, one video per demo song | hand-pose log, steps 64, 69 |
| RL environment on the human-like setup (26 chords, scripted arm, 518 / 66 / 66 split) | Done 2026-11-29; smoke test passed after one fix (fingertip-tendon range) | [rl-fretting.md](rl-fretting.md) |
| RL training, three seeds | Done (2026-11-30); scores TODO (evaluation running) | [rl-fretting.md](rl-fretting.md) |
| Evaluation by the sound rule and ready time | Built 2026-11-30 (`rl_eval.py`, `rl_results.py`); first run on CARC pending | [experiment-design.md](experiment-design.md), section 6 |
| Held-out evaluation | **TODO**, once, after dev and train scores, with both of us | |
| Timing (deadline) in the RL task, H1, H2 | **Not in this round** | section 8 |
| RL Run 1 (old palm-down setup) | Done: 80% of changes held, changes into G fail | section 7.4 |
| Slides | **In progress** | |

---

## 1. Abstract

The current abstract is in [report/report.md](report/report.md). The first version, from the proposal:

> Dexterous robot hands are usually trained one task at a time. We ask whether a learned policy can reach a multi-finger contact configuration (a chord) by a deadline set from outside (the next strum), and whether it can do so for combinations of chord change, rhythm and tempo it never trained on. We build an open MuJoCo ukulele environment with two Shadow Hands, a benchmark of 108 tasks with a compositional held-out split, a scripted reference player, and RL policies for the fretting hand. [Results.] [Main finding.]

---

## 2. Introduction and research question

### 2.1 Motivation

From the proposal: robot music research is mostly piano (RoboPianist and follow-ups), and none of it tests compositional generalization, meaning whether a robot can recombine skills it already has, for example playing a familiar chord in a new rhythm. String instruments add a timing constraint the piano does not have: the chord must be pressed *before* the strum. A ukulele has four strings and a few common chords, which makes it easy to hold out specific combinations.

### 2.2 Question and hypotheses as proposed

**RQ:** Can one RL policy controlling both hands play chord, rhythm and tempo combinations it never trained on?

- **H1 (goal format).** Describing the goal as a timeline of upcoming note events generalizes better than describing it with labels (chord, pattern and tempo IDs). Prediction: with event goals, held-out F1 stays within 10 points of training F1; symbolic goals drop more.
- **H2 (two hands vs. one).** One policy for both hands beats an RL fretting hand plus a scripted IK strumming hand. Prediction: the joint policy more often finishes the chord before the strum, scores higher F1, and its advantage grows with tempo.

### 2.3 How the question has developed

The README now frames the core question as: can a learned policy reach a specified multi-finger contact configuration by a deadline set from outside, and does that carry over to unseen combinations of target, deadline and coordination pattern?

This is a narrower, more testable version of the proposal's RQ. It treats the right hand as the source of the deadline rather than as something to learn. In terms of the proposal, it is close to the H2 baseline (RL fretting plus a scripted strummer).

**OPEN:** decide with both of us whether the final report keeps H2 as a main result, a stretch goal, or a limitation. See [section 8](#8-beyond-the-proposal).

### 2.4 Framing option: "Learning to Play Ukulele with Robot Hands" (proposed 2026-11-23, to decide)

Luo et al. (2024, "Learning to Play Guitar with Robotic Hands") and Synchronize Dual Hands (arXiv 2409.16629, 2024) play guitar with RL, but treat strings as virtual: a string counts as pressed when any finger part comes within 6 mm of it. This project checks every chord with real contact (MuJoCo physics, at least 0.01 N on the right string inside the right fret for 95% of a 60 s hold, nothing else touching), and has found limits that a virtual-string setup cannot show (barre chords need a fingertip that bends backward; fingers crowd in three-finger shapes). A ukulele counterpart of Luo et al. with physical contact is a natural framing for the report and the demo.

- **Research question it targets (RQ-B):** under physically simulated contact, which chords and song sections can a Shadow Hand fret, what limits the rest (the hand's kinematics, finger crowding, the contact model), and how close does a learned fretting policy come to the scripted reference on held-out songs?
- **Value:** it turns the chord experiments (sections 6.1 and 8) into results rather than preparation, and gives the demo a clear claim. It complements the proposal's RQ (compositional generalization, section 2.2); it does not replace it.
- **Cost now:** writing only; the experiments exist. The learned-policy part needs the RL work in section 7.
- **Final title (2026-11-30): *Learning to Play Ukulele with Robot Hands*.** (Working title from 2026-11-28: *Strum on Cue: Ukulele Playing with Dexterous Robot Hands*.)
- **Title options considered.** We kept the framing but found "Learning to Play Ukulele with Robot Hands" too close to Luo et al. (2026-11-23). Options: (1) *Beyond Virtual Strings: Ukulele Playing with Dexterous Robot Hands under Real Contact*; (2) *Strum on Cue: Physically Grounded Ukulele Playing with Dexterous Robot Hands* (recommended; keeps the project name, can take (1) as its subtitle); (3) *What a Robot Hand Can Fret: Contact-Verified Chords and Songs on a Simulated Ukulele*; (4) *Fretting Under Contact: Two Dexterous Hands Playing Ukulele in Physics Simulation*.


---

## 3. Related work

**TODO:** write up from [references.md](references.md) and the proposal's reference list. Points to make:

- **Piano:** RoboPianist (two Shadow Hands in MuJoCo) and follow-ups: multi-song policies (PianoMime), scale (RP1M, Chen et al.), loudness (CANTABILE), diffusion policies (PANDORA), hardware (HandelBot). None test held-out combinations.
- **Guitar:** Luo et al. learn fretting with RL and script plucking with IK; our H2 baseline adapts this. Fingerings come from a brute-force search tuned to human habits. Xu and Wang (Synchronize Dual Hands, arXiv 2409.16629) synchronize separately trained hands but do not test held-out tasks. Contact: their strings are not simulated; a string counts as pressed when a finger part is within 6 mm, and a finger's middle or base segment may press only when within 5° of flat. Ours is physical contact with a force threshold and no other contact allowed, which is why we can report hand limits (barre chords, crowding) they cannot.
- **Piano in mjlab:** a two-stage RL curriculum (Biomimetics 2026) trains a robot hand in mjlab, gives the policy an explicit finger-to-key assignment, and plays a real piano (F1 0.83–0.95). Ideas we adopt at RL time are listed in section 7.7.
- **Hands:** robot hands built with a fingertip joint that bends backward (ARISTO Hand, arXiv 2605.30508) or with soft fingertip pads (PLATO Hand, arXiv 2602.05156); both relate to our barre finding. Details: [research/published-work.md](research/published-work.md).
- **Drumming:** DexDrummer finds residual RL on a kinematic plan beats RL from scratch. This is relevant to us because we already have a working kinematic plan (the IK planner).
- **Compositional generalization:** Gao et al. (RSS 2024).
- **Tools:** MuJoCo, mjlab (GPU MuJoCo via MuJoCo Warp), mjlab_hand Shadow Hand task code, PPO.

---

## 4. Environment

### 4.1 The ukulele

- Concert scale, 381 mm. Re-entrant tuning G4 C4 E4 A4. Fret positions follow the equal-temperament formula `x_n = L (1 - 2^(-n/12))`, checked to 0.1 mm by unit tests ([tests/test_ukulele.py](../tests/test_ukulele.py)).
- Five frets are modelled for the current task. Strings are rigid capsules from nut to saddle.
- Press points sit just behind each fret ("behind_fret" rule, 3 mm offset).
- Collision bits keep the strumming hand from colliding with the strings; only the fretting hand touches them.
- Presentation-only geometry (body shape, headstock, tuners, inlays, textures) is added by [strum/presentation.py](../strum/presentation.py) and has collisions disabled.

### 4.2 The hands

- Two Shadow Hands from the mjlab_hand submodule ([external/mjlab_hand](../external/mjlab_hand)).
- **Left (fretting) hand:** forearm fixed in space. We added a J1 = J2 equality constraint to each finger. Without it, the free J1 - J2 mode drifted about 0.5°/s under a fixed command (30.6° over 60 s), and the C chord's contact force fell from 0.51 N to 0.019 N. With it, drift over 60 s is 0.11°. Results are for this modified hand, not the unchanged upstream model.
- **Right (strumming) hand:** fingers held curled except the index finger; the hand moves on a three-axis slide stage driven by position actuators. This is a Cartesian stage, not a robot arm.

### 4.3 How notes are detected

We do not simulate string vibration or sound.

- A string is fretted when a fingertip presses it between two frets with at least 0.01 N.
- A note sounds when the strumming fingertip crosses a string (2 mm height tolerance, 30 ms debounce, at least 0.05 m/s lateral speed).
- **Pitch** = open-string pitch + fret pressed.
- Detected notes are matched to expected notes by string, pitch, direction and time (50 ms tolerance). We report F1.
- A chord change is held if the target chord is correct for at least 95% of the final second before the next change, and clean if, in addition, there is no unwanted contact in that period.
- Fretboard rule (adopted 2026-11-09): an assigned fingertip may touch the fretboard inside its own fret. Results before that date used a stricter rule.

### 4.4 Figures to make

- **TODO** Figure: the scene, overview camera, polished visuals.
- **TODO** Figure: close-up of the fretting hand on each of the four chords.
- **TODO** Figure: diagram of note detection (fret cell, press force, strum crossing).

---

## 5. Benchmark

- Four chords: C, G, Am, F. Twelve directed chord changes.
- Three strum patterns on an eighth-note grid: P1 `D . D . D . D .`, P2 `D U D U D U D U`, P3 `D . D U . U D U`.
- Three tempos: 70, 90, 110 BPM.
- One task = one chord change × one pattern × one tempo, so 12 × 3 × 3 = 108 tasks.

**Compositional split:** 81 train, 27 held out.

- 18 held-out tasks are the chord changes Am→G and F→C, which never appear in training.
- 9 held-out tasks pair P3 with a change into F (from C, G or Am).
- Every chord, pattern and tempo appears in training. Only these combinations are withheld.

**Matched comparison.** Both held-out changes are of the hardest kind (three fingers move). Each has a training change of identical structure that ends on the same chord: F→C matches G→C, and Am→G matches F→G. Held-out results are reported next to these, so a drop can be attributed to novelty rather than difficulty.

**Known weakness:** with four chords there are only two held-out chord changes.

**TODO** Figure: the 12 × 9 split grid (proposal Fig. 3, updated).

---

## 6. Scripted reference player

The scripted player is the reference every learned result is compared against. It also proves every training change is physically reachable.

**How it works:** per-finger IK gives a press pose and a hover pose 10 mm above it. A chord change is lift, travel at hover height, press. Fingers that keep the same note stay down. Two fingers sharing a fret take opposite ends of it, which is what makes G reachable. Commands include gravity feedforward. One press depth (-0.75 mm) works for all four chords.

### Results (native MuJoCo 3.1.4, CPU)

| Check | Result | Source |
|---|---|---|
| Hold each chord for 60 s | All four, 100% contact | [ik-planner-coverage.md](experiments/ik-planner-coverage.md) |
| Max joint drift over 60 s | 0.11° (was 30.6° before the coupling) | same |
| Chord reached from rest | 4/4 | same |
| Ten training chord changes, 2.0 s each | 10/10 | same |
| Same at 1.0, 0.6, 0.4 s each | 10/10 | same |
| Same at 0.2 s each | 7/10 (Am→F, C→G, F→G fail) | same |
| C→G→F→Am→C, 10 cycles, one rollout | 10/10 | same |
| Two hands, C–Am–C, 10 cycles | 240/240 notes, F1 = 1.0, 3.77 ms mean onset error | [geometry-ek-two-hand.md](experiments/geometry-ek-two-hand.md) |
| Two hands, C→G→F→Am→C, 1 cycle | 48/48 notes | [ik-planner-coverage.md](experiments/ik-planner-coverage.md) |

Limits: open-loop (nothing reacts to measured contact), fixed forearm and instrument, no noise or perturbations, downstrokes at 70 BPM only. The two held-out changes were not run.

**TODO** Run the scripted player on all 81 training tasks once the strummer supports P2, P3, 90 and 110 BPM. This gives the reference column for every results table.

### 6.1 Human-like grip (experiment, 2026-11-19 to 11-21)

The fretting hand above comes down onto the strings from above, palm down. In an experiment kept separate from `strum/`, we moved it to a human-like grip: forearm level and under the neck, palm up, fingers curling up and over onto the fretboard. The strumming hand was rebuilt to lie almost parallel to the ukulele, palm toward the strings, swinging from an elbow pivot so its curled fingers brush the strings down and up. The whole scene was then turned upright for presentation.

| Check (native MuJoCo 3.16, scripted player) | Result |
|---|---|
| All four chords reached from rest and held 60 s | 4/4 |
| Ten training chord changes | 10/10 |
| Two hands, C–Am–C, 10 cycles, down-up-down strokes | 240/240 notes, F1 = 1.0, mean onset error 0.36 ms |
| Same, with the scene turned upright | identical to 13 digits |

What it took, each found by a failed check:

- **A forearm pose found by search.** Yaw -8°, pitch -4.5°, roll +14°, knuckles 29 mm from the nut, 60 mm below and 28 mm in front of the fretboard.
- **The fingertip marker moved 3.0 mm.** The planner aims one point on each fingertip. Measured for the old pose, it made every finger land one fret too high in the new grip.
- **Idle fingers move out of the way.** Otherwise the middle finger, reaching for the far G string at its sideways joint limit, hits the resting ring finger.
- **The standard G fingering** (index C2, middle A2, ring E3) instead of the project's (middle C2, index A2). With the old fingering, the index finger rolled over the fret-2 wire.

Adopting the grip into the project would change the planner (idle fingers) and the chord table (G fingering), so it belongs in the single table freeze (section 8).

**Ten chords (2026-11-21).** The roadmap's six extra chords (A, Dm, A7, C7, G7, E7) were added with the standard chart fingerings. In the same forearm pose, A, A7 and C7 passed at once. Dm, G7 and E7 failed: each needs two fingers on fret 2 and one on fret 1, and the far finger could not reach back. What was tried, in order:

| Idea | Result | What it taught |
|---|---|---|
| Every other fingering (24 per chord) | none pass | The pose, not the fingering, is the limit |
| Wrist tilt per chord | notes reached, but fingertips overlap by 2 mm | The wrist side-tilt hits its joint limit |
| **Forearm slide along the neck** (-15 to +120 mm), plus tilt | all ten pass the static check; 8 of 10 with physics | Sliding 9 mm toward the nut is what a player's arm does. The range is also sized for a capo later. |
| Spreading the fingers before landing | not applied | The remaining failures happen after landing, not in transit |
| Aim further behind the wire / wider shared-fret margin | **margin 3 mm: 9 of 10 with physics** (G7 now passes) | Fingers sharing a fret sit near a wire, and a settling fingertip rolls over it. No single setting helps every chord. |

Result: C, Am, F, G, A, A7, C7, G7 and E7 are verified with physics in the human-like grip (72 chord changes among nine chords). The same nine pass with real gravity (straight down in the upright scene, calibrated for it), and both hands play 240/240 notes upright with real gravity.

**More open-position chords.** Thirteen more chords within fret 3 and without barre were tested, chosen as minimal pairs and families (G, Gm, Gsus2 differ only on the A string; F#m and Amaj7 each differ from A on one string; Csus4 and Caug each add one finger to C). With real gravity, 18 of 23 chords pass physics: C, Am, F, G, A, A7, C7, G7, E7, Gm, Em7, Cmaj7, D7, F#m, Amaj7, Csus4, Gsus2, Caug. The five that fail (Dm, D, Dsus2, Fm, Eb) put two or three fingers on fret 2 across the far strings, or use the little finger. Dm still fails, with its middle finger on fret 1. The forearm slide changes the planner, the RL scene and its action space, so adopting it belongs in the table freeze. The full log of 23 steps, including two scripting bugs found by looking at pictures, is in [experiments/hand_pose/README.md](../experiments/hand_pose/README.md).

---

### 6.2 Songs with both hands (2026-11-28 to 11-30)

Five demo songs play with both hands in one simulation, with sound synthesized from the detected notes (hand-pose log, steps 61–71). Each chord change gets a ready margin: how long before the next stroke the new chord sounds right and stays right.

| Song | BPM | Notes F1 | Changes on cue |
|---|---|---|---|
| Riptide (loop) | 160 | 1.000 | 5/5 |
| Stand By Me | 118 | 1.000 | 48/48 |
| Can't Help Falling in Love (intro, verses) | 67 | 1.000 | 26/26 |
| Viva la Vida (no choruses) | 138 | 0.972 | 11/15 |
| Fly Me to the Moon (x10 stiffer arm, recalibrated) | 120 | 0.982 | 41/69 |

**Finding:** every change that keeps the arm placement still is on cue (75 of 75 at default settings); changes that move the forearm or wrist are the slow ones (23 of 112 at default settings). A stiffer arm (x10, recalibrated) helps up to a point (Fly Me to the Moon 24 → 41 of 69; x30 is worse); the changes still late need 210–320 ms of finger travel against a 177 ms window.

## 7. RL for the fretting hand

### 7.1 Task (stage 1: chords only)

- **Policy:** PPO, controls the 12 finger actuators of the left hand (splay, proximal and coupled distal for four fingers) at 50 Hz. Wrist, thumb and little-finger base hold their rest command.
- **Episode:** 9 s. Starts holding one chord; every 2.5–3.5 s the target changes.
- **Actor observations:** joint angles and speeds, fingertip positions, previous action, target chord as the fret per string (one-hot over frets 0–3 for each of four strings). The policy is never told which finger goes where.
- **Critic** also sees fingertip-to-target errors, contact forces and timers.
- **Simulator:** mjlab with MuJoCo Warp at a 4 ms step (the scripted evaluation uses native MuJoCo at 2 ms).
- Training uses 10 chord changes; Am→G and F→C are held out.

### 7.2 Reward

| Term | Weight | Meaning |
|---|---:|---|
| reach | 1.0 | assigned fingertips near their fretted position (4 cm scale) |
| reach_fine | 1.0 | same, 6 mm scale |
| clear | 0.5 | unused fingertips at least 15 mm above the fretboard |
| contacts | 1.0 | fraction of assigned fingers on the right string and fret |
| chord_ok | 3.0 | whole chord correct, no unwanted contact |
| unwanted | -1.0 | unwanted contact force |
| action_rate | -0.01 | change in action between steps |

### 7.3 Checks before training

- Contact bookkeeping self-check: five checks, all pass; two of them fail when the pre-review bugs are restored, so they detect what they should.
- Replaying the scripted planner through the RL action interface: held 100%, clean 100% on all ten training changes.
- An outside code review found three real faults in the evaluation path; all were fixed before Run 1 (see [rl-fretting.md](rl-fretting.md), "Checks on the first version").

### 7.4 Run 1 "pilot" (2026-11-10)

4096 environments, 3000 iterations, 1 h 46 min on one A40 (about 46,000 steps/s). Evaluation without exploration noise, 256 rollouts per change:

| Change | Held | Clean | Median time to chord |
|---|---:|---:|---:|
| Am→C | 1.000 | 0.863 | 0.08 s |
| Am→F | 1.000 | 0.992 | 0.08 s |
| C→Am | 1.000 | 0.863 | 0.08 s |
| C→F | 0.988 | 0.840 | 0.10 s |
| **C→G** | **0.000** | **0.000** | never |
| F→Am | 1.000 | 0.988 | 0.02 s |
| **F→G** | **0.000** | **0.000** | never |
| G→Am | 1.000 | 0.863 | 0.02 s |
| G→C | 1.000 | 0.828 | 0.08 s |
| G→F | 0.992 | 0.621 | 0.06 s |
| **All** | **0.798** | **0.686** | |

**Reading:**

- Every change that does not end in G is held essentially every time. Both changes into G always fail. G is the only three-finger chord and the only one where two fingers share a fret.
- The scripted planner does all ten changes, so into-G is a learning problem, not a reachability problem.
- Times to chord are tens of milliseconds because the model's finger actuators are very strong for links of a few grams. This is a property of the simulated hand, not of real hands, and it explains why "clean" lags "held": fast moves clip a neighbouring string or finger.
- Note: F→G is the matched training change for held-out Am→G. Until G works, the matched comparison cannot be made.

### 7.5 Run 2 (set up 2026-11-12)

Changes: (1) hold periods, where with probability 0.25 the new target equals the current chord, so the policy experiences holding a correct G; (2) exploration noise capped to [0.02, 0.5] and entropy coefficient lowered from 0.003 to 0.001; (3) extra evaluation diagnostics per finger. Two changes at once, so Run 2 cannot say which one mattered.

Not run on the old setup: its changes were merged on 2026-11-29 and carried into the human-like setup (section 7.8).

### 7.7 Ideas from published work, to adopt when RL training resumes (documented 2026-11-23)

Not implemented yet: the RL code cannot be run on this machine (no mjlab), and each item changes the reward or the observation, so it belongs with the single table freeze and a test run.

| Idea | Source | Why we would adopt it | Change |
|---|---|---|---|
| Tell the policy which finger presses which string | Two-stage RL piano curriculum in mjlab (Biomimetics 2026): a fingering grid in the observation and a per-finger reward | Our reward already scores each assigned finger (`reach`), but the observation gives only frets per string (7.1), so the policy must guess the assignment; the piano work found the explicit assignment reduced ambiguity | add a finger-to-string one-hot to the actor observation; or keep it as an ablation for H1 (goal format) |
| Two-stage curriculum | same | Find the notes first with weak smoothness penalties, then resume from that checkpoint with stronger ones and a finger-speed limit (6.5 rad/s there); it also covers the "finger speed cap" item of the table freeze | stage 1: current weights with `action_rate` reduced; stage 2: resume, restore penalties, add a speed cap |
| Weight multi-finger chords more | same (x1.08 for two keys, x1.15 for three or more) | Stabilizes learning of chords, which are all multi-finger here | scale `chord_ok` by the number of fretted strings |
| Reward keeping open strings clear | Synchronize Dual Hands (arXiv 2409.16629): `min((d / 7 mm)^2, 1)` per open string, d = closest finger part | Our `clear` term only lifts unused fingertips; an open string is muted by any finger part touching it, which the unwanted-contact penalty catches only after contact | add one term per open string from the closest finger segment distance |
| Look-ahead over the next chords with their timers | same (five future notes) | Songs (section 8) need the next chord early, to start moving before the deadline | stage 2 (timing) observation |
| Tempo variation ±20 BPM in training | same | Robustness to tempo for songs | at the timing stage |

### 7.8 Human-like setup (2026-11-29/30)

The task moved to the frozen chord table ([rl-fretting.md](rl-fretting.md), "Human-like setup"): forearm under the neck on three slide joints, real gravity, soft fingertip pad A; 26 chords (the 28 minus Am7, no fretted string, and barre Dsus2), frets 0–4 (goal input 20 numbers); arm placement scripted (wrist, thumb, little-finger base and the three slides take the target chord's calibrated command), the policy drives the same 12 finger actuators. 650 directed changes split by structure (fingers kept, moving, lifted; arm move yes or no): 518 train, 66 development, 66 final held-out, each held-out change with training changes of exactly its kind. Checked before training: six chords hold in MuJoCo Warp as in native MuJoCo; all 26 hold after 1 s natively. Smoke test (2026-11-30): the self-check showed most chords' fingertip-tendon commands (2.0–2.67) lay outside the policy's range (0–2); widened to the actuators' full range. Three seeds trained.

Evaluation (2026-11-30): the sound rule is the main score, with the ready time (when the chord sounds right and stays right) against each demo song's tightest window; the strict held and clean are the second score ([experiment-design.md](experiment-design.md), section 6).

**TODO:** results (dev and train, by arm move; held-out once).

### 7.6 Figures to make

- **TODO** Training curves from W&B (`transition_success`, `clean_success`, `chord_ok`).
- **TODO** Per-change bar chart: held and clean, RL vs. scripted.
- **TODO** Short clip: RL policy failing into G (Run 1) vs. succeeding (if Run 2 fixes it).

---

## 8. Beyond the proposal

Candidate directions, not yet committed. Each says what it would show and what it costs. OPEN: pick which ones to do.

| Idea | What it would show | Cost | Status |
|---|---|---|---|
| **Deadline / tempo in the RL task** | The "on cue" part: is the chord ready before the strum? Measured as ready margin. | Medium | **TODO**, needed for any timing claim |
| **Advance notice test** | At test time, tell the policy the next chord later and later; find when it stops being ready in time. | Small once timing exists | Planned in README |
| **Instrument pose shifts** | Shift and tilt the ukulele slightly at test time (not observed by the policy). Robustness. | Small to medium | Planned in README |
| **Effort and smoothness** | Actuator effort and fingertip jerk per change, RL vs. scripted. | Small | Planned in README |
| **Residual RL on the IK plan** | Following DexDrummer: the policy corrects the scripted planner instead of learning from scratch. Could fix into-G and be a clean comparison. | Medium | Idea |
| **Curriculum for G** | Train on easy changes first, then add G. Alternative fix for into-G. | Small | Idea |
| **H1 goal formats** | Event timeline vs. symbolic IDs (proposal). | Medium, mostly GPU time | **TODO** |
| **H2 joint two-hand policy** | One policy for both hands (proposal). | Large, risky | **OPEN** |
| **Fallback: recovery policy** | From the proposal appendix: learn to retry, delay or skip after fretting failures. | Medium | Only if H1/H2 stall |
| **Human-like fretting grip** | The hand holds the neck as a player does. A more realistic contact problem, and the look the demo needs. | Done in the experiment; adoption needs a planner change and the standard G fingering | **Done (experiment)**, see 6.1 |
| **Swinging strumming hand, down and up strokes** | Upstrokes as real notes, from a forearm swing instead of a sliding stage | Done in the experiment | **Done (experiment)** |
| **Upright scene, concert-ukulele look** | Presentation only. Gravity is turned with the scene, so physics and results are unchanged. | Done in the experiment | **Done (experiment)** |
| **Forearm slide and wrist tilt per chord** | The fretting arm shifts along the neck as a player's does; needed for low-fret chords, and later for a capo | Done in the experiment; adoption changes the RL action space | **Done (experiment)**, 9 of 10 chords |
| **Bendable strings (deformable-object manipulation)** | Strings that bend under the finger and must be pressed onto the fret; the strumming hand brushes real strings. Turns the task into manipulating tensioned deformable linear objects, where force matters (roughly 1.5–2.5 N per string near fret 2, against 0.06–0.46 N today). | Several days. MuJoCo Warp (used by mjlab) has no mesh-to-flex contact, so the plan is a string of short rigid pieces and springs; Newton and Isaac Lab are free alternatives. Research and plan: [future/deformable-strings.md](future/deformable-strings.md) | **Planned next, after the current goals** |
| **Single table freeze** | Collect every chord-table change (finger speed cap, six more chords, human-like grip, barre chords if they pass) into one table, so the policy is retrained once before the demo, not twice | Planning | **OPEN** |

**Predictions first.** Before any held-out evaluation, we commit our predictions to `docs/`, so the git history shows they came first.

---

## 9. Results

**TODO.** Planned tables:

1. Training vs. held-out, per chord change, next to the matched training change and the scripted reference (held, clean, ready margin, F1).
2. H1: event vs. symbolic goals, training vs. held-out F1.
3. Advance-notice curve: success vs. how early the next chord is announced.
4. Pose-shift robustness.

---

## 10. Limitations

- The fretting forearm and the ukulele are fixed in space. This models a supported-instrument robot, not a human grip.
- Strings are rigid: no bending, plucking physics or audio.
- The right hand does not collide with the strings; its notes come from geometric crossings.
- The project's scripted strummer plays only downstrokes at 70 BPM. The experimental swinging hand plays any pattern (down, up, mute) at any tested tempo (67–138 BPM), over a held chord; mutes rely on right-hand/string collisions being off (the hand overlaps a string by 3.2 mm), and loudness is not modelled.
- In the first upright presentation scene, gravity was turned with the instrument so the physics matched calibration, pointing into the back of the ukulele. The nine-chord setting is now calibrated for real gravity (straight down when upright); the four-chord demo clip still uses the earlier setting.
- The ukulele is fixed in space (no stand dynamics), and pressing forces are 0.06–0.46 N per string, well above the 0.01 N threshold but below what a real nylon string needs (about 1–3 N).
- The left hand is the upstream Shadow Hand plus our J1 = J2 coupling.
- Finger actuators are strong for their link masses, so movement times are unrealistically short.
- Only two held-out chord changes.
- RL training (MuJoCo Warp, 4 ms) and scripted evaluation (native MuJoCo, 2 ms) use different simulators and steps. Final RL numbers should be confirmed by replaying in native MuJoCo.
- Simulation only, no noise or disturbances.

---

## 11. Presentation plan

**December 3**, in class, 4:00–7:20 pm: at most 4 min 30 s, strictly timed, then 30 s to switch laptops; no questions. Asked for: problem and motivation, approach, progress and results, main challenges, remaining work; figures and short videos, no text-heavy slides, no reading from a script. Bring laptop adapters.

Deck (seven slides, about 35–40 s each; slides artifact, made 2026-11-30):

1. Title with the Riptide clip at 160 BPM (sound on).
2. The problem: a chord is a multi-finger contact goal with a deadline (timeline of one chord change; 114–435 ms windows).
3. Approach: two Shadow Hands, human-like grip, contact judged by sound; scripted reference, then RL.
4. Result 1, chords: 27 of 29 open chords plus barre Dsus2; barre chords 1 of 14, 6 of 14 with a fingertip that bends back.
5. Result 2, songs: Stand By Me clip; changes on cue without an arm move 75/75, with one 23/112; Fly Me 24 → 41 of 69 with a stiffer arm.
6. Result 3, RL: split and setup; dev scores against matched training changes, by arm move (numbers TODO).
7. Challenges and remaining work.

## 12. Changelog

- 2026-10-21: repository created.
- 2026-10-22: proposal-stage setup; first C-chord hold on CARC (job 13300717); scripted strumming and note scoring.
- 2026-11-02: first merge of `jith` into `main` (PR #1).
- 2026-11-09: parameterized ukulele, J1 = J2 coupling, IK planner, all four chords and ten training changes pass; fretboard contact rule relaxed.
- 2026-11-10: RL environment built; outside review found three evaluation faults, all fixed; Run 1 trained.
- 2026-11-12: Run 2 changes committed on `jith`.
- 2026-11-19: `main` merged into `ek`; this report started. Human-like grip experiment begun.
- 2026-11-21: human-like grip verified with physics (4/4 chords, 10/10 changes, 240/240 notes); swinging strumming hand with upstrokes; upright scene and concert-ukulele look; first video rendered. Committed as `experiments/hand_pose/` (4184ac5). Six more chords tried in the human-like grip; with a forearm slide, per-chord wrist tilt and a 3 mm shared-fret margin, 9 of 10 chords verified with physics (Dm fails). Found a label bug: calibration treats any label starting with "G" as G, which would turn G7 into G. Recalibrated the nine chords for real gravity (same 9/10); both hands 240/240 upright with real gravity. Decided to choose the ten-chord held-out groups before running new chord changes. Thirteen more open-position chords tested: 18 of 23 pass physics with real gravity. Checked bendable strings: possible in native MuJoCo, blocked in MuJoCo Warp by missing mesh-to-flex contact; planned as the next experiment after the current goals, starting from a string of linked rigid pieces.

- 2026-11-21 (later): 6 mm nut-side margin for fingers sharing a fret: Dm passes for the first time; 20 of 23 open chords. Fret-4 chords added (Em, Fmaj7, E, C#m); 23 of 27 pass, Fmaj7 with the little finger on C4. Barre support built (one finger on several strings); 1 of 12 barre chords passes statically. Thumb clear-pose option and higher lift tested (higher lift rejected). Palm contact found to be a collision-shape artifact; a narrow exception prepared, decision pending. Song list final at seven. Risk register started ([risks.md](risks.md)); manipulation scope reviewed ([manipulation.md](manipulation.md)).
- 2026-11-22/23: E and Fm pass (fingers spread before landing; planner keeps pressing fingers off the palm): 27 of 29 open chords under the strict rule. Barre chords got their own hand placement (two short forearm moves). The first barre physics run was void: the new move pushed the wrist into a floor plane that holds nothing up and that the static check ignored. With the floor out of reach, barre Dsus2 passes physics; the other 13 fail, the barre finger pressing at most one of its strings. The floor is now removed from all physics scenes, and the barre placement search runs once per chord instead of once per press depth.
- 2026-11-23 (later): barre planner fixed to use the real fingertip shape; static check now rejects a barre finger pressing its strings unevenly. Tested our hypothesis that barre chords need a fingertip that bends backward: with only that freedom added, 6 of 14 barre chords become feasible against 1 of 14 for the real hand, using 16–30° of backward bend. Barre chords closed for this hand. Published work reviewed ([research/published-work.md](research/published-work.md)).
- 2026-11-23 (evening): chord table frozen: 28 chords, soft fingertip pad A on the whole hand (same chords pass as with hard fingertips; closer to a human fingertip). The sound rule (what each string would sound) is now the main score, the strict rule the second ([risks.md](risks.md), entry 6). Demo set decided: Fly Me to the Moon, Riptide and Stand By Me (D as Dsus2) in full; Viva la Vida without the choruses (strum chart: [songs/viva-la-vida-strum.md](songs/viva-la-vida-strum.md)); Can't Help Falling in Love intro and verses; Death Bed and Hey, Soul Sister dropped. Title options listed (section 2.4).
- 2026-11-28: working title *Strum on Cue: Ukulele Playing with Dexterous Robot Hands*. Strum patterns: Stand By Me `D.mD..m.` with mutes, Riptide `D.D..UDU`. Pattern player for the swinging hand: every demo pattern and the benchmark's P1–P3 at 110 BPM play every note, onsets within ±5 ms after a 14 ms command lead. Experiment design written up ([experiment-design.md](experiment-design.md)).
- 2026-11-28 (later): song player for both hands with a new on-cue score (ready margin per chord change). Fingers trail their commands by 100–190 ms; a 45 ms velocity feed-forward fixed it: Riptide plays every note with all 5 changes ready 20–36 ms early; in Viva la Vida C→Dsus2 is never ready in its 144 ms (slow wrist and forearm placement motors). Repo tidied; repo-structure.md and references updated.
- 2026-11-29: measures redesigned (sound rule plus cleanliness, force margin, ready margin). Sound synthesis and videos with sound (Riptide, Viva la Vida). Strumming tempo range: eighths to 240 BPM, back-to-back downs to 160, mutes to 138. Stiffer arm motors for Viva la Vida (recalibrated): C→Dsus2 still late (finger-limited). Three test factors (arm move, look-ahead, instrument shift) and a benchmark v2 draft with all demo patterns and tempos. Strumming with real contact (experiment). Song drafts from Ultimate Guitar for Stand By Me, Fly Me to the Moon, Can't Help Falling in Love (confirmed the same day). Archive created. 60 s holds never caught a 10 s pass: 10 s for new runs.
- 2026-11-29 (later): all five demo songs recorded with sound. Riptide (also at 160 BPM), Stand By Me and Can't Help Falling in Love: every note, every change on cue; Viva la Vida 11/15 (one late slot per cycle, accepted); Fly Me to the Moon notes 97%, 24/69 changes on cue. Across the songs every change without an arm move was on cue (75/75); with an arm move 23/112 at default settings.

- 2026-11-30: final title *Learning to Play Ukulele with Robot Hands*. Presentation format known (4 min 30 s, December 3) and report deadline (six pages, December 6). Riptide's tempo set to 160 BPM (102 was too slow for the song). Fly Me to the Moon recalibrated with a x10 stiffer arm: 41/69 changes on cue, notes 98.2% (x30 worse). Smoke test passed after widening the fingertip-tendon range; three seeds trained. Evaluation now scores the sound rule and the ready time (`strum/sound_rule.py`, tested against the hand-pose rule); `scripts/rl_results.py` makes the tables. Slides drafted.

---

## Appendix A: reproducing the numbers

Run from the repository root. Each run needs a new output folder.

```bash
# Unit tests
python -m unittest discover -s tests -t . -v

# Scripted player
python scripts/check_geometry_integration.py
python -m strum.fretting calibrate --placements assets/fretting_seed_v1 --output outputs/holds
python -m strum.fretting coverage --run outputs/holds --output outputs/coverage
python -m strum.fretting transition --run outputs/holds --cycles 10 --two-hands --output outputs/two-hand

# RL on CARC
sbatch slurm/fret_train.sbatch
sbatch --export=ALL,CHECKPOINT=<path to model_N.pt>,SPLIT=train slurm/fret_eval.sbatch
```

Do not run `SPLIT=heldout` until rewards, observations and training length are frozen.
