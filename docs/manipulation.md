# Robot manipulation and this project

The subject is dexterous manipulation; the ukulele makes it measurable. Every note says which contact was made, where, with what force and when.

## The problem

A multi-fingered hand must reach a multi-finger contact configuration (which finger presses where, hard enough, touching nothing else), switch between configurations by a deadline set by another hand, and do this for combinations it never practised.

| Music | Manipulation |
|---|---|
| Chord | Multi-finger contact configuration on small, closely spaced targets (strings 10 mm apart, frets 18–21 mm wide) |
| Chord change | Transition between contact states: some contacts kept, some broken, some made (as in regrasping or finger gaiting) |
| Tempo, strum | Deadline set from outside, by the other hand |
| Strumming | Timed sweeping contact across closely spaced rigid objects |
| Held-out change, chord, tempo or song | Compositional generalization: a new combination of practised parts |
| Notes (F1, ready margin) | Automatic ground truth for every contact and its timing |

## What the hand has shown

| Finding | Manipulation problem | Evidence |
|---|---|---|
| Failures are fingers crowding each other, not targets out of reach | Dexterity in narrow, cluttered workspaces | D, Eb, E and barre chords fail on finger–finger or finger–palm contact; every target is reached within 1 mm |
| Which finger takes which target decides feasibility | Contact allocation, as in grasp synthesis | Fmaj7 fails with the ring finger on C4, passes with the little finger |
| A feasible pose can still be unreachable without collision | Approach planning for multi-contact | Fmaj7 and E hold cleanly but brush fingers on the way in |
| Where a contact lands inside its zone matters | Robust contact placement; rolling under load | A 6 mm margin on the nut side fixed Dm |
| Some configurations need the arm | Arm–hand coordination | Dm, Fm, F#m, Amaj7 and the fret-4 chords need the forearm to slide or the wrist to tilt; chord changes that move the arm are the slow ones (23 of 112 on cue against 75 of 75) |
| Some configurations need a joint the hand lacks | Embodiment limits | Barre chords: 1 of 14 feasible as built, 6 of 14 with only a backward-bending fingertip joint |
| How a joint is driven decides which contacts carry force | Underactuation | The coupled fingertip tendon gives way under load, so a barre lifts at the tip |
| Collision shapes and depth can mislead | Validity of contact models | The palm's box is larger than the visible palm; Eb's finger base presses it with 22.9 N at under 0.1 mm depth |
| A learned policy fails on specific configurations, not on new combinations | Atomic skills versus composition | v2: never-practised changes as good as matched practised ones (sound 44.7% vs 41.4%); 12 of 26 chords never learned |
| Configurations that tolerate force are the ones learned | Contact stability and learnability | Force a chord tolerates vs v2 learnability: Spearman 0.57, p = 0.002 |
| New sequences of known contact sets cost nothing, tested one change at a time | Skill libraries: cover each grasp, not each transition | No gap between held-out and training changes for any condition; held-out strum patterns and tempos; song excerpts from two hands trained apart with corrections on planned motions (song F1 0.90–0.99) |
| A new set of simultaneous contacts did not compose from its parts (one clean test) | Multi-contact grasps need their own practice | Never-practised G: 11% (v3-full), 21% (v4), though every contact appears in a training chord; its fingers reach their places but the hand touches a string that should ring. Two-finger Em7 and Csus4: 85% and 83%. Dm (16%, 17%) is weak even when trained on |
| Telling the hand the goal helps more than sensing | Goal-conditioned grasping | Per-finger targets +24 points; fingertip forces +7, less than training twice as long (+9) |
| Making contact is the bottleneck; corrections on a planned pose close it | Residual RL on a planned or demonstrated pose | Fretting held-out 74% learned (v3-full), 90% with the deadline reward (v4+cue), 100% residual; strumming from scratch plays only with dense stroke rewards (F1 0.003 → 0.996–0.999), and only the residual mutes |
| Shaping can pay a policy to avoid the risky contact | Reward design for strikes (hammering, pressing, drumming) | From scratch the first strummer rests on the path and skips the strokes |
| Shaping can pay a near-miss; paying for the whole configuration after a deadline mostly removes it | Reward design for multi-contact goals | Middle finger on the farthest string: 56% (v4) → 81% with a reward for the whole chord after a deadline; A minor learned in 4 of 5 seeds; E minor lost in 3 of 5 seeds when the policy is not told the time (0 of 3 when it is). The same pay without a deadline: 61%, so the timing matters, for reasons not yet known |
| Readiness on isolated transitions need not carry over to sequences | Evaluating skills in context | Ready in time on single changes against on cue in songs, same policy and changes: Spearman −0.77 across 11 policy seeds, 0 across the 88 pairs of seed and change |
| A learned correction copes with a moved object where the script fails | Robustness to object pose | Ukulele 1 mm away from the strumming hand: script 0.79 (an earlier version), residual 0.92, residual trained on moved ukuleles 0.99 |
| Practising with a moved object helps beyond the range practised; touch does not | Robustness to object pose | Ukulele moved 4 mm across the strings: fretting trained on ±2 mm shifts keeps 11.5 points more than v2; touch adds nothing (exploratory sweep) |

## What the experiments do not cover yet

| Gap | Why it matters for manipulation | Where it can enter |
|---|---|---|
| Calibrated presses are light (0.02–0.15 N) | Force regulation: a real string needs 1–3 N. The hand can do it: 22 of 26 chords still sound right at ≥ 1 N when pushed harder (hand-pose log, step 72) | A force target in the reward; bendable strings |
| Arm placement is scripted | Arm–hand coordination is where changes are slowest | A run where the policy also controls the arm |
| Touch added little to the fretting hand (+7 points, less than training longer) and nothing with the instrument moved 4–6 mm | Closed-loop contact correction should matter most when the object moves | A reward that pays for correcting after a shift; touch with a history of contacts |
| Simulation only, rigid strings | Transfer to real hands and instruments | Bendable strings ([future/deformable-strings.md](future/deformable-strings.md)) |

## Contribution

- **Manipulation:** which precise multi-finger contact configurations a dexterous hand can reach and switch between on time, what limits the rest, and whether a learned policy carries the skill to unpractised combinations, with exact ground truth and matched controls.
- **Testbed:** an open MuJoCo environment where contact, force and timing are scored automatically.
- **Scope:** simulation, one hand model, rigid strings.

## Sources

Industrial Dexterity Benchmark (arXiv 2607.14021); connector mating for wire harnesses (2503.09409, 2602.22100); From Power to Precision (2511.13710); RoboCombine (2610.15425); RoboPianist (2304.04150); Stabilize to Act (2309.01087); Gao et al. 2024 (2403.05110); CompoSuite (2207.04136); Diagnosing Compositional Generalization (2607.29687); DeXtreme (2210.13702); PLATO Hand (2602.05156); ARISTO Hand (2605.30508).
