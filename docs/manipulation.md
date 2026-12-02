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

## What the experiments do not cover yet

| Gap | Why it matters for manipulation | Where it can enter |
|---|---|---|
| The policy cannot feel contact | Closed-loop contact correction is central to dexterous manipulation; the actor sees no touch signal, only the critic does | v3: add fingertip contact forces to the actor's observation |
| Calibrated presses are light (0.02–0.15 N) | Force regulation: a real string needs 1–3 N. The hand can do it: 22 of 26 chords still sound right at ≥ 1 N when pushed harder (hand-pose log, step 72) | Report pressing force in every evaluation; a force target in the reward; bendable strings |
| No uncertainty in object pose | Robustness: a closed-loop policy should cope with an instrument that moved; the scripted player fails at 2 mm | Evaluation with an unobserved instrument shift |
| Arm placement is scripted | Arm–hand coordination is where changes are slowest | A run where the policy also controls the arm |

## Contribution

- **Manipulation:** which precise multi-finger contact configurations a dexterous hand can reach and switch between on time, what limits the rest, and whether a learned policy carries the skill to unpractised combinations, with exact ground truth and matched controls.
- **Testbed:** an open MuJoCo environment where contact, force and timing are scored automatically.
- **Scope:** simulation, one hand model, rigid strings.

## Sources

Industrial Dexterity Benchmark (arXiv 2607.14021); connector mating for wire harnesses (2503.09409, 2602.22100); From Power to Precision (2511.13710); RoboCombine (2610.15425); RoboPianist (2304.04150); Stabilize to Act (2309.01087); Gao et al. 2024 (2403.05110); CompoSuite (2207.04136); Diagnosing Compositional Generalization (2607.29687); DeXtreme (2210.13702); PLATO Hand (2602.05156); ARISTO Hand (2605.30508).
