# What this project is about: robot manipulation

**The foundation and goal is dexterous robot manipulation. Music is the environment we chose to study it in, not the subject.** We still do justice to musical accuracy, because exact musical ground truth is what makes the manipulation measurable.

## The problem, in manipulation terms

A multi-fingered hand must **reach a specified multi-finger contact configuration** (which finger presses where, with enough force and without touching anything else) **by a deadline set from outside**, while **a second hand acts in time with it**, and it must do this for **combinations of target, deadline and coordination it never practised**.

| Musical word | Manipulation meaning |
|---|---|
| Chord | A multi-finger contact configuration on small, closely spaced targets |
| Chord change | A transition between contact configurations: some contacts kept, some broken, some made |
| Tempo | The time available to complete the transition |
| Strum pattern | The timing imposed by the other hand |
| Held-out chord change | An unpractised combination of practised parts (compositional generalization) |
| Note accuracy (F1) | Exact, automatic ground truth for every contact and its timing |

## Why music is a good testbed for manipulation

- **Exact ground truth for free:** every note says which contact, where, and when. Most manipulation tasks have to hand-label success.
- **Tight, known tolerances:** frets are 18–21 mm wide and strings about 10 mm apart, so precision is not optional.
- **Timing is part of success:** a correct contact that arrives late is a failure, as on an assembly line or in a handover.
- **Built-in structure for generalization:** chords share parts (the same finger on the same string and fret), so we can hold out combinations and know exactly what is new.

## Each part of the project, and the real-world problem it stands for

| What we built or study | Manipulation problem | Real-world examples | Evidence it matters |
|---|---|---|---|
| Fingertips on 10 mm-spaced strings inside 18–21 mm frets, with force | Precise contact with small, closely spaced targets | Electrical connector insertion, wire-harness assembly, electronics; pressing buttons and keys | Industrial Dexterity Benchmark (2026, arXiv 2607.14021): cable routing, connector insertion and precision assembly "still rely heavily on manual labor"; connector mating for wire harnesses (arXiv 2503.09409, 2602.22100); "From Power to Precision" on fine dexterity for multi-fingered hands (arXiv 2511.13710); a prosthetic hand designed for typing (DigiArm, arXiv 2602.23017) |
| Making and breaking contacts in a chord change; keeping "guide fingers" down | Transitions between contact states | Regrasping, finger gaiting, tool handling | Skill-recombination study: failures "concentrate at transitions" between skills (arXiv 2610.15425) |
| Chord ready before the strum (deadline) | Contact under timing constraints, anticipation | Assembly on a moving line, handovers, catching | Instrument-playing robots are used as benchmarks for exactly this: RoboPianist (arXiv 2304.04150) |
| Left hand holds a configuration while the right hand acts in time | Bimanual role split: stabilise and act | Holding a part while fastening it; zipping a jacket; cutting while holding | "Stabilize to Act" (arXiv 2309.01087); AsymDex (arXiv 2411.13020) |
| Held-out chord changes, matched controls | Compositional generalization: recombining practised skills | Doing a known step in a new order or a new setting | Gao et al. 2024 (arXiv 2403.05110); CompoSuite (arXiv 2207.04136); diagnosing compositional generalization (arXiv 2607.29687) |
| Event goals vs label goals | Goal specification for manipulation | Instructions as target states vs task names | (our H1 hypothesis) |
| Finger speed cap, joint coupling, native-MuJoCo replay | Realism, sim-to-real gaps | Any learned controller moved to hardware | DeXtreme (arXiv 2210.13702) |
| Fingertip contact point differing from the planner's marker (step 7 of the hand-pose log) | Contact modelling for curved fingertips | Precision grasps with rounded or nailed fingertips | PLATO Hand: fingernails to shape contact for precision (arXiv 2602.05156) |
| Human-like grip, idle fingers making room, forearm slide | Whole-hand posture and arm support for fine tasks | Working in tight spaces, ergonomic robot postures | (our hand-pose experiment) |
| Bendable strings (planned) | Deformable linear object manipulation under tension | Cable routing, wire harnesses, suturing | See [future/deformable-strings.md](future/deformable-strings.md) |

## What the chord work has shown, as manipulation problems

From the human-like grip experiment (27 chords tested with physics; [hand-pose log](../experiments/hand_pose/README.md), steps 24–46). Each finding is a general manipulation problem that the ukulele makes measurable.

| Finding | Manipulation problem | Evidence |
|---|---|---|
| Most failures are fingers crowding each other, not targets out of reach | Dexterous manipulation in cluttered, narrow workspaces; self-collision | D, Eb, E and the barre chords fail on finger-on-finger or finger-on-palm contact; every target is reached within 1 mm |
| Which finger takes which target decides whether a configuration is feasible | Contact allocation (as in grasp synthesis: choosing which finger makes which contact) | Fmaj7 fails with the ring finger on C4 and passes with the little finger; Fm is worse with the ring finger on A3 than with the little finger |
| A pose can be fine and the way into it still collide | Motion through narrow passages; approach planning for multi-contact | Fmaj7 and E held all notes for 60 s cleanly but brushed fingers on the way in |
| Where a contact lands within its target zone matters, and which way it drifts | Robust contact placement: margins from boundaries, rolling under load | Fingers sharing a fret rolled onto the nut-side wire; a 6 mm margin on that side fixed Dm, which had failed every other approach |
| The hand needs help from the arm and wrist for some configurations | Arm–hand coordination; using redundant degrees of freedom | Dm, Fm, F#m, Amaj7 and the fret-4 chords need the forearm to slide or the wrist to tilt; 15 chords need neither |
| Contact by finger segments, not only fingertips | Whole-hand (non-fingertip) contact, rarely handled by dexterous RL rewards | Barre chords press with the finger's middle and base; the RL contact rule only counts fingertips today |
| A simplified collision shape can decide a result, and depth alone misleads | Validity of contact models in simulation | The palm's box shape is larger than the visible palm; finger bases touch it only 0.02–0.08 mm deep, yet Fm's presses it with 0.22 N and Eb's with 22.9 N |
| A fast geometric check predicts most physics outcomes, but not all | Model-based screening before expensive simulation | Static check matched physics for 21 of 23 chords; physics rescued Dsus2 and rejected Fm |
| Some contact configurations need a joint motion the hand does not have | Embodiment limits; hardware design for contact (cf. hands built with backward-bending fingertips, e.g. ARISTO Hand 2026) | Barre chords: 1 of 14 feasible with the real hand, 6 of 14 when only the fingertip joint may bend back on its own (16–30° used); same planner and rules (step 55) |
| How a joint is driven decides which contacts can carry force | Underactuation and joint stiffness in contact-rich manipulation | Gmaj7: the barre reaches all three strings in plan, but the fingertip and middle joints share one tendon actuator at half the knuckle's stiffness; under load they give way and only the knuckle presses, so the fingertip end lifts (C never pressed, at any depth or pad softness; step 58) |
| Simulated pressing force is far below what a real string needs | Sim-to-real gap in contact force | 0.06–0.47 N simulated vs about 1.5–2.5 N for a real string (the bendable-string future work) |

## Scope check (2026-11-21)

The project's claim is about manipulation. Ranked by how directly each part serves it:

1. **Core (the claim rests on these):** the RL fretting policy reaching multi-finger contact configurations; chord changes as transitions between contact states, under a deadline; held-out chord changes with matched controls (compositional generalization); the scripted reference it is compared against. **Open:** Run 2 results (the fix for chords with two fingers on one fret), timing in the RL task, held-out evaluation, H1.
2. **Supporting (makes the core harder, more realistic or better measured):** the human-like grip, more chords (and a richer held-out split), real gravity, the forearm slide and wrist tilt, contact placement margins, the contact rule and its exceptions, the failure analyses above.
3. **Evaluation and communication:** songs (long-horizon held-out tests), sound, video, the webpage, the concert-ukulele look, the voice recordings.
4. **Future work:** bendable strings (deformable-object manipulation), capo, a joint two-hand policy (H2).

What to report so the manipulation is in front:

- **Per chord change:** held, clean, time to chord and ready margin before the strum, contact placement (distance from the fret wire), pressing force per string, unwanted contact force; RL next to the scripted reference and the matched training change.
- **Difficulty by structure, not by chord name:** how results vary with the number of fingers that move, fingers kept down, fingers sharing a fret, and whether the forearm has to move.
- **Ablations the experiment already supports:** with and without idle fingers making room, the slide and wrist tilt, the nut-side margin, the palm exception; each as a change in how many configurations are feasible and why.
- **Failure taxonomy:** crowding, approach collision, wire landing, palm artifact, unreachable; with pictures.

Risks of each choice, and how they affect RL and the results: [risks.md](risks.md).

## Priority check (2026-11-23, user's question: is each decision serving the manipulation research goals?)

**Partly.** The core question (section 2 of the report: can a learned policy reach a specified multi-finger contact configuration by an externally set deadline, and does that carry over to unseen combinations?) needs RL results on held-out combinations. RL has not moved since the pilot (run 1, Nov 10; run 2 set up Nov 12). Since then the work has been chord feasibility in the human-like grip: 29 open chords, 14 barre chords, songs.

- **Served the research goals:** physics-checked targets (the policy is only asked for reachable contact configurations); a strict, fixed success definition; held-out design; the manipulation findings above (contact allocation, crowding, arm–hand coordination, contact-model validity, and the embodiment limit on barre chords). These are results for the "which configurations can this hand reach, and why not the rest" question (report section 2.4, option RQ-B).
- **Served mainly the demo:** song coverage, the barre-chord push for specific songs, the voice tracks. Useful for presentation, low value for the core question; they also delayed the table freeze (planned November 24) that RL needs.
- **Recommendation:** freeze the table with what passes physics, adopt it in the RL scene, and spend the remaining time on RL and held-out evaluation; songs stay evaluation material. Chord work continues only where it changes a research result (for example the soft pad, if it changes which contact configurations are reachable).

**Which decisions must be close to reality, because the research questions depend on them:**

| Decision | Why it matters for the questions | Closeness to reality now |
|---|---|---|
| Success definition (when is a chord "reached") | It is both the RL reward target and the evaluation | sound rule adopted as the main score (2026-11-23): what each string would sound; the strict rule kept as the second score. Still far more lenient than reality on force ([risks.md](risks.md), entries 6 and 7) |
| Hand, grip and gravity | They decide which configurations exist and how hard they are | human-like grip with real gravity, verified; not yet in the RL scene |
| Fingertip contact | It decides which configurations are reachable (barre chords) | soft pad A on every fingertip in the frozen table (sinks 0.4–0.7 mm; a human fingertip 1–3 mm); same chords pass as with hard plastic |
| Deadlines (tempo, strum timing) | The core question is about reaching contact by a deadline | from real songs and tempos |
| Forearm placement slides | Part of reaching barre and low-fret chords | plausible for an arm-mounted hand; scripted, not learned |
| Rigid strings, light force | Sound quality, not reachability | unrealistic; stated as a limitation, bendable strings are future work |

## How to state the contribution

- **About manipulation:** how well a learned multi-finger policy reaches precise contact configurations on time, and whether that carries over to unpractised combinations, measured with exact ground truth and matched controls.
- **About the testbed:** an open MuJoCo environment where contact, force and timing are all scored automatically.
- **Scope:** simulation only, one hand model, rigid strings for now. Musical results are a means of measurement, not the claim.

## Sources

Papers by arXiv identifier in the table. Full titles: Industrial Dexterity Benchmark (He et al., 2026); AI-based Framework for Robust Model-Based Connector Mating in Robotic Wire Harness Installation (2025); Behavioral Cloning for Robotic Connector Assembly (2026); From Power to Precision: Learning Fine-grained Dexterity for Multi-fingered Robotic Hands (2025); DigiArm (2026); Exploring the Limits of Combinatorial Generalization in Embodied Manipulation (2026); RoboPianist (Zakka et al., 2023); Stabilize to Act (Grannen et al., 2023); AsymDex (2024); Efficient Data Collection for Robotic Manipulation via Compositional Generalization (Gao et al., 2024); CompoSuite (2022); Diagnosing Compositional Generalization in Sequential Robot Tasks (2026); DeXtreme (Handa et al., 2022); PLATO Hand (2026).
