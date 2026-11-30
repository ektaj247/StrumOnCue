# Bendable strings: deformable-object manipulation

Status: researched 2026-11-21. Not part of the main project. Planned as the first experiment after the current goals, so its results can be shown and discussed under "next steps".

## Summary

- Today the strings are rigid rods. The hands make precise, timed contacts, but nothing deforms, so the project is **multi-finger contact under timing constraints**, not deformable-object manipulation.
- With strings that bend under the finger and must be pushed onto the fret, it becomes **manipulation of tensioned, anchored deformable linear objects**, where force and contact matter, not only position.
- **Native MuJoCo** can model a bendable string. **MuJoCo Warp**, the GPU simulator that mjlab trains with, cannot yet let a mesh fingertip touch a deformable ("flex") object, and the Shadow Hand's fingertips are meshes.
- The most promising route keeps the current tools: build each string from **short rigid pieces joined by springs**, which MuJoCo Warp handles as ordinary bodies. Strong alternatives, all free, are **Newton** (rigid robot coupled to a cable solver) and **Isaac Lab** (cables, experimental).

## Ranked for the long term (for the presentation's "next steps")

From most to least recommended. Only options worth building are listed.

The main goal is **deformable-object manipulation**, so only options where the string actually deforms count.

1. **A string of short rigid pieces and springs, in MuJoCo, trained in mjlab.** Real tension, real deflection, real contact with the mesh fingertips, and it keeps the planner, calibration and RL pipeline. Standard in deformable-linear-object research. *Best way forward.*
2. **Newton (MuJoCo Warp for the robot, coupled to a VBD cable solver).** Purpose-built for robots handling cables, open source, GPU, reads our existing models. *The step up if option 1 hits limits (speed, smoothness) or for a richer string model later.*

**Not an option, only a measurement:** the *virtual string* (deflection computed from measured force) never deforms, so it does not serve the goal. Its one use is an optional hour-long check, before building option 1, that the fingers can produce the roughly 1.5–2.5 N a real string needs.

**Dropped, as a poor use of time for this project:**

- *Isaac Lab:* its cable support runs on the Newton backend anyway and is marked experimental. Porting everything to Isaac would add work without adding capability over option 2.
- *Genesis:* tensioned 1-D strings are not confirmed, and it needs a full port.
- *MuJoCo flex strings with simplified fingertips:* depends on 1-D flex contact in MuJoCo Warp, which is not confirmed, and changes the hand's contact model. Option 1 gets the same physics without either risk. Worth a look only if MuJoCo Warp adds mesh or 1-D flex contact.
- *CPU training:* 20–50 times slower; not practical for RL.
- *Waiting for MuJoCo Warp:* not a plan. Revisit the tracker later.
- *CPU research engines (SOFA, Chrono, Drake):* accurate, but not built for RL at scale.

The full comparison and sources follow.

## Terms

| Term | Meaning |
|---|---|
| MuJoCo | The physics simulator used by the project (Google DeepMind). Runs on the CPU. |
| MuJoCo Warp | A GPU version of MuJoCo built on NVIDIA Warp. Runs thousands of copies of a scene at once, which is what makes RL training fast (run 1: about 46,000 steps/s on one A40). |
| mjlab | The RL training framework the project uses; it runs on MuJoCo Warp. |
| Mesh | A shape made of triangles. The Shadow Hand's fingertip collision shapes are meshes. |
| Flex | MuJoCo's deformable object: 1-D (rope, string), 2-D (cloth) or 3-D (soft solid). |
| Mesh-to-flex contact | The simulator detecting and resolving a mesh touching a flex. Native MuJoCo: yes. MuJoCo Warp: not yet. |
| DLO | Deformable linear object: ropes, cables, wires, threads, sutures, strings. A main branch of deformable-object manipulation research. |

## What it would add, and how to frame it

| Rigid strings (now) | Bendable strings |
|---|---|
| A note counts when a fingertip touches the string between two frets with at least 0.01 N | A note counts when the **string touches the fret**: the hand must deform the object into a target state |
| Pressing force barely matters | **Force decides the outcome**: too light buzzes, too hard bends the pitch |
| The strumming hand passes over the strings without contact | The strumming hand **brushes through strings that push back** |

Compared with typical DLO tasks (routing, knotting, shaping slack cables), a string is a special case: both ends are fixed, it is under tension, and it bends only a few millimetres. The difficulty is **force and precise contact under timing**, not shape planning. Framed that way ("manipulating tensioned, anchored deformable linear objects"), the claim is accurate and defensible.

Ways to make the deformable part stronger, in order: (1) success defined by the string's state (string meets fret); (2) bends, pushing a string sideways along a fret to raise its pitch, a goal that is a string shape; (3) strumming through bendable strings.

## The physics, in numbers

A string of tension T, length L, pressed with force F at distance a from the nut, moves down by

δ = F · a · (L − a) / (T · L)

For our ukulele (L = 381 mm), pressing near fret 2 (a ≈ 38 mm) gives δ ≈ 0.68 mm per newton at T = 50 N (a typical concert nylon string carries roughly 40–60 N; to be confirmed for the modelled string). In our model the string sits about 1.0–1.6 mm above the fret crown there, so reaching the fret takes **roughly 1.5–2.5 N**, plus a little to hold it firmly.

Today's presses are **0.06–0.46 N** per string (`experiments/hand_pose/README.md`, step 32). So the planner and the fingers would need about 5–10 times more pressing force, preferably as more force at the same depth, not a deeper target (deeper targets made fingertips roll over fret wires, step 31).

## Options

Every option below is free. Compute available: CARC A40 GPUs (used for run 1) and a local Windows machine.

| | Option | Runs with mjlab (GPU RL)? | Effort | Strength | Main risks |
|---|---|---|---|---|---|
| **A** | **String of short rigid pieces + springs** in MuJoCo: capsules in a chain, each joint with a sideways bending spring and a lengthwise spring whose rest length is set short (MuJoCo's `springref`) so the string is under tension; ends fixed at nut and saddle | **Very likely**: only rigid bodies, joints, springs and equality constraints, which MuJoCo Warp supports, and fingertip meshes touch capsules normally | Medium (days) | Keeps the whole pipeline (planner, calibration, mjlab). Mass-spring and rigid-piece string models are standard in DLO research. Easy to check against the formula above. | Many small bodies (4 strings × about 20–40 pieces) slow the simulation; contact between a fingertip and a chain of capsules may be bumpy; the support of `springref` and joint springs in MuJoCo Warp is still to be confirmed |
| **B** | **Newton** (open source, Apache-2.0; NVIDIA, Google DeepMind, Disney Research; Linux Foundation): MuJoCo Warp for the robot coupled to a dedicated cable/cloth solver (VBD) | Not mjlab, but GPU; Newton is also a backend for Isaac Lab and MuJoCo Playground | High (port the RL environment) | Built for exactly this: its examples include a MuJoCo robot coupled to a VBD cable. Reads MJCF, so the hand and ukulele models carry over. | Young project (1.0); robot-to-cable coupling and mesh-fingertip-to-cable contact need testing; mjlab environment code would have to be rewritten |
| **C** | **Isaac Lab** (open source; NVIDIA): cables through the Newton VBD backend | Not mjlab; GPU (needs an RTX-capable NVIDIA GPU; the A40 qualifies) | Very high (port everything to USD/Isaac) | Large RL ecosystem and Shadow Hand tasks. Cable ends can be pinned, which suits strings. | Its docs call cable support experimental (one cable per object, no damping settings) and treat deformables as passive; users report missing contact-force information for deformables; heavy install |
| **D** | **Genesis** (genesis-world 1.0, May 2026; open source): GPU multi-physics (FEM, MPM, PBD, IPC) coupled to rigid bodies | Not mjlab; GPU | Very high (port) | Rich deformable solvers with rigid coupling | Tensioned 1-D strings not confirmed; young; full port |
| **E** | **Flex strings + simple fingertip collision shapes**: replace the left hand's fingertip collision meshes with capsules or spheres and use MuJoCo's flex | Uncertain: MuJoCo Warp's flex is experimental, and its tracker lists geom-to-flex contact for 2-D and 3-D flex only | Medium–high | Uses MuJoCo's own deformable feature | Changes the hand's contact model; 1-D flex contact in MuJoCo Warp unconfirmed |
| **F** | **Virtual string**: strings stay rigid; deflection is computed from measured force with the formula above, and a note sounds only if it reaches the fret | Yes, today | Small (hours) | Brings in the "press hard enough" requirement at once; a useful baseline | Nothing deforms, so it is **not** deformable-object manipulation |
| **G** | **Native MuJoCo on CPU** for RL (flex or the cable plugin) | No (CPU) | Medium | Everything supported | Roughly 20–50 times slower than GPU training |
| **H** | **Wait for MuJoCo Warp** to add mesh-to-flex contact | — | None | No porting | No timeline (tracker status: not started) |

Not suited to RL at scale, but useful to check a string model's accuracy on the CPU: SOFA, Project Chrono, Drake.

## Recommended plan

1. **F, virtual string (optional, hours):** measure how much force the current hand can produce at each fret; it gives the target numbers for everything after.
2. **A in native MuJoCo:** one tensioned rigid-piece string, pressed by a fingertip-sized capsule; compare deflection against the formula; then a Shadow Hand finger.
3. **A in MuJoCo Warp:** confirm it compiles and runs (springs, equality constraints, contacts) and measure the speed with 4 strings.
4. **Full scripted player:** four strings, fret wires the strings can touch, the new note rule, recalibration with firmer pressing, the strumming hand brushing real strings.
5. **RL in mjlab** on the new strings.
6. If A fails at step 2 or 3: **B (Newton)**, because it is built for robot-plus-cable coupling and reads the existing MJCF models. C and D only if both fail.

## Related work

**Robots and simulated hands playing string instruments**

| Paper | Relevance |
|---|---|
| Luo et al., "Learning to play guitar with robotic hands", Comput. Graph. Forum 2024 | Prior work the project builds on (RL fretting, IK plucking) |
| Xu & Wang, "Synchronize Dual Hands for Physics-Based Dexterous Guitar Playing", SIGGRAPH Asia 2024 (arXiv 2409.16629) | Two simulated hands playing guitar; separately trained hands synchronised |
| Wang et al., "Phrase-Level Robotic Guqin Performance: Bimanual Motion Planning and Audio-Tactile Interaction Monitoring", 2026 (arXiv 2609.24133) | A real string-instrument robot with timing and audio/tactile monitoring |
| Zhang et al., "A Haptic Robot Finger Designed for Guqin Instrument Playing", 2026 (arXiv 2608.07002) | Argues string instruments need force control, not open-loop positions, which is exactly what bendable strings add |
| Gilday et al., "Exploiting passive behaviours for diverse musical playing using the parametric hand", Front. Robot. AI 2024 | Instrument-playing hand hardware and passive compliance |
| Debut & Antunes, "Physical synthesis of six-string guitar plucks using the Udwadia-Kalaba modal formulation", JASA 2020 | Physical guitar string model including string-fret contact; reference for a later sound model |

**Deformable linear objects (cables, ropes, strings)**

| Paper | Relevance |
|---|---|
| Gu et al., "A Survey on Robotic Manipulation of Deformable Objects", 2023 (arXiv 2312.10419) | Survey to cite for the framing |
| Sun et al., "DexDLO: Learning Goal-Conditioned Dexterous Policy for Dynamic Manipulation of Deformable Linear Objects", 2023 (arXiv 2312.15204) | A dexterous hand manipulating DLOs, close to our setting |
| Govoni et al., "Performance Analysis of a Mass-Spring-Damper Deformable Linear Object Model in Robotic Simulation Frameworks", 2025 (arXiv 2504.13659) | Evaluates exactly the kind of model option A uses |
| Süberkrüb et al., "Feel the Tension: Manipulation of Deformable Linear Objects in Environments with Fixtures using Force Information", 2023 (arXiv 2310.06424) | DLOs kept under tension, manipulated by force: the regime of a string |
| Zhang & Li, "Certifiably Safe Manipulation of Deformable Linear Objects via Joint Shape and Tension Prediction", 2025 (arXiv 2505.13889) | Tension as a modelled quantity, not only shape |
| Cao et al., "DLO-Lab: Benchmarking Deformable Linear Object Manipulations with Differentiable Physics", 2026 (arXiv 2606.04206) | Recent DLO benchmark and simulator |
| Zhu et al., "WireCraft: A Simulation Benchmark for Industrial DLO Manipulation", 2026 (arXiv 2606.18097) | Recent DLO simulation benchmark |
| Matas et al., "Sim-to-Real Reinforcement Learning for Deformable Object Manipulation", CoRL 2018 | Early RL on deformables |

**Dexterous instrument playing (context for the main project)**: RoboPianist (arXiv 2304.04150), RP1M (arXiv 2408.11048), OmniPianist / "Dexterous Robotic Piano Playing at Scale" (arXiv 2511.02504), HandelBot (arXiv 2603.12243).

## Open questions

- The real tension of the modelled string, and the string height above the fret crown at each fret.
- Whether MuJoCo Warp supports `springref` on slide joints, joint springs and equality constraints in the way option A needs (a one-hour test answers it).
- How many rigid pieces per string are needed before a fingertip feels a smooth string, and what that costs in training speed.
- Whether Newton's MuJoCo-plus-VBD coupling handles a Shadow Hand mesh fingertip pressing a cable.

## Sources

- MuJoCo Warp flex feature parity tracker (opened 2026-05-18): https://github.com/google-deepmind/mujoco_warp/issues/1362. Its collision table lists "Mesh-flex collision: mesh geom vs flex not supported", and geom-to-flex contact for sphere, capsule, box and cylinder against 2-D and 3-D flex.
- mujoco-warp on PyPI: "Flex: experimental — not all features are implemented or optimized yet"; plugin types not yet supported.
- MuJoCo XML reference, flex elements (1-D flex edge stiffness).
- Newton: https://github.com/newton-physics/newton and https://newton-physics.github.io/newton/ (solvers include MuJoCo, XPBD, VBD, Featherstone, Implicit MPM; cable examples; Apache-2.0).
- Isaac Lab deformables and cables: https://isaac-sim.github.io/IsaacLab/main/source/concepts/deformables.html. Cable support is described as experimental, ends can be pinned, there are no damping settings, and Newton deformables require the VBD solver.
- Genesis: https://github.com/Genesis-Embodied-AI/genesis-world (Genesis World 1.0, May 2026).
- Papers: arXiv identifiers in the tables above.
