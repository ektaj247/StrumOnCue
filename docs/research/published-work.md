# Published work relevant to StrumOnCue (2026-11-23)

What other groups did for robot hands playing string instruments, the closest RL work on musical dexterity, and work on fingertips that bend backward or are soft. For each: what they did, what is useful to us, and whether it can be used **now** or **later**. Found through the Firecrawl research index (arXiv, PubMed Central) and a web search; the first three were read in the relevant passages, the rest from abstracts.

## 1. Synchronize Dual Hands for Physics-Based Dexterous Guitar Playing (arXiv 2409.16629, 2024)

Two simulated hands (a 27-joint hand from the Modular Prosthetic Limb model, with a free 6-joint wrist) play a guitar in IsaacGym; one RL policy per hand, then a learned "synchronizer" couples them.

- **Strings are not simulated.** A string counts as pressed when any finger part is within 6 mm of it (about a finger radius). Our rule is much stricter: real contact in MuJoCo, at least 0.01 N on the right string inside the right fret, held 95% of the time, and nothing else touching. *Use now:* say this in the report; it is a fair difference to claim.
- **Barre rule.** Each finger is three cylinders; the base and middle segments may press a string only when they lie within **5°** of parallel to the fretboard. Our barre planner allows the palm side to point up to about 41° from straight down (`barre.PALM_DOWN_TOL`). *Use now:* add a "lies flat within a few degrees" test for barre segments to the static check; it would have flagged the tilted barre D plan (hand-pose log, step 54).
- **Finger order.** Fingers may not cross each other, each finger presses on at most one fret, and the finger order follows the fret order. *Use now* as a sanity check on our fingerings; *later* as the rule for choosing fingerings automatically.
- **Reward.** One term per string: pressed strings get a distance-based reward (`0.8 exp(-1000 d²) + 0.2 exp(-30 d²)`); open strings get `min((d / 7 mm)², 1)`, which rewards keeping every finger at least a finger-radius away; plus a bonus when all strings are right and a small energy term on wrist and finger speeds. *Use now / at RL adoption:* the open-string clearance term matches our "unwanted contact" rule and could replace a flat penalty.
- **Goals and training data.** The goal is the next five chords with their remaining durations, like a tab. Training chords are shifted up and down the neck with the shape unchanged, and tempos varied by ±20 BPM. *Later:* five-chord look-ahead for songs; neck shifting matters once there is a capo; tempo variation for song evaluation.
- **Their limitations** (their words): no string physics, rigid hands, heuristic press detection, and the hand does not keep a chord shape unless the chord is given explicitly.

## 2. Learning to Play Guitar with Robotic Hands (Luo et al., Computer Graphics Forum 2024)

RL guitar playing with robot hands without motion capture. Fingerings come from a **brute-force search** tuned to human habits; most pieces reach a listener-judged recall above 0.7. *Later:* a brute-force fingering search (try every assignment of fingers to notes, score by span and finger order) would replace our hand-picked fingerings for new chords. Only the project page was read; details of their contact model are not known.

## 3. Biomimetic Dexterous Hand Control for Robotic Piano Playing Using a Two-Stage RL Curriculum (Biomimetics, 2026)

The closest in tools: a robot hand trained in **mjlab** (parallel MuJoCo), the stack our RL uses, then played on a real piano (UR5 arm plus a dexterous hand). Builds on RoboPianist.

- **Fingering in the goal and the reward.** The policy sees which finger should press which key, and a reward pulls each assigned finger to its key (success within 1 cm). *Use now (RL):* our policy gets the target frets; giving it the finger-to-string assignment explicitly, with a per-finger reward, is a small change.
- **Two-stage curriculum.** Stage 1 trains with weak smoothness penalties so the policy first finds the notes; stage 2 resumes from that checkpoint with stronger penalties on power, speed, acceleration, collisions and posture, plus a finger-speed limit (6.5 rad/s). *Use now (RL):* a cheap change to our training config; it also covers the "finger speed cap" item in the single table freeze.
- **Chord weighting.** Events with two keys weigh ×1.08 in the reward, three or more ×1.15, for more stable learning of chords. *Use now (RL).*
- **Posture terms.** A penalty for pressing with an over-extended finger and a small pull toward a relaxed hand pose. *Consider* for human-like poses.
- **Real-world result.** Policy trajectories replayed open-loop on hardware gave key F1 0.95, 0.91 and 0.83 on three excerpts. *Later:* a reference point if sim-to-real is ever discussed.

## 4. RoboPianist and what followed (2023–2026)

RoboPianist (arXiv 2304.04150) set up piano playing as an RL benchmark with Shadow Hands in MuJoCo, fingering from annotations and note-level F1. Followed by learning from internet video (PianoMime, 2407.18178), diffusion policies (PANDORA, 2503.14545), training at scale (OmniPianist, 2511.02504), adversarial regularization toward human-like postures (2606.23848), real-robot adaptation (HandelBot, 2603.12243) and musical dynamics (CANTABILE, 2609.18213). *Use now:* the report's related work, and our benchmark design (held-out songs, onset F1) follows the same conventions. *Later:* posture regularization if the learned fretting poses look unnatural.

## 5. Exploiting passive behaviours for diverse musical playing using the parametric hand (Frontiers in Robotics and AI, 2024)

A tendon-driven hand with springs in the tendons plays piano chords and strums a guitar with two motors; playing works across a 50–80% range of motor input because the fingers are compliant. Their finger stiffness is 0.03–0.1 N/mm; a human finger is 0.3–3 N/mm (Hajian and Howe, 1997). *Later:* for pressing force and sound ("firmer pressing" open item), human finger stiffness is the reference; compliance is a route to robustness without precise control.

## 6. Fingertips that bend backward, or are soft

- **ARISTO Hand** (arXiv 2605.30508, 2026): a robot hand built with *active* backward bending of the fingertip joint, because standard humanlike robot hands cannot do it and it is needed for edge contacts with thin objects. This is the hardware answer to our barre problem (the Shadow Hand's fingertip and middle joints bend 0–90° only, and are coupled). *Use now:* evidence for the report's conclusion that full barres need a fingertip that bends backward. *Later:* a hand model with this joint, if barres return.
- **PLATO Hand** (arXiv 2602.05156, 2026): fingertip with a rigid nail, embedded bone and a soft pad, shaping how contact starts and spreads. **Distributed compliance** (arXiv 2404.05262, 2024) and **soft-fingertip contact stiffness** (PMC10526553, 2023): soft pads let a contact spread instead of resting on one point. *Could try now in simulation:* a softer fingertip contact (MuJoCo's contact softness settings on the finger pads) lets a slightly tilted finger touch several strings, as a real pad does. It changes the contact model for every chord, so it needs the full set re-verified and is the user's decision.

## 7. Older guitar fingering work (cited in paper 1; not read here)

Heijink and Meulenbroek (2002) on how guitarists choose fingerings under hand constraints; Radisavljevic and Driessen (2004), fingering learned from examples by path differences; Wortman and Smith (2021), chord fingering by combinatorial search. *Later:* starting points for automatic fingering.

## Status (2026-11-23)

- **Adopted:** finger-order check of our fingerings (`experiments/hand_pose/fingering_rules.py`, from 1): all 43 fingerings follow the rules. Flatness of barre fingers (from 1): covered by the static check's unevenness rule (`check_hand_pose.UNEVEN_M`, 1 mm), which tests the result (equal press on every string) rather than an angle. Report: related work, contact-rule comparison and the ukulele framing option (`docs/final_report.md`, sections 2.4 and 3). Barre conclusion supported by 6 (ARISTO).
- **Documented for RL time:** `docs/final_report.md` section 7.7 (finger assignment in the observation, two-stage curriculum, chord weighting, open-string clearance term, look-ahead, tempo variation).
- **Later:** automatic fingering (2, 7); soft fingertip pads and a hand with a backward-bending fingertip (5, 6), see the hand-pose log.

## Summary: what to do with it

| When | What | Source |
|---|---|---|
| Now (static check) | Barre segments must lie within a few degrees of flat; flag tilted plans | 1 |
| Now (fingerings) | Check: no crossed fingers, finger order follows fret order, one fret per finger | 1 |
| Now (report) | Our contact rule is physical and strict; the closest guitar work counts any finger within 6 mm as a press | 1 |
| Now (report) | The barre limit is the hand's missing backward fingertip bend; hardware groups add it on purpose | 6 |
| At RL adoption | Finger-to-string assignment in the goal and a per-finger reward; two-stage curriculum with a finger-speed limit; chord weighting; open-string clearance term | 1, 3 |
| Later | Five-chord look-ahead for songs; tempo variation; neck shifting with a capo | 1 |
| Later | Automatic fingering by brute-force search | 2, 7 |
| Later (user's decision) | Softer fingertip contact in simulation; a hand model with backward-bending fingertips | 5, 6 |
