# Chord technique: player advice and research, tested on our hand (2026-11-23)

The user asked for tips and tricks on holding chords and hand position, from research papers if any, otherwise from the ukulele community, tested where reasonable. Sources were found through the Firecrawl research index and web search. Advice is not taken at face value: each item below says whether it applies to our hand and setup, and what the test showed. Earlier technique notes for big fingers: [ukulele-technique.md](ukulele-technique.md).

## Research papers

There is little research on fretting technique itself. What exists is about human hand biomechanics and fingering choice:

- **Finger independence is limited by coupled tendons** (Lang and Schieber 2004, J Neurophysiol; Leijnse et al. 1992–1993, J Biomech, "The hand of the musician"): index, middle and ring fingers are mechanically coupled in humans; players choose fingerings that keep neighbouring fingers in similar positions. *Relevance:* our hand has the opposite limit: each finger moves independently, but the fingertip joint is locked to the middle joint (hand-pose log, steps 55–56).
- **Skilled chord playing is learned hand postures, slowed by interference between adjacent fingers** (Verwey 2023, Exp Brain Res). *Relevance:* supports treating each chord as a posture to reach (our calibration) and finger crowding as the main difficulty (our D, Eb failures).
- **Guitarists adapt fingering to task constraints** (Heijink and Meulenbroek 2002, J Motor Behavior); **fingering as optimization** (Bontempi et al. 2024, arXiv 2407.09052; Synchronize Dual Hands, arXiv 2409.16629: no crossed fingers, finger order follows fret order). *Used:* the finger-order check (`experiments/hand_pose/fingering_rules.py`): all our fingerings comply.

## Community advice (ukulele teachers and forums)

Sources: Live Ukulele, "Barre Chords on the Ukulele" (liveukulele.com); Ukulele Go, "Beating Ukulele Barre Chords" and "Changing Fingering for Faster Chord Changes" (ukulelego.com); Jeff Peterson, "How To Barre With Any Finger" (Ukulele Corner); r/ukulele threads on D with big fingers and barre tips.

| Advice | Applies to us? | Tested | Result |
|---|---|---|---|
| Barre with any finger; play Cm (0333) with a **ring-finger barre** (also the user's idea: the ring finger stays on A3 coming from C) | yes | `Cm_ring`, static and physics | **Closest yet, still fails.** First try: reached within 0.71 mm, but pressed with the lower segments (base segment on A), fingertip beyond the open G string, ring and little fingers bumping. With the fingertip required on the top string (C; user's correction) and the idle-finger fix: miss 1.10 mm, middle segment on E and A, **C in the crease** between middle and fingertip segments (contact-marked pictures: `chord-pictures/closest-fails/closest.md`). The fingertip cannot curl onto C on its own (its joint moves with the middle joint), so it lands on the open G or misses C |
| Play Cm with **three fingertips** (middle C3, ring E3, little A3) instead of a barre | yes | `Cm_3f`, static | fails: the little finger cannot reach A3 (21 mm short) |
| Play D as **middle G2, index C2, ring E2** ("2, 1, 3") for easier G→D→A changes | yes | `D_alt`, static | fails: index and middle fingertips collide, ring misses (17 mm) |
| Gmaj7 (0222) with **three fingertips** instead of a barre | yes | `Gmaj7_3f`, static | fails, as D_alt |
| **Roll the barre finger slightly onto its thumb side** (fret with the bony edge) | yes | already inside our allowed orientation (palm side within about 41° of straight down) | no change needed |
| Barre **close to the higher fret wire** ("2/3 up"), string on the fleshy pad, not in a crease | yes | same idea as our 6 mm nut-side margin (step 39) and the barre planner's in-fret target | no change |
| **Thumb pressing behind the neck** for leverage | no | our forearm is mounted rigidly, so the thumb supplies no counter-force | not applicable |
| Elbow and wrist in a smooth line, no sharp angles | partly | our wrist tilt is searched per chord | no change |
| Barre-free alternatives or a capo | yes | capo is a later milestone | later |

**Why the barre-free shapes fail on our hand:** players' fingers arch over the fretboard from above and can cross over each other's strings; ours reach around the neck from beneath (the human-like grip), so a finger cannot pass over another, and three fingertips on one fret crowd (the same reason D fails).

## Idle little finger (Gmaj7)

Gmaj7's index barre lies flat on the real hand at the edge of its placement range; only the idle little finger fails (on the neck, strings, and against its own base bone). Two bugs in choosing idle-finger shapes were found and fixed under the option `idle_space.IDLE_WIDE` (`--idle-wide`): the little finger's cupping joint (LFJ5) was never varied, and shapes were scored from the rest pose, where the little finger already touches its base bone, so every shape tied (the same tie the thumb chooser had, step 45). With both fixed, a cupped little finger (23–45°) clears everything at the press. The little finger still brushed the strings on the way in, so idle fingers now take their shape before the hand travels (`idle_space.IDLE_FIRST`, like the thumb's own clear shape; user's idea), and a third bug was fixed (the chooser counted the knuckle against its own base bone, a pair physics never collides). **Gmaj7 then passes the static check** and in physics has **no unwanted contact**, but is still not accepted: the index fingertip presses E, its middle segment presses A (with soft pad A), and **C is never pressed**. The fingertip end of the barre lifts because the fingertip and middle joints share one weak tendon actuator (half the knuckle's stiffness), which gives way when the strings push back (hand-pose log, step 58). A softer pad helps A but cannot fix this.

## Soft fingertip pad (user's idea, 2026-11-23)

A softer fingertip collision shape (pad A: sinks 0.4–0.7 mm instead of 0.05 mm, `experiments/hand_pose/soft_pad.py`) is closer to a human fingertip and to a robot hand with soft tactile tips, and could help anyone fretting with a rigid robot hand. Tested first on Gmaj7, Cm_ring, three barre chords and four open chords: no open chord lost, Gmaj7 gains the A string, no chord newly accepted. Then run on every chord before the freeze: the same 28 chords pass as with hard fingertips, so the table is frozen with pad A (hand-pose log, step 59; [../chords/chord-table.md](../chords/chord-table.md)).
