# Risks and trade-offs of the main choices

One entry per major design choice: what we chose and why, what it gains, what it costs, how it affects the RL work, and which side weighs more. The entries were written as the choices were made (mostly 2026-11-21 to 11-23); the dated log at the bottom records what changed since.

Where things stand now (2026-11-30): the RL task has moved to the human-like grip and the frozen 26-chord table, with scripted arm placement ([rl-fretting.md](rl-fretting.md)). Entries that say a choice is "not in the RL scene yet" describe the state before that move.

## Summary

"Heavier side" is our judgement at the time each entry was written, with about twelve days left before the demo.

| # | Choice | Main reward | Main risk | Heavier side |
|---|---|---|---|---|
| 1 | Human-like grip | A realistic, harder contact problem; the demo's look; most of the manipulation findings so far | Not in the RL scene; adopting it means a new scene, table and replay check | **Reward** (for findings and demo), if RL adoption is decided soon |
| 2 | Real gravity, upright | Physically honest scene; the policy must hold poses against gravity, as a real hand does | Old policies do not transfer | **Reward**: small cost, done once with the table freeze |
| 3 | Forearm slide and wrist tilt | Feasibility of low-fret and fret-4 chords; an arm–hand coordination result | Not in the RL actions; a Shadow Hand alone has no slide | **Balanced**: reward only if RL gets a plan for it; otherwise use the 15 no-slide chords |
| 4 | Idle fingers make room; thumb moves | Feasible chords in a crowded grip | A scripted advantage the policy does not get | **Reward**: report it as part of the reference |
| 5 | Placement margins (3 mm, 6 mm nut side) | Dm fixed; a general finding on contact margins | Tuned to this hand and contact model | **Reward** |
| 6 | Strict contact rule; palm exception | Strict: credible, comparable results. Exception: Fm | Exception can hide real jams (Eb 22.9 N); changing rules moves goalposts | **Strict rule heavier on reward**; the exception's risk outweighs its gain |
| 7 | Rigid strings, light pressing | Possible today; same simulator for RL | No claim about real strings | **Risk** for real-world claims only; acceptable if stated |
| 8 | More chords | Richer held-out split (fixes the two-change weakness); song coverage | 40–60x less practice per change; harder chords; selection bias | **Risk heavier** unless the RL set is a subset (for example 10–15 chords) |
| 9 | Fret 4 in the goal | Em, Fmaj7, E, C#m and their songs | Retrain from scratch | **Reward**, if done at the single freeze |
| 10 | Barre chords | Whole-hand contact, rare in dexterous RL; four songs need them | RL cannot score them yet; time; most still fail | **Risk heavier** for this demo; reward for future work |
| 11 | Fixed fingerings | Exact, interpretable targets; physics-checked | They shape RL's reward | **Reward** |
| 12 | Songs as evaluation | Long-horizon held-out tests; the demo's appeal | Six of seven need unfinished chords | **Balanced**: reward if limited to frozen chords |
| 13 | In-memory code; reuse of calibrations | Fast experiments without touching the project | Drift; mixed settings in one table | **Reward** for now; risk grows at adoption |
| 14 | Schedule | | Chord work crowds out RL results | **Risk heavier**: freeze the chord list soon |

## 1. Human-like grip (palm up under the neck, ukulele upright)

**Chosen because** it is how a person plays, it is the look the demo needs, and it makes a harder and more realistic contact problem than a hand hanging over a flat fretboard.

**Costs and risks**

- Reach is harder: most chord failures since then (D, Eb, E, the barre chords) come from fingers crowding each other in this grip, not from targets being out of reach.
- The pose (yaw -8°, pitch -4.5°, roll 14°) was found by a search on four chords and then kept. Later chords partly fail because of a pose tuned for the first four.

**RL impact.** The RL scene places the forearm from the chord table and uses the original orientation. Adopting the grip means a new chord table, a new scene orientation, and re-running the check that replays the scripted planner through the RL action interface (100% on the old setup). RL Run 1 and Run 2 results are for the old grip and stay valid only for it.

**Results impact.** Results already recorded under the old grip (scripted 10/10 changes, RL Run 1) cannot be pooled with human-like grip results. Report them as two setups.

**Rewards.** Most manipulation findings so far (crowding, contact allocation, approach collisions, arm help) come from this grip. It is what the demo shows, and it is the harder, more realistic problem to report.

**Heavier side.** Reward, as long as the RL plan for it (section 3) is decided soon; if RL stays on the old grip, the demo shows one setup and the RL numbers another, and that must be said.

## 2. Real gravity with the ukulele upright

**Chosen because** gravity should point down in the scene people see; with the first upright scene gravity pointed into the back of the ukulele.

**Costs and risks.** The fingers and wrist hold more weight in new directions. The scripted planner adds the gravity torque to its commands (feedforward from `qfrc_bias`), so it is unaffected. A learned policy is not: it outputs joint position targets and has to learn the offsets that hold a pose against gravity.

**RL impact.** The RL scene's gravity direction has to match the scene the chord table was calibrated in. A policy trained with one gravity direction is not expected to work with the other.

**Results impact.** Calibrations from before the change (`holds-human-4`, `holds-human-10`) were redone with real gravity. The demo clip (`render_demo.py`, `holds-human-4`) still uses the old direction; re-render before it is shown as final.

**Rewards.** The scene is physically honest: gravity points down where viewers expect it, and a learned policy has to hold poses against it, as a real hand does.

**Heavier side.** Reward: the cost is one recalibration (done) and matching the RL scene at the table freeze.

## 3. Forearm slide and wrist tilt per chord

**Chosen because** low-fret chords (Dm, Fm, F#m, Amaj7) and later a capo need the hand to move along the neck, as a player's arm does.

**Costs and risks**

- A Shadow Hand has no slide joint; on a real robot it stands for the arm. The claim becomes "hand plus a one-axis arm", not "hand alone".
- Between two chords the forearm may now have to move, which makes some chord changes longer and adds a way to collide.

**RL impact: the largest open design question.** The policy controls only the 12 finger actuators; the wrist and the forearm hold fixed commands. Three options:

1. **Add slide and wrist to the policy's actions.** The policy must learn arm and hand coordination: harder, and a more interesting manipulation result.
2. **Script them per target chord.** The policy controls fingers only, while the slide and wrist move on their own at each change. Simpler, but the policy has to cope with a moving base it does not control.
3. **One fixed forearm pose, keep only chords that need no slide or tilt.** In the current setting 15 chords pass with no slide and no tilt (C, Am, F, G, A, A7, C7, Gm, Em7, Cmaj7, D7, Csus4, Gsus2, Caug, Em). No action-space change; smaller chord set.

**Results impact.** Every accepted chord records its slide and tilt. Results with option 3 would only use chords whose recorded slide and tilt are zero.

**Rewards.** Makes low-fret and fret-4 chords feasible; option 1 below would give an arm–hand coordination result, a strong manipulation finding.

**Heavier side.** Balanced. Reward only if RL gets a plan for these joints; if not, option 3 (15 chords that need no slide or tilt) keeps most of the value at no risk.

## 4. Idle fingers make room; the thumb moves when needed

**Chosen because** in this grip the planner's single rest pose for unused fingers put them right beside the pressing ones.

**Costs and risks.** A hand-made rule chosen per chord. The thumb option changes nothing for the 27 open chords and helps barre chords only at the press, not on the way in.

**RL impact.** The policy controls the idle fingers itself (they are among its 12 actuators), so it must discover this behaviour; the thumb holds a fixed command in RL, so a thumb that moves per chord needs per-chord thumb targets in the table. The scripted reference has an advantage the policy does not get for free; report it as part of the reference.

**Rewards.** Many chords become feasible in the crowded grip; the rule is a clear finding (crowding is the main failure).

**Heavier side.** Reward, if reported as part of the scripted reference and not hidden.

## 5. Where fingertips aim (3 mm margin, 6 mm at the nut side of a shared fret)

**Chosen because** fingers settle and roll under load; with equal 3 mm margins the finger at the nut side of a shared fret rolled onto the wire (Dm) or the nut (Fm). With 6 mm at the nut side Dm passed for the first time.

**Costs and risks**

- Tuned to this hand model, this pad marker (moved 3 mm in step 7), and this contact model. A different hand, fingertip shape or softer contact would need re-tuning.
- One setting rarely helps everything: 5 mm helped Dm but cost E7 room; a 20 mm hover helped nothing and broke three chords. Every placement change needs every chord re-checked with physics (done each time so far).
- D got worse with 6 mm (three fingers on fret 2 have less room).

**RL impact.** The chord table's fingertip targets come from these placements, so they set the RL reach rewards. The RL "correct contact" rule does not depend on them: any press inside the fret counts.

**Results impact.** The 18/23 and 20/23 results were made with different margins (3 mm vs 6 mm at the nut side). Compare chord-by-chord only within one setting.

**Rewards.** Dm passed for the first time; a general finding about placing contacts away from boundaries, on the side they drift toward.

**Heavier side.** Reward: each change was re-checked on every chord with physics.

## 6. The contact rule: strict, with an optional palm exception

**Strict rule (in use).** A chord passes only if every target note is pressed (at least 0.01 N, inside its fret) for 95% of the hold and nothing else touches: no other string, no wrong fret, no finger against another finger or the palm. An assigned fingertip may touch the fretboard inside its own fret (adopted 2026-11-09). Thresholds are marked provisional in every calibration file.

**Palm exception (tested, off by default).** A finger's base segment may touch the palm. Reason at first: in Fm and Eb this contact is only 0.02–0.08 mm deep, on the palm's box-shaped collision shape, and the visible hand does not overlap (hand-pose log, step 44). Measured force changes the picture (step 47): Fm's index base presses the palm with a steady 0.22 N, more than its string presses; Eb's ring base with 22.9 N, a real jam. With the exception Fm passes (24 of 27); without a force limit the exception would also have hidden Eb's jam.

**Risks**

- **The rule is the definition of success.** Loosening it after seeing results moves the goalposts. The exception must be decided before any held-out evaluation and applied the same way to the scripted player, RL training, RL evaluation and every song.
- **The exception can hide a real jam** (Eb: 22.9 N). If kept, it needs a force limit, and every exempted contact is printed with its force. Alternatives that keep the strict rule: make the planner avoid the palm when choosing the slide and wrist tilt, or fit the palm's collision shape to the visible hand (a model change that affects every chord and the RL scene).
- A strict rule rejects chords a human could play; a loose rule accepts poses a real robot might not hold.

**RL impact.** RL computes unwanted contact as all hand contact force minus permitted contact. Whether its hand sensor sees finger-to-palm contact has to be checked; whatever the scripted rule is, RL must match it, or RL and scripted results are judged by different rules.

**Results impact.** Record per chord whether it passed strictly or only with the exception.

**Rewards.** Strict rule: results others can trust and compare. Palm exception: one more chord (Fm).

**Heavier side.** The strict rule is heavier on reward. The exception's gain (one chord) is smaller than its risk (it can hide jams like Eb's 22.9 N, and it moves the goalposts).

**How close is the strict rule to reality? (reviewed 2026-11-23)** What decides whether a real ukulele chord sounds right, rule by rule:

| Part of our rule | Real instrument | Ours vs real |
|---|---|---|
| Target string pressed inside the right fret | the note needs the string held against the fret wire, between the two wires | matches |
| At least 0.01 N | a clean note on a nylon string needs roughly 1–3 N; less buzzes or does not sound | far more lenient (rigid strings; force only matters once there is a sound model) |
| No finger on an open string | anything touching a ringing string mutes it | matches |
| No contact with a string another finger presses higher up | a string sounds the highest fret pressed; touching it on the nut side of that press is harmless | **stricter** (allowed only for barre fingers today) |
| No finger-on-finger or finger-on-palm contact | irrelevant to sound; players' fingers touch each other all the time | **stricter**; it matters only if it stops a note, which the note test already catches |
| Thumb touching nothing | players rest the thumb on the back of the neck | **stricter** |
| No brushing on the way in | brushing while changing chords is normal; only what touches at the strum matters | **stricter** |
| 95% of a 60 s hold | a note must last its duration at the strum | stricter than needed, a sound robustness margin |

So the rule is stricter than reality on contacts that do not change the sound, and far more lenient on force. A sound rule would be closer to reality: per string, the pitch it would sound at each strum (the highest fret pressed with enough force, muted if anything touches it between that fret and the bridge), compared with the chord. It would mostly pass chords now failing only on harmless contacts (approach brushing; palm or finger contacts that do not stop a note) and would not rescue chords with a wrong or missing note (D, Eb, the barre chords). Proposed: keep the strict rule as the pass/fail used for the table and RL (conservative, already used for every result), and report a sound-rule score alongside it; decide together before changing any verdict.

**Redesigned (2026-11-29):** one success rule, the sound rule, and three measures reported beside it instead of a second pass/fail: contact cleanliness (share of the hold and of the way in with unwanted contact, and its peak force; what the strict rule checked, now as numbers), force margin (weakest press against 1 N), and the ready margin for chord changes. The strict rule stays as calibration's acceptance, which decides which trial is kept. All 28 frozen chords sound right and are clean; their weakest presses are 2–15% of 1 N.

**Decided (2026-11-23): the sound rule is the main score, the strict rule the second score.** Built as `experiments/hand_pose/sound_rule.py` and run on every calibration (60 s hold replayed from the saved scene). Per string: the highest fret pressed with at least 0.01 N in total (summed over contact points, as the strict rule sums a string's force), muted by any touch of at least 1 mN between that fret and the bridge. It passed exactly the chords expected: those failing the strict rule only on harmless contacts (E and Fm in runs without finger spreading); D, Eb and the 13 failing barre chords still fail (a string rings open or at the wrong fret). No chord passes the strict rule and fails the sound rule. *Risk:* the sound rule is more lenient, so a policy trained or judged on it may learn to lean on the palm or brush strings on the way in; the strict score stays reported next to it, and the RL reward can keep the strict terms. *Found while building it:* a first version judged each contact point alone; a soft pad splits one press into several points under 0.01 N each, so it called a pressed string open and muted (barre Dsus2). Fixed by summing per fret.

## 7. Rigid strings and light pressing

**Chosen because** bendable strings are not possible in MuJoCo Warp (used for RL) and were moved to future work.

**Risks.** Pressing forces today are 0.06–0.47 N per string; a real nylon string needs about 1.5–2.5 N near fret 2 to reach the fret. "The note sounds" means "the fingertip touches the string inside the fret with at least 0.01 N", not "a real string would ring". Buzzing and muting are not modelled. Any claim about real-world playing has to say this.

**RL impact.** None now. If the 0.01 N threshold were raised toward real forces, both the scripted results and RL rewards would change.

**Rewards.** Works today, in the same simulator RL uses; sets up the bendable-string future work.

**Heavier side.** Risk heavier only for real-world claims; acceptable if the limitation is stated plainly.

## 8. More chords (4 → 23 → 27, barre next)

**Chosen because** four chords give only two held-out chord changes (a known weakness), and the songs need more.

**Risks**

- **Training budget.** Directed chord changes grow with the square of the chord count: 4 chords give 12, 23 give 506, 27 give 702. Per change, RL gets 40–60 times less practice for the same compute.
- **Harder chords.** RL Run 1 failed exactly on G, the only chord with two fingers on one fret. Many new chords share a fret; expect more RL failures until the G problem is solved (Run 2 results are still TODO).
- **Selection bias.** Only chords the scripted planner can do enter the list. The benchmark then cannot show RL doing something the planner cannot. An optional "stretch set" of planner-failed chords (D, E, Fm, Eb) given to RL would test exactly that.
- **Held-out design gets better:** many structurally matched changes become possible, fixing the two-change weakness.

**Results impact.** The held-out groups must be chosen before any new chord change is run (decided 2026-11-21). The old benchmark (108 tasks) and a new one are different benchmarks; report them separately.

**Rewards.** A richer held-out split with many structurally matched pairs, fixing the known two-change weakness; songs become possible.

**Heavier side.** Risk heavier for RL if all chords go into training at once. Lighter if the RL set is a chosen subset (for example 10–15 chords with a good mix of structures) and the rest are scripted or stretch.

## 9. Fret 4 in the goal input

**Risk.** `MAX_FRET` 3 → 4 changes the goal from 16 to 20 numbers. Run 1 and Run 2 checkpoints cannot be reused; both need retraining. Do it once, at the chord-list freeze ("single table freeze").

**Rewards.** Em, Fmaj7, E and C#m enter the list, and with them several songs.

**Heavier side.** Reward, if done once at the table freeze (retraining is needed anyway).

## 10. Barre chords

**Risks**

- RL's contact rule handles one string per finger and counts only fingertip contact. A barre needs several strings per finger and contact by the finger's middle and base segments; without changing `strum/rl/mdp.py` and its contact sensors, RL would count a barre as unwanted contact.
- Time: the roadmap time box was about two days. Today one barre chord (Bbm) of twelve passes the static check; most of the rest fail on the way in (the flat finger sweeps across strings) or on the finger base against the palm.
- Six of the seven songs need at least one barre chord or another chord that does not pass yet (section 12).
- **Barre chords need their own hand placement (found 2026-11-21, hand-pose log step 48).** Pressing with the palm side of the finger (our requirement; the earlier "passes" used the side or back) is out of reach from the grip used for open chords. Moving the forearm 10–30 mm across the neck and behind the fretboard makes Gmaj7 and barre D reachable. That means two more arm translations for barre chords: on a real robot, more arm motion between chords; in RL, either more actions (arm and hand coordination: harder, and a stronger result) or a scripted hand placement per chord.

- **Scene leftovers (found 2026-11-22).** The first barre physics run failed all 14 chords because the new lift slide pushed the wrist further behind the neck, into the flat calibration scene's floor plane (a wall behind the ukulele once upright; it holds nothing up, since hands and ukulele are fixed in space), which the static check ignored. Fixed by lowering the floor in the barre seed and judging floor contact statically. Two hours of compute were lost; the general risk is that each new degree of freedom reaches parts of the scene nobody checked.

**Rewards.** Pressing with finger segments is whole-hand contact, rarely studied in dexterous RL; Death Bed, Viva la Vida, Hey, Soul Sister and Can't Help Falling in Love need barre chords.

- **Closed (2026-11-23): this hand cannot play most barre chords.** A controlled static test (hand-pose log, step 55) changed only the fingertip joint's freedom: real hand 1 of 14 barre chords, fingertip joint free to bend back on its own 6 of 14, using 16–30° of backward bend. The Shadow Hand's fingertip joint cannot bend backward and always equals the middle joint. Barre chords are dropped from the demo and the RL chord list; barre Dsus2 (two strings, fingertip segment) remains. A second limit (2026-11-23, step 58): even where the plan lays the finger flat (Gmaj7), the fingertip joints are driven by one weak tendon actuator (half the knuckle's stiffness), so under load the fingertip end lifts; soft pads do not change this.

**Heavier side.** Risk heavier for this demo: most still fail and RL cannot score them yet. Strong as future work, or for one or two barre chords that pass.

## 11. Fixed fingerings chosen by us

**Risk.** The RL policy is "never told which finger goes where" in its observations, but its reward checks the chord table's finger-to-string assignment. So our fingering choice decides what RL is rewarded for. A fingering that is awkward for this hand (Fm with the ring finger was worse than with the little finger; Fmaj7 only passed with the little finger) makes the RL task harder for reasons that are ours, not the policy's.

**Mitigation.** Fingerings are checked with physics before they enter the table, and each is recorded with the reason it was chosen.

**Rewards.** Exact, interpretable targets, each checked with physics; the finding that finger choice decides feasibility.

**Heavier side.** Reward.

## 12. Songs (evaluation only)

**Risks**

- **Songs depend on chords that do not pass yet.** Fly Me to the Moon (Dm7 not built yet, Fm, E), Death Bed (Gmaj7, Cm), Hey, Soul Sister (E, B), Stand By Me (D, E), Viva la Vida (D, Bm), Can't Help Falling in Love (B7, Dm7). Only Riptide passes today. Fallbacks are chord substitutions (for example Em7 for Em), which cost musical accuracy, or dropping a song.
- No capo yet: Riptide and Viva la Vida sound a semitone below the recordings, which matters for singing.
- Publishing a vocal version of a song under copyright is a cover; check before posting.
- The strumming hand is scripted, so songs test the fretting hand and timing, not two learned hands.

**RL impact.** None on training. Songs are long-horizon held-out tests.

**Rewards.** Long-horizon held-out tests and the demo's appeal; our voice version shows the timing is real.

**Heavier side.** Balanced: reward if songs use only frozen chords, risk if they wait on unfinished ones.

## 13. Experiment code in memory; reusing earlier calibrations

**Risks**

- The experiment patches project functions in memory. Each patch checks that the code it replaces is unchanged and stops with an error if not; still, the experiment and `strum/` can drift apart, and adopting the experiment means porting each patch.
- Calibration runs reuse chords accepted in an earlier run (`--resume-from`). This is valid only when the new settings would not change those chords: true for the thumb option (no effect on open chords, checked) and for the palm exception (looser, so a strict pass stays a pass). Not true for placement changes; the 6 mm margin was therefore run on all 23 chords from scratch. The final table may mix chords accepted strictly and with the exception; record which.

**Rewards.** Fast iteration without touching the project; every patch checks it still applies.

**Heavier side.** Reward now; the risk grows when porting to `strum/`.

## 14. Schedule (most important)

The project is judged on robot manipulation results, and the core RL results are still open: Run 2 (the fix for G) has no results yet, there is no timing (deadline) in the RL task, H1 is not started, and no held-out evaluation exists. The chord, barre and song work all happen before RL retraining on a new table. Twelve days remain.

**Decided 2026-11-22:** chord list freezes on November 24.

**Recommendation (made 2026-11-21):** time-box the chord list (for example: freeze by November 24 with whatever passes), build the single chord table once, and spend the remaining days on RL training and the held-out evaluation. Chords that do not pass by the freeze go to future work or the stretch set; songs use only frozen chords. To be decided together.

**Heavier side.** Risk heavier: freeze the chord list soon.

## Log

- 2026-11-21: document created, covering choices up to the palm-exception test.
- 2026-11-21: palm exception measured: Fm 0.22 N, Eb 22.9 N against the palm; entry 6 updated.
- 2026-11-21: rewards and the heavier side added to every entry .
- 2026-11-22: freeze date set (November 24); barre hand placement approved (adds two forearm slides for barre chords: entries 3 and 10); Fm sequence approved (entry 6).
- 2026-11-22: first barre physics run void (wrist in the floor plane); floor lowered in the barre seed, static check judges floor contact (entry 10).
- 2026-11-23: barre physics with the floor out of reach: barre Dsus2 passes, 13 fail; in every failure the barre finger presses at most one of its strings (entry 10). Floor removed from all physics scenes; RL ground plane checked, 99 mm clear.
- 2026-11-23: barre chords closed: the hand lacks a fingertip joint that bends backward on its own (controlled test, 1 vs 6 of 14); demo uses song parts without barre chords (entry 10). Published work collected in [research/published-work.md](research/published-work.md).
- 2026-11-23: strict rule compared with what makes a real chord sound (entry 6): stricter on harmless contacts, far more lenient on force; a sound-rule score proposed alongside.
- 2026-11-23: Gmaj7 clean of unwanted contact after idle-finger fixes, but its fingertip end lifts under load (weak coupled fingertip actuation); soft pads tested (pad A safe for open chords, no barre accepted).
- 2026-11-23: sound rule adopted as the main score, strict rule second (entry 6). Chord table frozen with soft fingertip pad A: 28 chords, the same as with hard fingertips. *Risk:* every later result (chord changes, RL, songs) must use the same pad, or the table no longer applies; the RL scene does not have it yet.
- 2026-11-29: measures redesigned (entry 6). Stiffer arm motors need the chords calibrated again (holds depend on the arm's compliance). The 60 s hold never caught a trial the 10 s screen passed (285 trials): 10 s for new runs. Contact strumming built as an experiment: pluck forces 1–12 N and real mutes, notes 96–100%.
- 2026-11-29 (later): all demo songs recorded. Changes without an arm move: 75/75 on cue; with one: 23/112 at default settings, so the arm placement move is the main difficulty for the scripted player (and the test factor to report for RL). Fly Me to the Moon (177 ms per arm-moving change) is the open case.
- 2026-11-30: Fly Me to the Moon recalibrated with a x10 stiffer arm: 41/69 changes on cue (was 24), notes 98.2%; x30 is worse. The remaining late changes are finger-limited (Dm7→G7 about 300 ms against 177). RL: three seeds trained; the evaluation now scores the sound rule and ready time, but those sensors have not run on CARC yet, so the first evaluation with them is also their test.
