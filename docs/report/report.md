# Learning to Play Ukulele with Robot Hands

Ekta Jichkar and Jithin Rajan. CSCI 645, Fall 2026.

*Draft. RL scores are shares of rollouts under the sound rule unless named, mean ± spread over three seeds. Figures are in `figures/`.*

## Abstract

Playing a chord on a string instrument is a contact-rich manipulation problem with a deadline: several fingertips must each press one string inside one fret, nothing else may touch a string that should ring, and the chord must be in place before the other hand strums. We build a MuJoCo testbed in which two simulated Shadow Hands play a ukulele, with every note judged from physical contact rather than from distance to a target. A scripted player, using inverse kinematics and per-chord calibration, holds 28 chords in a human-like grip and plays five songs with both hands, with sound synthesized from the detected notes. Every chord change that keeps the arm in place is ready before the next strum (75 of 75); changes that move the forearm or wrist are the hard ones (23 of 112). We then ask whether skills learned in parts carry over to new combinations, at five levels: chord changes never practised, chords never practised, a change under a told deadline, strum patterns and tempos never practised, and whole songs played by two hands trained apart. New sequences of known contacts cost nothing: no policy scores worse on held-out chord changes, strum patterns or tempos than in training, and two learned hands that never trained together play four songs at song F1 0.90 to 0.99. A new set of simultaneous contacts does not carry over: chords with three pressing fingers that were never practised fail (11% and 16%), though each of their contacts appears in training chords. The bottleneck is making contact: the best purely learned fretting policy gets 74% of held-out changes, a strumming policy learned from scratch never plays a note, and a learned correction on top of a calibrated pose reaches 100% and note F1 0.998. Where the scripted player fails, the limit is the hand itself: barre chords need a fingertip joint that bends backward, which the Shadow Hand does not have.

## 1. Introduction

Robot music has mostly meant piano. On a piano, pressing a key is a single contact with a clear target, and each finger acts on its own. A string instrument asks for more. To play a chord, several fingers must land on specific strings between specific frets at the same time, press hard enough to stop the string, and avoid touching the strings that should ring open. The other hand then strums, which fixes a deadline: the chord has to be ready before the strings are struck. This is a compact version of a common manipulation problem, reaching a multi-finger contact configuration on time, and music gives exact ground truth for both parts. Which string sounds at which fret, and when, can be checked note by note.

We use the ukulele because it keeps the problem small enough to study carefully: four strings, short frets, and a few dozen common chords. Our original question was whether a learned policy can generalize to combinations of chord, rhythm and tempo it never trained on. While building the testbed we found that the more basic question was still open under real contact: which chords and songs can a dexterous robot hand actually play, and what stops the rest? This report covers both.

Our contributions are:

1. **A ukulele testbed with physical contact.** Strings are simulated objects, and a note counts only if a fingertip presses the right string inside the right fret with enough force and nothing mutes it. Prior guitar work counts a string as pressed when a finger comes within a few millimetres of it.
2. **A human-like fretting grip and a verified chord table.** With the palm under the neck, real gravity and soft fingertip pads, 28 chords pass a 60-second physics hold. We show that barre chords fail because of the hand's kinematics, using a controlled test that changes only one joint's range.
3. **Songs with both hands, measured for timing.** Five songs play with sound, and every chord change gets a ready margin: how long before the strum the new chord sounds right.
4. **A learned fretting policy with a structured held-out test.** 650 directed chord changes are split by structure into training, development and held-out sets, so each held-out change has training changes of the same kind.
5. **Compositional tests at five levels, up to whole songs with both hands learned.** Each level reports the basic skill next to the new combination, so a failure can be traced to one or the other.

## 2. Related work

**Robot piano.** RoboPianist [1] trains two simulated Shadow Hands in MuJoCo to play piano with reinforcement learning. Follow-up work learns from human videos [2], scales to large song datasets [3, 4], adds loudness [5], uses diffusion policies [6] and transfers to hardware [7]. A recent two-stage curriculum trains a robot hand in mjlab and gives the policy an explicit finger-to-key assignment [19]. None of these test held-out combinations of the factors they vary.

**Robot guitar.** Luo et al. [8] learn guitar fretting with RL and script the plucking hand; Xu and Wang [9] synchronize separately trained hands. In both, strings are not simulated as contact: a string counts as pressed when a finger part comes within 6 mm of it. With physical contact we can see failures that a distance rule hides, such as a finger resting on the wrong side of a fret wire, or a barre that lifts at the fingertip.

**Hands, contact and drumming.** Recent robot hands add a fingertip joint that bends backward [22] or soft fingertip pads [23], two features that turn out to matter for barre chords and for holding a press. DexDrummer [10] shows that residual RL on top of a kinematic plan works better than RL from scratch for rhythmic contact tasks. Gao et al. [11] study compositional generalization for data collection in manipulation, which motivates our structured split.

**Tools.** We use MuJoCo [13] for the scripted player and mjlab [12] (MuJoCo Warp on the GPU) for RL, with PPO [15].

## 3. The testbed

### 3.1 Ukulele

The ukulele is a concert model with a 381 mm scale and standard re-entrant tuning (G4 C4 E4 A4). Fret positions follow equal temperament, x_n = L(1 - 2^(-n/12)), and are checked by unit tests. Five frets are modelled. Strings are rigid capsules from nut to saddle. In the scripted player the strumming hand does not collide with the strings; it produces notes when its fingertip crosses a string (Section 3.4). The learned strumming hand plays by contact (Section 5.4).

### 3.2 Hands and grip

Both hands are Shadow Hands from the mjlab_hand models. We made two changes to the fretting hand. First, each finger's two outer joints (J1 and J2) are tied together by an equality constraint. Without it, a held finger drifted about 0.5° per second and a C chord's pressing force fell from 0.51 N to 0.02 N within a minute; with it, drift over 60 s is 0.11°. Second, the fingertips have a soft pad. The original fingertips are hard plastic, about four times stiffer than the strings; the pad sinks 0.4 to 0.7 mm at 0.1 to 0.2 N, closer to a human fingertip.

We first built the task with the hand above the fretboard, palm down. We then moved to the grip a player uses (Figure 1): forearm under the neck, palm up, fingers curling over onto the fretboard, with real gravity in an upright scene. A forearm pose search placed the knuckles 29 mm from the nut. The forearm can slide along and across the neck and lift toward the fretboard, and the wrist tilts, all on position motors; each chord gets its own arm placement, as a player shifts their arm. The strumming hand swings from an elbow pivot so its curled fingers brush the strings down and up.

![Figure 1](figures/fig_scene.png)

*Figure 1. The testbed: two simulated Shadow Hands on a concert ukulele, upright with real gravity. The fretting hand (right in each view) holds the neck from below and presses a C chord; the strumming hand swings from the elbow. Right: close-up.*

### 3.3 When is a chord right?

We judge a held chord with a sound rule: each string sounds at the highest fret where the hand presses it with at least 0.01 N (summed over the contact points inside that fret), and is muted if any part of the hand touches it between that fret and the bridge. A chord passes when all four strings sound their target notes for at least 95% of a 60 s hold. A stricter rule, which rejects any extra hand contact with the strings or neck, is reported as a second score; every chord in our table passes both. We also report contact cleanliness (share of time with unwanted contact) and a force margin (each chord's weakest press, against the roughly 1 N a real nylon string needs).

### 3.4 Notes, timing and sound

A note sounds when the strumming fingertip crosses a string. Its pitch is the open string plus the fret pressed at that moment, and detected notes are matched to the score by string, pitch, direction and time (50 ms tolerance), giving an F1 score. For every chord change in a song we measure the ready margin: the time from when the new chord sounds right, and stays right, until the next stroke reaches the strings. A positive margin means the change was on cue. Sound is synthesized from the detected notes with a plucked-string model, so a late or muted chord can be heard as well as measured.

## 4. Scripted player and chord table

### 4.1 Planner and calibration

The scripted player computes a press pose for each fingertip by inverse kinematics, aiming just behind the fret wire, and a hover pose 10 mm above it. A chord change is lift, travel at hover height, press. Fingers that keep their note stay down, and fingers not in the chord move to a pose that keeps them clear of the others. Each chord is then calibrated in physics: the hand approaches from rest, holds for 10 s as a screen and 60 s as a check, at several press depths, and the first depth that passes is kept.

Several fixes came from failed checks. The point aimed on each fingertip had to move 3 mm to where real contact happens. Two fingers sharing a fret need at least 3 mm from the wire (6 mm on the nut side), or a settling fingertip rolls over it. Crowded chords such as E need the fingers spread slightly before landing.

### 4.2 Chords

Of 29 open-position chords, 27 pass both rules (D and Eb do not: the fingers jam before reaching the strings). Adding barre Dsus2 gives a frozen table of 28 chords (Figure A1 in the appendix). Pressing forces are 0.02 to 0.15 N at the weakest string, well above our threshold but below what a real string needs; this is a limit of the rigid-string model (Section 7).

Barre chords, where one finger presses several strings, mostly fail. When the barre is laid flat in the plan, the fingertip end lifts under load and only the knuckle presses. We tested why with a controlled static check that changes one thing: the fingertip joint's range. As built, where that joint cannot bend backward and is coupled to the middle joint, 1 of 14 barre chords is feasible. Letting only the fingertip joint bend backward on its own makes 6 of 14 feasible, using 16 to 30° of backward bend. Human players do exactly this. The limit is the hand, not the planner.

![Figure 2](figures/fig_chords.png)

*Figure 2. What the hand can hold. Open chords: physics hold of 60 s under both rules. Barre chords: static feasibility check as built, and with only the fingertip joint allowed to bend backward.*

### 4.3 Songs

We chose five songs that together use 17 of the 28 chords, with different strum patterns, tempos and meters: Fly Me to the Moon, Riptide, Stand By Me, and sections of Viva la Vida and Can't Help Falling in Love. Strum patterns use down strokes, up strokes and mutes on an eighth-note grid, and every note lands within ±5 ms of its slot. A velocity feed-forward of 45 ms makes the fingers keep up with their commands; without it, they trail by 100 to 190 ms and no change was ready.

| Song | BPM | Notes F1 | Changes on cue |
|---|---|---|---|
| Riptide | 160 | 1.000 | 5/5 |
| Stand By Me | 118 | 1.000 | 48/48 |
| Can't Help Falling in Love | 67 | 1.000 | 26/26 |
| Viva la Vida | 138 | 0.972 | 11/15 |
| Fly Me to the Moon | 120 | 0.982 | 41/69 |

The key finding is about the arm (Figure 3). Every chord change that keeps the arm placement still was on cue (75 of 75). Changes that move the forearm or wrist were the slow ones (23 of 112 at default settings), because the arm motors are much slower than the fingers. Stiffer arm motors help, but only after recalibrating the chords, since a hold depends on how much the arm gives under load. For Fly Me to the Moon, a 10× stiffer arm raised the changes on cue from 24 to 41 of 69; 30× was worse. The changes still late, such as Dm7 to G7, need 210 to 320 ms of finger travel and get 177 ms.

## 5. Learning the fretting hand

### 5.1 Task

The policy controls the 12 finger actuators of the fretting hand (sideways, base and coupled outer joint for each of four fingers) at 50 Hz. The thumb, wrist and three arm slides are scripted: on each change they move to the target chord's calibrated command. This keeps the question on the fingers, and matches the scripted player's setup. Each episode starts holding a chord, and the target changes every 2.5 to 3.5 s; with probability 0.25 the target stays the same, so the policy also learns to hold. The actor sees joint angles and speeds, fingertip positions, its previous action and the target as the fret on each string (one-hot over frets 0 to 4). It is never told which finger goes where. The critic also sees fingertip-to-target errors and contact forces.

The reward combines reaching (fingertips near their targets, at a 4 cm and a 6 mm scale), keeping unused fingertips clear of the fretboard, the fraction of assigned fingers on the right string and fret, a bonus when the whole chord is right with no unwanted contact, a penalty on unwanted contact force, and a small penalty on action changes. We train with PPO on 4096 parallel copies in MuJoCo Warp (4 ms physics step) for 3000 iterations, with three seeds.

### 5.2 Split

The RL table has 26 chords: the frozen 28 without Am7 (no finger presses anything) and barre Dsus2 (the contact rules assume one fingertip per string). That gives 650 directed chord changes. We label each change by its structure: how many fingers stay in place, how many move or land, how many lift, and whether the arm placement moves. Within each structure group of five or more changes, 10% go to a final held-out set and as many again to a development set; smaller groups train only. The result is 518 training, 66 development and 66 held-out changes, fixed before any change was run. Every held-out change has training changes of exactly its kind, so held-out results can be compared against matched training changes and a drop points to novelty rather than difficulty.

### 5.3 Evaluation

Each test rollout starts holding the source chord, receives the target, and has 3 s. We score it by the sound rule (the chord sounds right for 95% of the last second), by the strict rule (held, and clean if there was no unwanted contact at all), and by its ready time: when the chord starts sounding right and stays right. We report the share of rollouts ready within each demo song's tightest window, from 114 ms (Riptide at 160 BPM) to 435 ms (Stand By Me), at 20 ms resolution. The development set is used for tuning; the held-out set is run once, after the setup is frozen.

### 5.4 Strumming hand and songs

The strumming policy moves the right hand's stage, elbow swing, wrist and fingers (18 actuators, 100 Hz, 2 ms physics). A note sounds when a finger part presses a string with at least 0.05 N and lets go while the hand sweeps. The policy sees its joints, the press force on each string and the next four strokes (time to each, direction, mute, soft). Eight strum patterns at 70, 90, 110 and 120 BPM give 32 pairs: 26 train, 2 development and 4 held out, plus held-out tempos 102 and 138 BPM for every pattern. Two variants, three seeds each, 2000 iterations: *strum* produces the whole motion; *strum-residual* adds a small learned correction (±2 mm, ±0.05 rad) to the scripted stroke.

For songs, both trained policies act on one ukulele in one scene. The song file gives the strumming hand its timed strokes and switches the fretting target to the next chord as soon as the last stroke on the old one is over; each policy gets exactly the inputs it was trained with. Song F1 counts every note at the right string, pitch and time, from both hands together.

## 6. Results

### 6.1 Learned fretting policy (v2)

| Changes | Sound rule | Strict, held | Strict, clean | Ready ≤ 177 ms |
|---|---|---|---|---|
| All development changes (66) | 44.9 ± 12.3 | 41.6 ± 5.6 | 10.2 ± 1.9 | 23.7 ± 1.9 |
| Development, no arm move (23) | 70.5 ± 13.7 | 68.7 ± 5.9 | 22.4 ± 4.2 | 44.9 ± 3.4 |
| Development, arm moves (43) | 31.2 ± 12.9 | 27.0 ± 5.6 | 3.6 ± 0.6 | 12.4 ± 1.2 |
| All training changes (518) | 40.6 ± 8.5 | 36.8 ± 3.6 | 11.1 ± 1.2 | 23.5 ± 3.3 |
| Held-out (66, run once) | 40.9 ± 10.1 | 37.6 ± 4.5 | 10.5 ± 1.7 | 21.9 ± 2.5 |

Percent of rollouts (256 per change), mean ± standard deviation over three seeds. Intervals in the text are 95% bootstrap intervals over chord changes.

On the 66 development changes, which the policy never trained on, 41% of rollouts hold the new chord under the strict rule (95% interval 32 to 52%), but only 10% are also free of any stray contact. The failures are mostly not wrong notes: in the failing changes, each required finger sits on its string inside its fret for most of the final second, 2 to 7 mm from its calibrated spot, while some other part of the hand touches a string or the fretboard 7 to 13% of the time. Clean success also stayed between 2 and 5% throughout training. Under the sound rule, which ignores touches that do not change the sound, 45% succeed: most stray contacts do not matter. There is no generalization gap: training changes matched to the development set's structure score 41.4%, and the held-out changes, run once, 40.9%.

The split by arm move mirrors the scripted player: 68% of changes held when the arm stays still, 27% when it moves, with intervals that do not overlap (52 to 84% and 17 to 38%). Difficulty also rises with the number of fingers that have to move or land: 82% held with one, 41% with two, 16% with three. By target chord, changes into the one-finger chords (C, C7, Cmaj7, A7) are held almost always, and changes into crowded three- and four-finger chords (C#m, Dm7, E, Em, Dm) almost never. The seeds agree on this pattern (overall held 35 to 45%).

![Figure 3](figures/fig_arm_move.png)

*Figure 3. Chord changes without and with an arm move. Blue: scripted player, changes on cue in five songs. Orange: learned policy, development changes held under the strict rule, mean of three seeds with 95% bootstrap intervals over chord changes. The two bars measure different things; the pattern is the point.*

### 6.2 What the policy lacked (v3)

v2 fails on 12 of its 26 chords in two ways: one finger never reaches its target, or every finger lands but contact is poor. Each v3 condition changes one thing (three seeds each):

| Condition | Change from v2 | Development | vs v2 (points) | Held-out |
|---|---|---|---|---|
| v2 | | 44.9 | | 40.9 |
| v3-shift | ukulele moved at random in training | 45.4 | +0.5 [−3.6, +4.6] | |
| v3-touch | fingertip contact forces as input | 51.9 | +6.9 [+3.4, +10.5] | |
| v3-long | twice the training | 53.5 | +8.6 [+6.1, +11.3] | |
| v3-posture | reward toward calibrated finger angles | 61.4 | +16.5 [+13.6, +19.5] | |
| v3-assign | each finger's target and assignment as input | 69.2 | +24.3 [+19.3, +29.2] | 63.7 |
| v3-full | assign and posture | 77.3 | +32.4 [+26.6, +38.0] | 73.8 |
| v3-residual | calibrated command plus a learned correction | 99.6 | +54.7 [+45.1, +64.0] | 100.0 |

Paired differences over the same changes, 95% bootstrap intervals. Telling the policy which finger goes where helps most; sensing contact helps no more than training longer. Every condition scores at least as well on development as on training changes. Training under random ±2 mm shifts adds nothing at small shifts, but where the hand breaks, with the ukulele moved 4 mm across the strings, it keeps 11.5 points more than v2 [7.9, 15.3]; touch adds nothing there either (an exploratory sweep).

### 6.3 Compositional generalization by level

| Level | New at test time | Basic skill | New combination |
|---|---|---|---|
| 1 | Chord changes never practised | v3-full, training changes: 72.7% | held-out: 73.8% |
| 2 | Chords never practised, Em7, Csus4, G, Dm (changes into each) | v3-full, trained with them: 100, 100, 99.8, 49.7% | trained without them: 85, 83, 11, 16% |
| 3 | A change under a told deadline (ready ≤ 177 ms) | same training without the deadline: 34.6% | told the deadline: 33.6% |
| 4 | Strum patterns and tempos never practised | strum-residual, training pairs: F1 0.998 | held-out pairs 0.998; 102 and 138 BPM 0.998 and 0.997 |
| 5 | Whole songs, hands trained apart (first 8 bars) | scripted song player: 0.95 to 1.00 | both learned: 0.90 to 0.99 |

New sequences of known contacts cost nothing (levels 1, 4, 5). Level 2 separates two kinds of new chord: Em7 and Csus4, with two pressing fingers, are played from their parts; G and Dm, with three, are not, although G is a practised two-finger chord plus one finger. Level 3: telling the policy the deadline adds nothing over a control trained as long without it. Learned from scratch, the strumming hand never plays a note (F1 0.003): the path-tracking reward is earned by resting where the path rests, and the short strokes, which risk the extra-note penalty, are skipped. With a learned correction on top of the scripted stroke it lands notes 4 to 5 ms from the beat (script: 11.5 ms), and when trained on a randomly moved ukulele it keeps playing with the ukulele 1 mm further away (F1 0.99, every mute), where the script drops to 0.79. With v2 fretting the songs reach only 0.56 to 0.88: the chord is right at 11 to 64% of strokes.

### 6.4 What an earlier run showed

Before moving to the human-like grip, we trained on the palm-down hand with four chords (C, G, Am, F). That policy held 80% of chord changes. Every change ending on G failed, while the scripted planner did all of them, so the failure was in learning, not reach. G was the only chord with two fingers on one fret. The changes we made in response (hold periods during training and a cap on exploration noise) are part of the current setup.

## 7. Limitations

- **Rigid strings.** Strings do not bend, so the presses that pass here (0.02 to 0.15 N at the weakest string) are far below the 1 to 3 N a real nylon string needs, and buzzing is not modelled.
- **Fixed instrument and supported arm.** The ukulele and the forearm's base are fixed in space, with no stand dynamics, noise or disturbances.
- **Scripted strumming without string collisions.** The scripted player's notes come from fingertip crossings; mutes rely on the strumming hand passing slightly into the strings. The learned strumming hand plays by contact.
- **Fast fingers.** The Shadow Hand's finger actuators are strong for their link masses, so finger moves are faster than a human's. The arm, not the fingers, limits most changes.
- **Two simulators.** Fretting RL trains in MuJoCo Warp at a 4 ms step; strumming RL and the song scene run at 2 ms, where the fretting policy scores within 1.2 points of 4 ms. Calibration and the scripted player use native MuJoCo.
- **Scripted arm in RL.** The policy controls the fingers only. Learning the arm placement as well would be a harder and more complete test.

## 8. Conclusion and future work

A Shadow Hand can play a useful set of ukulele chords under real contact in a human-like grip, and two hands can play whole songs on time, as long as the arm stays still between chords. Where the hand fails, the cause is specific and testable: barre chords need a fingertip joint that bends backward, and arm repositioning, not finger travel, is the slow part of most chord changes. Learned in parts, the skills carry over to new sequences: chord changes, strum patterns and tempos never practised, and whole songs played by two hands that never trained together. They do not carry over to a new set of three simultaneous contacts, and the hardest part to learn is making contact at all; a learned correction on top of a calibrated pose closes that gap for both hands.

Next steps are to let the policy learn the arm placement; to reward the strike itself, so that strumming can be learned from scratch; and to replace rigid strings with bendable ones, which turns fretting into manipulating a tensioned deformable object where force matters.

## References

[1] K. Zakka et al., "RoboPianist: Dexterous piano playing with deep reinforcement learning," CoRL 2023.
[2] C. Qian, J. Urain, K. Zakka, and J. Peters, "PianoMime: Learning a generalist, dexterous piano player from internet demonstrations," CoRL 2024.
[3] Y. Zhao et al., "RP1M: A large-scale motion dataset for piano playing with bi-manual dexterous robot hands," CoRL 2024.
[4] L. Chen et al., "Dexterous robotic piano playing at scale," arXiv:2511.02504, 2025.
[5] W. Kim, W. Choi, and S. Im, "CANTABILE: Learning expressive dynamics for robotic piano performance," arXiv:2609.18213, 2026.
[6] Y. Huang, R. Li, and Z. Tu, "PANDORA: Diffusion policy learning for dexterous robotic piano playing," arXiv:2503.14545, 2025.
[7] A. Xie, H. Qi, and D. Sadigh, "HandelBot: Real-world piano playing via fast adaptation of dexterous robot policies," arXiv:2603.12243, 2026.
[8] C. Luo, P. Tang, Y. Ma, and D. Huang, "Learning to play guitar with robotic hands," Computer Graphics Forum 43(8), 2024.
[9] P. Xu and R. Wang, "Synchronize dual hands for physics-based dexterous guitar playing," SIGGRAPH Asia 2024.
[10] H.-C. Fang, A. Xie, J. Grannen, K. Llontop, and D. Sadigh, "DexDrummer: In-hand, contact-rich, and long-horizon dexterous robot drumming," arXiv:2603.22263, 2026.
[11] J. Gao, A. Xie, T. Xiao, C. Finn, and D. Sadigh, "Efficient data collection for robotic manipulation via compositional generalization," RSS 2024.
[12] K. Zakka et al., "mjlab: A lightweight framework for GPU-accelerated robot learning," arXiv:2601.22074, 2026.
[13] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," IROS 2012.
[15] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
[19] "Biomimetic dexterous hand control for robotic piano playing using a two-stage RL curriculum," Biomimetics, 2026.
[22] ARISTO Hand, arXiv:2605.30508, 2026.
[23] PLATO Hand, arXiv:2602.05156, 2026.

*Numbering follows docs/references.md; renumber in order of first citation for the final PDF.*

## Appendix A. Reproducing the results

Commands for every number above are in the repository: chord calibration and the sound rule (`experiments/hand_pose/`), songs (`experiments/hand_pose/song_player.py`), RL training and evaluation on CARC (`slurm/fret_train.sbatch`, `slurm/fret_eval.sbatch`, `slurm/strum_train.sbatch`), local scoring (`scripts/rl_eval.py`, `scripts/rl_strum_eval.py`, `scripts/rl_strum_report.py`), songs with learned hands (`scripts/rl_song.py`) and the results tables (`scripts/rl_results.py`, `scripts/rl_morning.py`). The trained policies are in `outputs/rl-checkpoints/`.

## Appendix B. The chord table

![Figure A1](figures/fig_chord_chart.png)

*Figure A1. The 28 frozen chords and the failures, with which finger presses where. Status colour: green sounds right with clean contact, amber sounds right with unwanted contact, red fails.*

## Figures

| Figure | File | Status |
|---|---|---|
| 1. The testbed | `figures/fig_scene.png` | done |
| 2. What the hand can hold | `figures/fig_chords.png` (from `scripts/report_figures.py`) | done |
| 3. Chord changes by arm move | `figures/fig_arm_move.png` (from `scripts/report_figures.py --rl outputs/rl-results.json`) | done with strict-rule numbers; regenerate with the sound rule |
| A1. The chord table, contact points marked | `figures/fig_chord_chart.png` (from `docs/chords/chord-chart.svg`) | done |
| RL training curves, three seeds | from W&B | to do |
| Results by level, songs, strumming | the presentation's charts | to do |
