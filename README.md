# StrumOnCue

**Learning to Play Ukulele with Robot Hands.** By Ekta Jichkar and Jithin Rajan. Project page: [ektaj247.github.io/StrumOnCue](https://ektaj247.github.io/StrumOnCue/).

Two simulated Shadow Hands play a ukulele in MuJoCo: the left hand frets chords and the right hand strums. Playing a chord is a contact problem with a deadline. Several fingertips must each press one string inside one fret, nothing may touch a string that should ring, and the chord has to be in place before the next strum. Music makes both parts measurable: which string sounds at which fret, and when.

We ask which chords and songs a dexterous hand can play under real contact, what limits the rest, and whether skills learned in parts carry over to new combinations: chord changes, chords, strum patterns and tempos never practised, and song excerpts played by two hands trained apart.

| In the task | What it stands for in manipulation |
|---|---|
| Chord | A multi-finger contact configuration to reach |
| Tempo | The time available to reach it |
| Strum pattern | A deadline set by the other hand |


## Results so far

- **28 chords** hold for 60 s in a human-like grip (palm under the neck, real gravity, soft fingertip pads): 27 of 29 open chords plus barre Dsus2. See [docs/chords/chord-table.md](docs/chords/chord-table.md).
- **Barre chords** mostly fail because the Shadow Hand's fingertip joint cannot bend backward. Allowing only that one movement in a controlled test takes barre chords from 1 to 6 of 14.
- **Five songs** play with both hands and synthesized sound: Riptide (160 BPM), Stand By Me and Can't Help Falling in Love play every note with every chord change on time. Every change that keeps the arm still is on time (75 of 75). Changes that move the arm are the hard ones.
- **Learned fretting** (26 chords, 650 chord changes split 518 / 66 / 66 by structure; held-out run once): new chord changes cost nothing, since a change scores what its destination chord scores in training (all 14 policies within 0.6 points). Held-out changes sound right in 41% of rollouts for v2, 74% when the policy is told which finger goes where and rewarded for the calibrated finger posture, and 90% with a reward for the whole chord after a deadline (v4+cue, five seeds); a correction on each chord's calibrated pose reaches 100%. See [docs/rl-fretting.md](docs/rl-fretting.md).
- **A reward trap**: policies rewarded for reaching and touching settle on a near-miss for chords that put the middle finger on the G string, the farthest from the palm; A minor is learned in 1 of 35 such training runs. Rewarding the whole chord after a deadline that follows each switch lifts changes into these chords from 56% to 81% and teaches A minor in 4 of 5 seeds, but without the time as an input it loses E minor in 3 of 5 seeds. Paying as much from the switch on, without a deadline, helps far less (61%).
- **Chords never practised**: two-finger Em7 and Csus4 mostly compose (75%, 95%). G, made of practised finger placements, drops from 100% to 21%: the fingers reach their places but the hand touches a string that should ring. Dm drops to 17%, but it reaches only 46% even when trained on. G is the one clean test of a new three-finger combination. The deadline reward does not reach unseen chords: retrained without them, it plays Dm in no seed.
- **Changes under a deadline**: the reward after a deadline makes changes faster (v4+timing: 23 points more development changes ready within 144 ms than v4 [12, 33]); telling the policy the time left adds nothing detectable.
- **Learned strumming**: the first reward, learned from scratch, plays no notes (F1 0.003); with dense rewards for the stroke a policy learned from scratch plays held-out patterns and tempos at note F1 0.996 to 0.999. A correction on the scripted stroke does as well, is the only one that mutes, and keeps playing on a moved ukulele. See [docs/rl-strumming.md](docs/rl-strumming.md).
- **Both learned hands together**, trained apart: with corrections on the planned pose and stroke, the first 8 bars of four songs at song F1 0.90 to 0.99 (scripted player 0.95 to 1.00). With both hands learned as full commands (v5 fretting, strum-v2-ref), shorter excerpts keep the rhythm (rhythm F1 0.91) but the chord is right at only 52% of strokes, and readiness on isolated changes does not predict readiness in songs (Spearman −0.77 across 11 policy seeds, 0 across the 88 pairs of seed and change). See [docs/rl-songs.md](docs/rl-songs.md).

The human-like grip and everything built on it lives in [experiments/hand_pose/](experiments/hand_pose/README.md), with a step-by-step log.

## How chords and notes are judged

The strings are rigid; notes are detected from contact and geometry.

- **Sound rule (main score).** Each string sounds at the highest fret where the hand presses it with at least 0.01 N, and is muted if any part of the hand touches it between that fret and the bridge. A chord passes when every string sounds its target note for at least 95% of the hold.
- **Strict rule (second score).** The chord is right and no other hand contact touches the strings or neck.
- **Notes.** A note sounds when a strumming fingertip crosses a string; its pitch is the open string plus the fret pressed. Notes are matched to the score by string, pitch, direction and time (50 ms tolerance), giving F1.
- **Ready margin.** For each chord change, how long before the next strum the new chord sounds right and stays right.

## Setup

```bash
git clone --recurse-submodules https://github.com/ektaj247/StrumOnCue.git
cd StrumOnCue
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

If you cloned without the submodule, run `git submodule update --init`. The submodule [external/mjlab_hand](external/mjlab_hand) provides the Shadow Hand model. RL training also needs mjlab; the cluster scripts expect a Python environment at `external/mjlab_hand/.venv` (see that repository's README).

Run the tests with:

```bash
python -m unittest discover -s tests -t . -v
```

## Running

From the repository root. Results go to `outputs/`, which Git ignores except for the frozen chord table, the demo videos and run summaries.

```bash
# Play a song with both hands and record a video with sound
python experiments/hand_pose/song_player.py riptide --video

# Score a calibration with the sound rule
python experiments/hand_pose/sound_rule.py outputs/holds-final
```

Song files are in [manifests/songs/](manifests/songs/). The commands for the first, palm-down setup (`python -m strum.fretting calibrate | coverage | transition`) are described in [docs/experiments/ik-planner-coverage.md](docs/experiments/ik-planner-coverage.md).

RL runs on a Slurm GPU cluster: [docs/experiment-design.md](docs/experiment-design.md) covers the jobs, what comes back and how it is scored. The held-out changes are evaluated once, after the training setup is frozen.

## Repository layout

[repo-structure.md](repo-structure.md) lists every folder and file. In short: `strum/` is the package (the first setup and the RL task), `experiments/hand_pose/` holds the human-like grip, chords, strumming and songs, `docs/` holds the project page, plans and results, and `slurm/` the cluster jobs.

## Earlier benchmark

The first benchmark used four chords (C, G, Am, F), three strum patterns and three tempos: 108 tasks, 81 for training and 27 held out ([manifests/benchmark_v1.json](manifests/benchmark_v1.json)). It is kept for the first RL run. The next version, with every demo pattern and tempo, is [docs/benchmark-v2.md](docs/benchmark-v2.md); strumming RL uses it.

## Limitations

- Strings are rigid. Presses that pass here are much lighter than a real nylon string needs, and buzzing is not modelled.
- The ukulele and the base of the fretting forearm are fixed in space; the forearm slides and the wrist tilts per chord on short motorized rails.
- In the scripted player the strumming hand does not collide with the strings; its notes come from geometric crossings. The learned strumming hand plays by contact.
- The fretting hand is the Shadow Hand with each finger's two outer joints coupled, which we added to stop drift.
- The fretting policy trains in MuJoCo Warp at a 4 ms step; the strumming policy, the two-hand song scene and the scripted player run at 2 ms. At 2 ms one fretting policy (v2, seed 42) scores within 1.2 points of 4 ms; later policies are not yet checked.
- All results are from simulation, without noise or disturbances.
