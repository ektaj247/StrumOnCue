# StrumOnCue

**Learning to Play Ukulele with Robot Hands.** Final project for CSCI 645 (Fall 2026) by Ekta Jichkar and Jithin Rajan.

Two simulated Shadow Hands play a ukulele in MuJoCo: the left hand frets chords and the right hand strums. Playing a chord is a contact problem with a deadline. Several fingertips must each press one string inside one fret, nothing may touch a string that should ring, and the chord has to be in place before the next strum. Music makes both parts measurable: which string sounds at which fret, and when.

We ask which chords and songs a dexterous hand can play under real contact, what limits the rest, and whether skills learned in parts carry over to new combinations: chord changes, chords, strum patterns and tempos never practised, and whole songs played by two hands trained apart.

| In the task | What it stands for in manipulation |
|---|---|
| Chord | A multi-finger contact configuration to reach |
| Tempo | The time available to reach it |
| Strum pattern | A deadline set by the other hand |

The report draft is in [docs/report/report.md](docs/report/report.md).

## Results so far

- **28 chords** hold for 60 s in a human-like grip (palm under the neck, real gravity, soft fingertip pads): 27 of 29 open chords plus barre Dsus2. See [docs/chords/chord-table.md](docs/chords/chord-table.md).
- **Barre chords** mostly fail because the Shadow Hand's fingertip joint cannot bend backward. Allowing only that one movement in a controlled test takes barre chords from 1 to 6 of 14.
- **Five songs** play with both hands and synthesized sound: Riptide (160 BPM), Stand By Me and Can't Help Falling in Love play every note with every chord change on time. Every change that keeps the arm still is on time (75 of 75). Changes that move the arm are the hard ones.
- **Learned fretting** (26 chords, 650 chord changes split 518 / 66 / 66): held-out changes sound right in 74% of rollouts when the policy is told which finger goes where and rewarded for approaching the calibrated finger posture (v2: 41%), with no gap to training changes. Two-finger chords never practised compose (Em7 85%, Csus4 83%); three-finger ones do not (G 11%, Dm 16%). Learning a correction on top of each chord's calibrated pose reaches 100%. See [docs/rl-fretting.md](docs/rl-fretting.md).
- **Learned strumming**: from scratch the policy plays no notes; a correction on top of the scripted stroke plays held-out patterns and tempos at note F1 0.995 to 0.999, and keeps playing on a moved ukulele where the script fails. See [docs/rl-strumming.md](docs/rl-strumming.md).
- **Both learned hands together**, trained apart, play the first 8 bars of four songs at song F1 0.90 to 0.99 (scripted player 0.95 to 1.00). See [docs/rl-songs.md](docs/rl-songs.md). Every level with its predictions: [docs/rl-levels.md](docs/rl-levels.md).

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

RL runs on the USC CARC cluster: [docs/experiment-design.md](docs/experiment-design.md) covers the jobs, what comes back and how it is scored. The held-out changes are evaluated once, after the training setup is frozen.

## Repository layout

[repo-structure.md](repo-structure.md) lists every folder and file. In short: `strum/` is the package (the first setup and the RL task), `experiments/hand_pose/` holds the human-like grip, chords, strumming and songs, `docs/` holds the report, plans and results, and `slurm/` the CARC jobs.

## Earlier benchmark

The first benchmark used four chords (C, G, Am, F), three strum patterns and three tempos: 108 tasks, 81 for training and 27 held out ([manifests/benchmark_v1.json](manifests/benchmark_v1.json)). It is kept for the first RL run. The next version, with every demo pattern and tempo, is [docs/benchmark-v2.md](docs/benchmark-v2.md); strumming RL uses it.

## Limitations

- Strings are rigid. Presses that pass here are much lighter than a real nylon string needs, and buzzing is not modelled.
- The ukulele and the base of the fretting forearm are fixed in space; the forearm slides and the wrist tilts per chord on short motorized rails.
- In the scripted player the strumming hand does not collide with the strings; its notes come from geometric crossings. The learned strumming hand plays by contact.
- The fretting hand is the Shadow Hand with each finger's two outer joints coupled, which we added to stop drift.
- The fretting policy trains in MuJoCo Warp at a 4 ms step; the strumming policy, the two-hand song scene and the scripted player run at 2 ms (fretting at 2 ms: within 1.2 points of 4 ms).
- All results are from simulation, without noise or disturbances.
