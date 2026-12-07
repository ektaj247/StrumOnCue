# Repository structure

Every folder and file, and what it is for. Generated files (`outputs/`, `logs/`) are listed at the end; only the outputs the docs and project page need are in Git.

Two code lines exist side by side until the human-like grip is adopted into the package (planned after the demo):

- **`strum/`**: the project package, built for the first setup (fretting hand coming down from above, four chords). The RL task and the benchmark use it.
- **`experiments/hand_pose/`**: everything since (human-like grip, 28 frozen chords, soft pads, sound rule, strumming patterns, demo rendering). It changes `strum/` only in memory, at run time.

## Top level

| Path | Purpose |
|---|---|
| `README.md` | What the project is, where it stands, how to install and run it |
| `repo-structure.md` | This map |
| `requirements.txt` | Python packages for the local environment |
| `.gitignore`, `.gitmodules` | Ignored files; the Shadow Hand submodule |
| `.vscode/` | Editor settings and two tasks: install requirements, run tests |
| `external/mjlab_hand/` | Submodule: the Shadow Hand models (left and right) used by every scene |
| `archive/` | Files no longer used: early palm-down scripts, superseded or rejected hand-pose scripts, old setup notes ([archive/README.md](archive/README.md)) |

## `strum/`: the project package

| File | Purpose |
|---|---|
| `ukulele.py` | Instrument geometry (strings, frets, scale), pitches, chord frets, and contact classification (which string and fret a contact point is on) |
| `fretting.py` | Command line (`python -m strum.fretting`): `calibrate` a hold for each chord (approach, 10 s screen, 60 s verify, at several press depths), `verify`, `transition`, `coverage`, `view` |
| `planner.py` | Inverse kinematics for the fretting hand: press and hover poses per finger |
| `transitions.py` | Chord changes driven by the actuators, judged with the shared geometry; two-hand runs with strumming |
| `tasks.py` | Chord routes and which changes are training changes |
| `strumming.py` | The scripted strummer (downstrokes on a three-axis stage) and note detection and scoring (string crossings, F1, onset error) |
| `bimanual.py` | Adds the strumming hand to a fretting scene |
| `presentation.py` | Looks only: textures, ukulele body shape, lights, cameras (no collisions) |
| `export_chords.py` | Wrote the first RL chord table (`assets/rl_chords_v1.json`, palm-down setup, Run 1) |
| `rl_table.py` | The RL chord table and split for the human-like setup (`python -m strum.rl_table split` / `export`: `manifests/rl_split_v2.json`, `assets/rl_chords_v2.json`) |
| `sound_rule.py` | The sound rule on arrays (numpy or torch) and the demo songs' change windows, for RL evaluation |
| `rl/` | The mjlab RL task: `scene.py` (hand and ukulele), `mdp.py` (actions, chord command, contacts, observations, rewards), `env_cfg.py` (environment and PPO settings), `chords.py` (chord table loader, `MAX_FRET`), `__init__.py` (registers the tasks) |
| `strum_patterns.py`, `strum_scene.py` | Strum patterns, tempos and their split for strumming RL; the strumming scene (`assets/strum_scene_v1.xml`) |
| `rl_strum/` | The mjlab strumming task: `scene.py`, `mdp.py` (notes from contact, stroke command, rewards), `env_cfg.py` (variants: strum, strum-shift, strum-residual, strum-residual-shift) |
| `rl_song/` | Both hands in one scene: `song.py` (a song as timed strokes, chord targets and expected notes), `env_cfg.py` (each policy with its own observations; the fretting policy told the time to the next stroke) |

## `experiments/hand_pose/`: human-like grip and everything since

Its [README](experiments/hand_pose/README.md) is the step-by-step log (steps 1–71, failures and lessons) and has the full file table. Groups:

| Group | Files |
|---|---|
| Running experiments | `fretting_with_space.py` (entry point with option flags), `parallel_calibrate.py`, `parallel_static.py` |
| Fretting hand options | `check_hand_pose.py` (pose search, static check), `idle_space.py`, `forearm_slide.py`, `wrist_tilt.py`, `press_offset.py`, `barre.py`, `barre_place.py`, `soft_pad.py`, `fingering_search.py`, `measure_pad_marker.py` |
| Chord sets | `chords10.py`, `chords_more.py`, `chords_fret4.py`, `chords_last.py` |
| Scoring and freezing | `sound_rule.py`, `freeze_table.py`, `fingering_rules.py` |
| Pictures and pages | `chord_chart.py`, `strum_chart.py`, `draw_static.py`, `draw_chords.py`, `draw_contact.py`, `contact_marks.py`, `run_page.py`, `compare_page.py`, `barre_watch.py`, `render_poses.py` |
| Strumming hand, songs, sound and presentation | `swing.py`, `strum_patterns.py`, `song_player.py`, `sound.py`, `arm_motors.py`, `upright.py`, `look.py`, `render_demo.py` |

## `scripts/`

| File | Purpose |
|---|---|
| `build_geometry_scene.py` | Builds the parameterized ukulele scene that calibration uses |
| `build_fretting_scene.py` | Builds the earlier geometry-only scene; kept as the baseline that `check_geometry_integration.py` compares against |
| `check_geometry_integration.py` | Checks geometry math, scene compilation and equivalence with the baseline |
| `check_native_mujoco.py` | Smoke test that native MuJoCo steps and makes contact |
| `build_manifest.py` | Generates the benchmark (`manifests/benchmark_v1.json`) |
| `rl_train.py`, `rl_eval.py`, `rl_play.py`, `rl_selfcheck.py` | RL entry points: train, score a checkpoint on a split (sound rule, ready time, strict rule), watch a policy, contact bookkeeping checks |
| `rl_results.py` | Tables from `rl_eval.py` outputs: seeds averaged, by arm move, moving fingers and target chord, with matched training changes |
| `rl_morning.py` | Results by level (`docs/rl-levels.md`): every level's table, each prediction marked held or failed |
| `rl_round_summary.py` | One-screen summary of a round (`docs/rl-summary-round5.txt`): fretting dev and train, strumming, songs per pairing |
| `rl_add_inputs.py` | Continues a trained fretting policy in a variant with more inputs (e.g. the told deadline), starting from the same behaviour |
| `rl_strum_eval.py`, `rl_strum_report.py`, `rl_strum_selfcheck.py` | Strumming RL: score a checkpoint on a split; the result tables after the cluster runs (training pairs, held-out, moved ukulele); replay the scripted strummer through the policy's actions |
| `rl_strum_shaping_check.py` | Check before strum-v2 training: the scripted stroke, replayed through the policy's actions, never trips the early stop |
| `rl_song.py` | A song with each hand a trained policy or its scripted stand-in; `--video` renders it in the scripted player's concert scene, with sound |
| `report_figures.py` | Result charts as SVG (`outputs/figures/`) |
| `check_checkpoint.py` | Loads a Shadow Hand checkpoint and records a short GPU rollout (cluster smoke test) |
| `visual_assets/koa_grain.png` | Wood texture for the looks |

## `slurm/`: Slurm job scripts

| File | Purpose |
|---|---|
| `fret_train.sbatch` | Self-check, then train the fretting policy (settings by environment variables) |
| `fret_eval.sbatch` | Score a checkpoint on the train or held-out split |
| `strum_train.sbatch` | Train the strumming policy |
| `song_eval.sbatch` | Both hands as checkpoints play the four song excerpts (level 5) |
| `submit_v4.sh`, `submit_v5.sh`, `submit_v6.sh` | Submit one round of training and evaluation jobs (rounds 4, 5 and 6); each header lists its runs |
| `check_checkpoint.sbatch`, `shadow_smoke.sbatch` | Cluster smoke tests |

## Data

| Path | Purpose |
|---|---|
| `assets/fretting_seed_v1/` | Forearm mount and fingerings for the first setup's four chords (calibration seeds) |
| `assets/rl_chords_v2.json` | The RL chord table: the frozen table's 26 chords with frets up to 4, fingerings and calibrated commands |
| `assets/rl_chords_v1.json` | The first setup's RL chord table (four chords), kept for the first RL run |
| `manifests/benchmark_v1.json` | The benchmark: 4 chords, 12 changes, patterns P1–P3, tempos 70/90/110, 108 tasks, the train/held-out split |
| `manifests/songs/` | Song files for the player: tempo, strum pattern, chord at each slot per section. All five demo songs (the three from Ultimate Guitar confirmed 2026-11-29) |
| `tests/test_ukulele.py`, `tests/test_sound_rule.py` | Unit tests of the instrument geometry and of the array sound rule against the hand-pose rule (`python -m unittest discover -s tests -t .`) |

## `docs/`

| Path | Purpose |
|---|---|
| `README.md` | Index of the documents |
| `index.html`, `style.css`, `app.js`, `chords.js`, `media/`, `.nojekyll` | The project page, served by GitHub Pages from this folder: clips of every chord, strum pattern and song, and the results charts |
| `experiment-design.md` | The RL experiment end to end: design, cluster jobs, mjlab, getting results back, evaluation |
| `benchmark-v2.md` | The strumming benchmark: 8 patterns, demo tempos, the window each gives, three test factors, held-out design |
| `risks.md` | Risks and trade-offs of the main design choices, with a log |
| `manipulation.md` | How the project relates to robot manipulation; which choices must stay close to reality |
| `experiment-plan-v3.md` | The compositional generalization levels, v3 conditions, timing stage and strumming RL, with predictions |
| `rl-levels.md` | Results by level, each prediction marked held or failed (made by `scripts/rl_morning.py`) |
| `rl-results.md` | Fretting RL tables for v2 and v3 (made by `scripts/rl_results.py`) |
| `rl-results-round4.md`, `rl-results-round5.md`, `rl-summary-round5.txt` | Tables for rounds 4 (v4) and 5 (v4+cue, v4+timing, v5), and the round 5 summary with song scores |
| `rl-fretting.md` | The fretting RL task in detail and its run log |
| `rl-strumming.md` | The strumming RL task and its run log |
| `rl-songs.md` | Both hands in one scene: songs with learned and scripted hands |
| `chords/` | The frozen chord table (`chord-table.md`) and chart (`chord-chart.md`, `.svg`) |
| `songs/` | Strum charts (Viva la Vida so far); song files for the player are in `manifests/songs/` |
| `research/` | Published work, chord technique, ukulele technique for big hands |
| `experiments/` | Write-ups of the first setup (holds, two hands, planner coverage, first demo) |
| `future/` | Ideas after the current goals (bendable strings) |
| `references.md` | The reading list |

## Outputs in Git (the rules are in `.gitignore`)

| Path | Purpose |
|---|---|
| `outputs/holds-final/` | **The frozen chord table** (in Git): each chord's calibrated `scene.xml`, plus `summary.json` (fingering, press depth, trials) and `sound.json` (sound rule and measures). Song player and chart read it |
| `outputs/holds-pad-arm10/` | Viva la Vida's four chords calibrated with x10 stiffer arm motors (in Git), for its demo video |
| `outputs/songs/<song>/video/` | One mp4 per demo song with picture and sound (in Git) |
| `outputs/songs/<song>/holds-*/summary.json` | Each song run's scores: notes, chord changes on cue, arm moves (in Git; traces and note lists stay local) |
| `outputs/strum-patterns/` | Strumming clips at quarter speed and the summaries of the pattern, benchmark and contact runs (in Git) |
| `outputs/force-probe/summary.json` | How hard each chord can be pressed (hand-pose log, step 72) |
| `outputs/rl-checkpoints/` | The trained policies the team shares: fretting v2 to v5 with the v3 conditions and levels 2 and 3; strumming residual, v2 and v3 |
| `outputs/rl-eval-*/`, `outputs/rl-strum-eval-*/` | Scores of each fretting and strumming evaluation (`summary.json`, `results.csv`) |
| `outputs/rl-song-*/summary.json`, `outputs/rl-strum-report/` | Song scores with learned hands; strumming held-out and moved-ukulele scores |
| `outputs/demo-rl/` | Song clips with learned hands, with sound, and their scores |

## Not in Git

| Path | Purpose |
|---|---|
| `outputs/` (everything else) | Every run (superseded ones in `outputs/archive/`): calibrations (`holds-*`, with `-parts` folders holding each chord's own run and log), seeds (`hand-pose/seed-*`), pictures and pages (`hand-pose/`), strumming bench and clips (`strum-patterns/`), songs played with both hands (`songs/`), demo stills and video (`demo/`). The frozen calibration is `outputs/holds-final` |
| `logs/`, `runs/`, `wandb/`, `checkpoints/` | Cluster logs and training output |
| `.venv/` | Local Python environment |
| `MUJOCO_LOG.TXT` | MuJoCo's own warning log |
