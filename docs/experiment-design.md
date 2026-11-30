# Main experiment: design, running it on CARC, and evaluation

As of 2026-11-28. How the RL experiment is defined, what is sent to CARC and how, what mjlab does with it, how results come back, how they are judged, and what must change before the final runs. Task details: [rl-fretting.md](rl-fretting.md). Results so far: [final_report.md, section 7](final_report.md#7-rl-for-the-fretting-hand).

## 1. The experiment in one paragraph

A policy (a neural network) controls the fretting hand's fingers. It is told a target chord and must press it: the right string in the right fret, nothing else touching. While it holds one chord, the target switches to another. It trains on some chord changes and is tested on changes it never practised, next to the scripted player (the hand-written reference that can make every change). The question: **can a learned policy reach a specified multi-finger contact configuration, and does that carry over to combinations it never trained on?** The full version adds a deadline (the next strum, set by the tempo); that part is not built yet (section 7, item 6).

## 2. The parts

| Part | What it is | Where |
|---|---|---|
| Hand and ukulele | Left Shadow Hand, forearm fixed; ukulele fixed in space | [strum/rl/scene.py](../strum/rl/scene.py) |
| Chord table | Per chord: target frets, which finger goes where, settled joint angles and command, fingertip positions. Exported from a native-MuJoCo calibration made locally | [assets/rl_chords_v1.json](../assets/rl_chords_v1.json), made by `strum.rl.export_chords` |
| Actions | 12 numbers at 50 Hz: position targets for each finger's spread, knuckle, and coupled middle-and-tip joints. Wrist, thumb and little-finger base hold still | [strum/rl/mdp.py](../strum/rl/mdp.py) |
| Observations | Joint angles and speeds, fingertip positions, last action, target as the fret per string (one-hot). The policy is never told which finger to use | same |
| Command | 9 s episodes starting from a held chord; every 2.5–3.5 s the target switches to another chord (training changes only) | same |
| Reward | Reach (two scales), unused fingers clear, correct contacts, a bonus for the whole chord clean, a penalty for unwanted force, a penalty for jerky actions | [final_report.md, section 7.2](final_report.md) |
| Split | Today: 10 training changes, Am→G and F→C held out, each matched to a training change of the same structure so a drop shows novelty rather than difficulty | [manifests/benchmark_v1.json](../manifests/benchmark_v1.json) |

## 3. What goes to CARC, and in what format

Nothing is uploaded by hand: CARC gets the code and the chord table through git, and jobs are started with Slurm.

**Once on CARC:** clone with the submodule (the Shadow Hand model); create the Python environment with mjlab at `external/mjlab_hand/.venv` (the job scripts expect that path); log in to Weights & Biases (project `strum-on-cue`); `mkdir -p logs`.

**Each run:** commit and push locally, `git pull` on CARC, then from the project root:

```bash
# 20-iteration smoke test on the debug queue
sbatch --partition=debug --time=00:30:00 --export=ALL,ITERATIONS=20,NUM_ENVS=1024,RUN_NAME=smoke slurm/fret_train.sbatch
# real run (defaults: 4096 environments, 3000 iterations, seed 42, one A40, 12 h limit)
sbatch --export=ALL,RUN_NAME=run3,SEED=42 slurm/fret_train.sbatch
# score a checkpoint on the training changes
sbatch --export=ALL,CHECKPOINT=logs/rsl_rl/strum_fret/<run>/model_2999.pt,SPLIT=train slurm/fret_eval.sbatch
```

The job file is a Slurm batch script ([slurm/fret_train.sbatch](../slurm/fret_train.sbatch)); settings come in as environment variables (`NUM_ENVS`, `ITERATIONS`, `SEED`, `RUN_NAME`, `CHECKPOINT`, `SPLIT`). Everything else (reward, observations, chords, split) is in the committed code and chord table, so **the git commit is the experiment's definition**; every job log prints its commit hash.

## 4. How mjlab runs it

1. The job runs [scripts/rl_selfcheck.py](../scripts/rl_selfcheck.py) (five contact-bookkeeping checks) and stops if any fails.
2. [scripts/rl_train.py](../scripts/rl_train.py) imports `strum.rl`, which registers the task `Strum-Fret-Shadow`, and hands over to mjlab's `train` command.
3. mjlab builds the environment from [strum/rl/env_cfg.py](../strum/rl/env_cfg.py): 4096 copies of hand and ukulele simulated in parallel on the GPU with MuJoCo Warp, physics every 4 ms, the policy acting every 5 physics steps (50 Hz).
4. PPO (rsl_rl): each iteration runs 24 policy steps in all copies (about 98,000 samples), sums the rewards, and updates the network; episodes reset when they end and the chord command resamples on its own. 3000 iterations took 1 h 46 min on one A40 (Run 1).
5. Curves stream to W&B; checkpoints are saved as `logs/rsl_rl/strum_fret/<date_run>/model_<N>.pt`.

## 5. Getting results back

| What | Where | How |
|---|---|---|
| Training curves (success, clean success, reward terms) | W&B | browser, live |
| Job output and errors | `logs/fret-train-<jobid>.out` / `.err` on CARC | `scp`, or read there |
| Checkpoints | `logs/rsl_rl/strum_fret/<run>/model_N.pt` | stay on CARC; copy one down only for videos |
| Evaluation | `outputs/rl-eval-<split>-<jobid>/summary.json` and `results.csv` | `scp` down; numbers go into the run log in [rl-fretting.md](rl-fretting.md) and the report |

`logs/` and almost all of `outputs/` are not in git (only the frozen chord table, the demo videos and run summaries are), so results come back by copying, and the write-up records them.

Curves to watch in W&B (project `strum-on-cue`): `Metrics/chord/transition_success`, `Metrics/chord/clean_success`, `Metrics/chord/chord_ok`, `Episode_Reward/chord_ok`, `Episode_Reward/unwanted`, `Episode_Metrics/substep_unwanted` (fraction of substeps with unwanted contact). Training metrics use the noisy exploring policy, so they sit below what `rl_eval.py` reports for the same checkpoint.

## 6. Evaluation

[scripts/rl_eval.py](../scripts/rl_eval.py) loads a checkpoint without exploration noise and runs 256 rollouts per chord change, each starting from the source chord with 3 s to reach the target.

- **Held:** the target chord correct for at least 95% of the final second.
- **Clean:** held, and no unwanted contact at any time.
- Also: reached at all, median time to reach, rollouts that ended early (counted as failures).
- `SPLIT=train` any time. `SPLIT=heldout` **once**, after reward, observations and training length are frozen: any change made after seeing held-out numbers spoils them as a test.
- Held-out results are reported next to their matched training changes and the scripted player.
- **Measures (decided 2026-11-29):** success is the sound rule (every string sounds its note); beside it contact cleanliness, force margin, and the ready margin (how long before the strum the chord is right), the "on cue" measure. `rl_eval.py` still judges by the strict contact rule and needs the sound rule and ready margin added (section 7, item 5).
- The next benchmark (patterns, tempos, test factors, held-out design): [benchmark-v2.md](benchmark-v2.md).

Run 1: 80% of changes held; changes into G always failed. Run 2 (meant to fix G) is on the `jith` branch, results not recorded.

## 7. What must change before the final runs

The pipeline above was built for the **old setup** (palm-down grip, 4 chords, hard fingertips, frets 0–3). In order:

1. **Human-like grip in the RL scene:** forearm under the neck, real gravity, soft fingertip pad A ([chords/chord-table.md](chords/chord-table.md)). Decision needed: the forearm slide and wrist tilt differ per chord; scripted (moved to the target chord's values during each change) or policy actions. Recommended: scripted, since the question is about the fingers.
2. **Export the frozen table** (`outputs/holds-final`) and raise `MAX_FRET` to 4 (the target input grows from 16 to 20 numbers).
3. **Choose held-out changes** among the 28 frozen chords (hundreds of directed changes): training, development and final held-out groups, matched by structure, before any new change is run.
4. **Bring in Run 2** from `jith`, or fold its two fixes into the next run.
5. **Sound rule in the evaluation:** `rl_eval.py` judges by the strict rule; the sound rule is now the main score. Confirm final numbers by replaying in native MuJoCo, which sees every contact (RL uses MuJoCo Warp at 4 ms; calibration native MuJoCo at 2 ms).
6. **Timing stage:** the deadline from the strum (tempo and pattern) is not in the RL task yet. Hypothesis H1 (a timeline of upcoming notes as the goal, against chord labels) and songs played by the learned hand depend on it.
7. **Ideas from published work** ([final_report.md, section 7.7](final_report.md)) go in with items 1–2, before any held-out run.

With the demo on December 3, items 1–5 plus one training run and one held-out evaluation are realistic; item 6 is tight. The demo songs are played by the scripted player either way.
