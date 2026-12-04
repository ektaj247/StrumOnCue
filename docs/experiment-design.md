# RL experiment: design, running on CARC, and evaluation

How the RL experiment is defined, how it runs on CARC, how results come back and how they are scored. Task details are in [rl-fretting.md](rl-fretting.md); the strumming hand trains the same way with `slurm/strum_train.sbatch` ([rl-strumming.md](rl-strumming.md)).

## 1. The experiment

A policy controls the fretting hand's fingers. It is given a target chord and must press it: the right string in the right fret, with nothing else touching. While it holds one chord, the target switches to another. It trains on some chord changes and is tested on changes it never practised, next to the scripted player, which can make every change. The question is whether a learned policy can reach a specified multi-finger contact configuration, and whether that carries over to changes it never trained on. A deadline from the strum is not part of the RL task yet (section 7).

## 2. The parts

| Part | What it is | Where |
|---|---|---|
| Hand and ukulele | Left Shadow Hand in the human-like grip; ukulele fixed in space | [strum/rl/scene.py](../strum/rl/scene.py) |
| Chord table | Per chord: target frets, which finger goes where, settled pose, holding command, fingertip positions | [assets/rl_chords_v2.json](../assets/rl_chords_v2.json), made by `python -m strum.rl_table export` |
| Actions | 12 numbers at 50 Hz: targets for each finger's sideways, base and coupled outer joints. The arm, wrist and thumb move to the target chord's calibrated placement | [strum/rl/mdp.py](../strum/rl/mdp.py) |
| Observations | Joint angles and speeds, fingertip positions, last action, target as the fret per string. No finger assignment | same |
| Command | 9 s episodes from a held chord; the target switches every 2.5 to 3.5 s, among training changes only | same |
| Reward | Reaching at two scales, unused fingers clear, correct contacts, a bonus for the whole chord clean, penalties for unwanted force and jerky actions | [rl-fretting.md](rl-fretting.md) |
| Split | 518 training, 66 development, 66 held-out changes, matched by structure | [manifests/rl_split_v2.json](../manifests/rl_split_v2.json) |

## 3. What goes to CARC

CARC gets the code and the chord table through Git, and jobs start with Slurm.

**Once:** clone with the submodule (the Shadow Hand model), create the Python environment with mjlab at `external/mjlab_hand/.venv` (the job scripts expect that path), log in to Weights & Biases (project `strum-on-cue`) and run `mkdir -p logs`.

**Each run:** commit and push locally, `git pull` on CARC, then from the project root:

```bash
# 20-iteration smoke test on the debug queue
sbatch --partition=debug --time=00:30:00 --export=ALL,ITERATIONS=20,NUM_ENVS=1024,RUN_NAME=smoke slurm/fret_train.sbatch
# full run (defaults: 4096 environments, 3000 iterations, seed 42, one A40, 12 h limit)
sbatch --export=ALL,RUN_NAME=v2-s42,SEED=42 slurm/fret_train.sbatch
# score a checkpoint on the development changes
sbatch --export=ALL,CHECKPOINT=logs/rsl_rl/strum_fret/<run>/model_2999.pt,SPLIT=dev slurm/fret_eval.sbatch
# the training changes, with fewer rollouts per change to keep it short
sbatch --export=ALL,CHECKPOINT=logs/rsl_rl/strum_fret/<run>/model_2999.pt,SPLIT=train,ROLLOUTS=64 slurm/fret_eval.sbatch
```

Settings come in as environment variables (`NUM_ENVS`, `ITERATIONS`, `SEED`, `RUN_NAME`, `CHECKPOINT`, `SPLIT`, `ROLLOUTS`). Everything else (reward, observations, chords, split) is in the committed code, so the Git commit defines the experiment; every job log prints its commit hash.

## 4. How mjlab runs it

1. The job runs [scripts/rl_selfcheck.py](../scripts/rl_selfcheck.py) (contact bookkeeping checks) and stops if any fails.
2. [scripts/rl_train.py](../scripts/rl_train.py) imports `strum.rl`, which registers the tasks, and hands over to mjlab's `train` command.
3. mjlab builds 4096 copies of the hand and ukulele and simulates them in parallel on the GPU with MuJoCo Warp, physics every 4 ms and the policy every 5 physics steps (50 Hz).
4. PPO (rsl_rl): each iteration runs 24 policy steps in every copy (about 98,000 samples) and updates the network. 3000 iterations took 1 h 46 min on one A40 in Run 1.
5. Curves stream to W&B; checkpoints are saved as `logs/rsl_rl/strum_fret/<date_run>/model_<N>.pt`.

## 5. Getting results back

| What | Where | How |
|---|---|---|
| Training curves | W&B | browser, live |
| Job output and errors | `logs/fret-train-<jobid>.out` and `.err` on CARC | `scp`, or read there |
| Checkpoints | `logs/rsl_rl/strum_fret/<run>/model_N.pt` | the final one of each run is copied to `outputs/rl-checkpoints/<run>/` and committed, for local scoring, songs and videos |
| Evaluation | `outputs/rl-eval-<split>-<jobid>/summary.json` and `results.csv` | committed to Git (small); numbers go into the run log and the report |

Curves to watch: `Metrics/chord/transition_success`, `Metrics/chord/clean_success`, `Metrics/chord/hold_success`, `Episode_Reward/chord_ok`, `Episode_Reward/unwanted` and `Episode_Metrics/substep_unwanted`. Training metrics come from the exploring policy, so they sit below what `rl_eval.py` reports for the same checkpoint.

## 6. Evaluation

[scripts/rl_eval.py](../scripts/rl_eval.py) loads a checkpoint without exploration noise and runs 256 rollouts per chord change (64 is enough for the 518 training changes). Each rollout starts from the source chord and has 3 s to reach the target. Rollouts that end early count as failures.

- **Sound rule (main score):** every string sounds its target fret, unmuted, for 95% of the final second ([strum/sound_rule.py](../strum/sound_rule.py); `tests/test_sound_rule.py` checks it against the per-contact rule on 2,000 random cases). Four extra contact sensors read every hand contact with each string; they are added for evaluation only (`make_fret_env_cfg(sound=True)`), so training is unchanged.
- **Ready time:** from when the chord sounds right and stays right to the end of the period. Reported as the share of rollouts ready within each demo song's tightest window, from 114 ms (Riptide at 160 BPM) to 435 ms (Stand By Me), at 20 ms resolution.
- **Strict rule (second score):** held (correct for 95% of the final second) and clean (no unwanted contact at all), plus time to chord and per-finger diagnostics.
- **Splits:** development and training changes as often as needed; held-out changes once, after reward, observations and training length are frozen. Held-out results are reported next to their matched training changes.

**Tables.** `python scripts/rl_results.py outputs/rl-eval-* --markdown docs/rl-results.md --json outputs/rl-results.json` averages the seeds (± the spread between seeds) and splits every score by arm move, by number of moving fingers and by target chord, with the matched training changes beside the development and held-out ones.

The next benchmark (patterns, tempos and test factors) is drafted in [benchmark-v2.md](benchmark-v2.md).

## 7. Status and what is not in this round

Done for the human-like setup (2026-11-29 and 30): the RL scene uses the human-like grip with scripted arm placement; the frozen table is exported with frets up to 4; the 518 / 66 / 66 split is fixed; the Run 1 follow-up changes are in; evaluation scores the sound rule and ready time; three seeds are trained.

Not in this round:

- **Confirming final numbers in native MuJoCo**, which sees every contact (RL runs in MuJoCo Warp at 4 ms, calibration in native MuJoCo at 2 ms).
- **A timing stage**, where the policy is given the deadline from the strum. Comparing goal formats (a timeline of upcoming notes against chord labels) and songs played by the learned hand both depend on it.
- **Ideas from published work** ([research/published-work.md](research/published-work.md)).

The demo songs are played by the scripted player.
