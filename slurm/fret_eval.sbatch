#!/bin/bash
#SBATCH --job-name=fret-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Set your Slurm allocation once per shell: export SBATCH_ACCOUNT=<account>
# Score a checkpoint on one split. Submit from the project root:
#   sbatch --export=ALL,CHECKPOINT=logs/rsl_rl/strum_fret/<run>/model_2999.pt,SPLIT=dev slurm/fret_eval.sbatch
#   ROLLOUTS sets rollouts per change (default 256); for SPLIT=train, ROLLOUTS=64 keeps it short.
# SPLIT=dev scores the 66 development changes (as often as needed while tuning).
# SPLIT=heldout scores the 66 final held-out changes: run it once, only after
# the training setup is frozen. The train split (518 changes) takes longest. SPLIT=chordout scores the changes
# into and out of the chords v3-chordout never saw.
#   VARIANT: the condition the checkpoint was trained in (default v2); it must match, or the policy's inputs differ.
#   SHIFT_MM: move the ukulele without telling the policy, "x y z" in mm, e.g. SHIFT_MM="0 2 0" (2 mm across).
#   PHYSICS_DT: physics step in s (policy step stays 20 ms), e.g. PHYSICS_DT=0.002 as in the two-hand scene.
#   DEADLINE_MS: v3-timing only, the strum deadline the policy is told for every change, e.g. DEADLINE_MS=114.

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project root}"
PY="$PROJECT_DIR/external/mjlab_hand/.venv/bin/python"
SPLIT="${SPLIT:-train}"

export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled

cd "$PROJECT_DIR"
# Or RUN_NAME (+ ITERATIONS, default 3000): the last checkpoint of the newest run folder with that name, so an eval can
# be queued behind its training job (slurm/submit_v4.sh).
if [ -z "${CHECKPOINT:-}" ] && [ -n "${RUN_NAME:-}" ]; then
  RUN_DIR=$(ls -d logs/rsl_rl/strum_fret/*_"$RUN_NAME" | tail -1)
  CHECKPOINT="$RUN_DIR/model_$(( ${ITERATIONS:-3000} - 1 )).pt"
fi
echo "host: $(hostname)   commit: $(git rev-parse --short HEAD)   checkpoint: ${CHECKPOINT:?Set CHECKPOINT or RUN_NAME}"

"$PY" scripts/rl_eval.py --checkpoint "$CHECKPOINT" --split "$SPLIT" --rollouts "${ROLLOUTS:-256}" \
  --variant "${VARIANT:-v2}" --shift-mm ${SHIFT_MM:-0 0 0} ${PHYSICS_DT:+--physics-dt "$PHYSICS_DT"} ${DEADLINE_MS:+--deadline-ms "$DEADLINE_MS"} \
  --output "outputs/rl-eval-$SPLIT-${RUN_NAME:+$RUN_NAME-}$SLURM_JOB_ID"
