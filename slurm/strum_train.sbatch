#!/bin/bash
#SBATCH --job-name=strum-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Set your Slurm allocation once per shell: export SBATCH_ACCOUNT=<account>
# Train the strumming policy on the training (pattern, tempo) pairs, then score the last checkpoint on the training
# and development pairs. Submit from the project root. Optional overrides:
#   sbatch --export=ALL,ITERATIONS=20,NUM_ENVS=1024,RUN_NAME=smoke slurm/strum_train.sbatch
#   sbatch --export=ALL,RUN_NAME=strum-s42,SEED=42 slurm/strum_train.sbatch
#   VARIANT picks the condition (strum/rl_strum/env_cfg.py, VARIANTS); default strum:
#   sbatch --export=ALL,VARIANT=strum-shift,RUN_NAME=strum-shift-s42,SEED=42 slurm/strum_train.sbatch
#   strum-v2 / strum-v2-ref (whole motion, new shaping): see slurm/submit_v4.sh

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project root}"
PY="$PROJECT_DIR/external/mjlab_hand/.venv/bin/python"

export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="$PROJECT_DIR/outputs/wandb"
mkdir -p "$WANDB_DIR"

cd "$PROJECT_DIR"
echo "host: $(hostname)   commit: $(git rev-parse --short HEAD)   start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Stop here if note detection is broken on this machine: the scripted strummer, replayed through the policy's
# actions, must play its notes.
VARIANT="${VARIANT:-strum}"
TASK="Strum-Strum-Shadow"
[ "$VARIANT" != "strum" ] && TASK="Strum-Strum-Shadow-${VARIANT#strum-}"
echo "variant: $VARIANT   task: $TASK"
"$PY" scripts/rl_strum_selfcheck.py --variant "$VARIANT"
# strum-v2 variants: the scripted replay must not trip the training-only early stop (scripts/rl_strum_shaping_check.py).
case "$VARIANT" in strum-v2*|strum-v3*) "$PY" scripts/rl_strum_shaping_check.py --variant "$VARIANT" ;; esac

RUN_NAME="${RUN_NAME:-strum-pilot}"
ITERATIONS="${ITERATIONS:-2000}"
"$PY" scripts/rl_train.py "$TASK" \
  --env.scene.num-envs "${NUM_ENVS:-4096}" \
  --agent.max-iterations "$ITERATIONS" \
  --agent.seed "${SEED:-42}" \
  --agent.run-name "$RUN_NAME"

RUN_DIR=$(ls -d logs/rsl_rl/strum_strum/*_"$RUN_NAME" | tail -1)
CHECKPOINT="$RUN_DIR/model_$((ITERATIONS - 1)).pt"
for SPLIT in train dev; do
  "$PY" scripts/rl_strum_eval.py --checkpoint "$CHECKPOINT" --split "$SPLIT" --variant "$VARIANT" \
    --output "outputs/rl-strum-eval-$SPLIT-${SLURM_JOB_ID}"
done

echo "end: $(date)"
