#!/bin/bash
#SBATCH --job-name=fret-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Set your Slurm allocation once per shell: export SBATCH_ACCOUNT=<account>
# Train the chord-fretting policy on the training chord changes. Submit from the project root. Optional overrides:
#   sbatch --export=ALL,ITERATIONS=20,NUM_ENVS=1024,RUN_NAME=smoke slurm/fret_train.sbatch
#   VARIANT picks the experiment condition (strum/rl/env_cfg.py, VARIANTS; '+' combines); default v2:
#   sbatch --export=ALL,VARIANT=v3-touch,RUN_NAME=v3-touch-s42,SEED=42 slurm/fret_train.sbatch
#   RESUME_RUN continues a run folder under logs/rsl_rl/strum_fret/ for ITERATIONS more (v3-long):
#   sbatch --export=ALL,RESUME_RUN=<v2-s42 run folder>,ITERATIONS=3000,RUN_NAME=v3-long-s42,SEED=42 slurm/fret_train.sbatch
#   WIDEN_FROM continues a trained checkpoint in a variant with more inputs (level 3: + timing); WIDEN_FROM_VARIANT is
#   the variant it was trained in (scripts/rl_add_inputs.py):
#   sbatch --export=ALL,VARIANT=v3-touch+timing,WIDEN_FROM=logs/rsl_rl/strum_fret/<run>/model_2999.pt,WIDEN_FROM_VARIANT=v3-touch,ITERATIONS=1000,RUN_NAME=v3-touch+timing-s42,SEED=42 slurm/fret_train.sbatch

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

# Stop here if the contact bookkeeping is broken on this machine.
VARIANT="${VARIANT:-v2}"
TASK="Strum-Fret-Shadow"
[ "$VARIANT" != "v2" ] && TASK="Strum-Fret-Shadow-$VARIANT"
echo "variant: $VARIANT   task: $TASK"
"$PY" scripts/rl_selfcheck.py --variant "$VARIANT"

if [ -n "${WIDEN_FROM:-}" ]; then
  WIDENED=$("$PY" scripts/rl_add_inputs.py --checkpoint "$WIDEN_FROM" --from-variant "${WIDEN_FROM_VARIANT:?Set WIDEN_FROM_VARIANT}" \
    --to-variant "$VARIANT" --run-name "${RUN_NAME:-pilot}" | tee /dev/stderr | grep '^RESUME_RUN=')
  RESUME_RUN=$(echo "$WIDENED" | sed 's/RESUME_RUN=\([^ ]*\).*/\1/')
  RESUME_CHECKPOINT=$(echo "$WIDENED" | sed 's/.*RESUME_CHECKPOINT=//')
  echo "widened $WIDEN_FROM ($WIDEN_FROM_VARIANT) -> $RESUME_RUN/$RESUME_CHECKPOINT"
fi
RESUME=()
[ -n "${RESUME_RUN:-}" ] && RESUME=(--agent.resume True --agent.load-run "$RESUME_RUN" --agent.load-checkpoint "${RESUME_CHECKPOINT:-model_2999.pt}")
"$PY" scripts/rl_train.py "$TASK" \
  --env.scene.num-envs "${NUM_ENVS:-4096}" \
  --agent.max-iterations "${ITERATIONS:-3000}" \
  --agent.seed "${SEED:-42}" \
  --agent.run-name "${RUN_NAME:-pilot}" "${RESUME[@]}"

echo "end: $(date)"
