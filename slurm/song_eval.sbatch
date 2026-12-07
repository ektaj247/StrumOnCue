#!/bin/bash
#SBATCH --job-name=song-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Set your Slurm allocation once per shell: export SBATCH_ACCOUNT=<account>
# Level 5: both hands in one scene play the four song excerpts (scripts/rl_song.py; bars as in
# scripts/rl_strum_report.py EXCERPTS, each about 7 s). Submit from the project root. Each hand is a checkpoint,
# a run name (the newest run folder with that name, its last checkpoint), or 'scripted':
#   sbatch --export=ALL,FRET_RUN=v4+timing-s42,FRET_ITERATIONS=6000,FRET_VARIANT=v4+timing,\
#STRUM_RUN=strum-v2-ref-s42,STRUM_ITERATIONS=6000,STRUM_VARIANT=strum-v2-ref,TAG=v4t-v2ref-s42 slurm/song_eval.sbatch
#   FRET_CKPT / STRUM_CKPT give a checkpoint path instead; FRET_RUN=scripted or STRUM_RUN=scripted for a stand-in.
# Output: outputs/rl-song-<TAG>-<song>-<job id>/ (summary.json), and one table line per song at the end of the log.

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the project root}"
PY="$PROJECT_DIR/external/mjlab_hand/.venv/bin/python"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR"

resolve() {   # resolve <run name|scripted> <experiment folder> <iterations>
  if [ "$1" = "scripted" ]; then echo scripted; return; fi
  echo "$(ls -d logs/rsl_rl/"$2"/*_"$1" | tail -1)/model_$(( $3 - 1 )).pt"
}
FRET="${FRET_CKPT:-$(resolve "${FRET_RUN:?Set FRET_RUN or FRET_CKPT}" strum_fret "${FRET_ITERATIONS:-3000}")}"
STRUM="${STRUM_CKPT:-$(resolve "${STRUM_RUN:?Set STRUM_RUN or STRUM_CKPT}" strum_strum "${STRUM_ITERATIONS:-2000}")}"
TAG="${TAG:-song}"
echo "host: $(hostname)   commit: $(git rev-parse --short HEAD)   start: $(date)"
echo "fret: $FRET (${FRET_VARIANT:-v2})   strum: $STRUM (${STRUM_VARIANT:-strum})"

for SONG_BARS in riptide:4 viva-la-vida:2 fly-me-to-the-moon:3 stand-by-me:3; do
  SONG="${SONG_BARS%%:*}"; BARS="${SONG_BARS##*:}"
  OUT="outputs/rl-song-$TAG-$SONG-$SLURM_JOB_ID"
  "$PY" scripts/rl_song.py "$SONG" --cycles "$BARS" --rollouts "${ROLLOUTS:-16}" \
    --fret "$FRET" --fret-variant "${FRET_VARIANT:-v2}" --strum "$STRUM" --strum-variant "${STRUM_VARIANT:-strum}" \
    --output "$OUT" > "$OUT.log" 2>&1 || { echo "$SONG failed, see $OUT.log"; tail -20 "$OUT.log"; continue; }
done
echo "| song | song F1 | rhythm F1 | chord at stroke |"
for f in outputs/rl-song-"$TAG"-*-"$SLURM_JOB_ID"/summary.json; do
  "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print(f\"| {sys.argv[1].split('/')[1]} | {s['song_f1']:.3f} | {s['rhythm_f1']:.3f} | {s['chord_at_stroke']:.3f} |\")" "$f"
done
echo "end: $(date)"
