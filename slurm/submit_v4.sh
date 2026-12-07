#!/bin/bash
# Submit the v4 round (2026-12-04) from the project root on the cluster (account from SBATCH_ACCOUNT):  bash slurm/submit_v4.sh
# Everything is learned with the whole action (no residual):
#   fretting  v4            assign + posture + adaptive chord curriculum           6000 iterations, seeds 42 1 2
#             v4+timing     the same + time to the next strum (for songs)          6000
#             v4+chordout   v4 trained without Em7, Csus4, G, Dm (level 2)         6000
#             v3-assign+posture  control at the same length (credits the curriculum) 6000
#   strumming strum-v2      whole motion, new shaping, training-only early stop    6000 iterations, seeds 42 1 2
#             strum-v2-ref  the same + the plan's next 80 ms as an input           6000
# Each fretting run gets a dev evaluation queued behind it (v4 and v4+timing also train; v4+chordout chordout);
# strum_train.sbatch scores train and dev itself. Song evaluations (level 5, both learned hands) wait for the
# fretting v4+timing and strumming runs of the same seed.
# Options: GPU=a40|a100|l40s|v100 (default a40), SEEDS="42 1 2", FRET_IT=6000, STRUM_IT=6000, DRY=1 (print only).
set -euo pipefail
GPU="${GPU:-a40}"; SEEDS="${SEEDS:-42 1 2}"; FRET_IT="${FRET_IT:-6000}"; STRUM_IT="${STRUM_IT:-6000}"
mkdir -p logs
submit() {   # submit <sbatch args...>; prints the job id
  if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"; return; fi
  sbatch --parsable "$@"
}
declare -A FRET_JOB STRUM_JOB
for SEED in $SEEDS; do
  for V in v4 v4+timing v4+chordout v3-assign+posture; do
    NAME="$V-s$SEED"
    J=$(submit --gpus-per-task="$GPU:1" --time=20:00:00 --job-name="fret-$NAME" \
        --export=ALL,VARIANT="$V",RUN_NAME="$NAME",SEED="$SEED",ITERATIONS="$FRET_IT" slurm/fret_train.sbatch)
    FRET_JOB[$NAME]=$J
    echo "fret train   $NAME  job $J"
    SPLITS="dev"
    case "$V" in v4|v4+timing) SPLITS="dev train" ;; v4+chordout) SPLITS="dev chordout" ;; esac
    for SPLIT in $SPLITS; do
      ROLL=256; [ "$SPLIT" = train ] && ROLL=64
      E=$(submit --dependency=afterok:"$J" --gpus-per-task="$GPU:1" --time=03:00:00 --job-name="eval-$SPLIT-$NAME" \
          --export=ALL,RUN_NAME="$NAME",ITERATIONS="$FRET_IT",VARIANT="$V",SPLIT="$SPLIT",ROLLOUTS="$ROLL" slurm/fret_eval.sbatch)
      echo "  eval $SPLIT  job $E"
    done
  done
  for V in strum-v2 strum-v2-ref; do
    NAME="$V-s$SEED"
    J=$(submit --gpus-per-task="$GPU:1" --time=20:00:00 --job-name="strum-$NAME" \
        --export=ALL,VARIANT="$V",RUN_NAME="$NAME",SEED="$SEED",ITERATIONS="$STRUM_IT" slurm/strum_train.sbatch)
    STRUM_JOB[$NAME]=$J
    echo "strum train  $NAME  job $J (scores train and dev at the end)"
  done
  for SV in strum-v2 strum-v2-ref; do
    TAG="v4t-$SV-s$SEED"
    S=$(submit --dependency=afterok:"${FRET_JOB[v4+timing-s$SEED]}":"${STRUM_JOB[$SV-s$SEED]}" --gpus-per-task="$GPU:1" \
        --job-name="song-$TAG" --export=ALL,FRET_RUN="v4+timing-s$SEED",FRET_ITERATIONS="$FRET_IT",FRET_VARIANT=v4+timing,STRUM_RUN="$SV-s$SEED",STRUM_ITERATIONS="$STRUM_IT",STRUM_VARIANT="$SV",TAG="$TAG" \
        slurm/song_eval.sbatch)
    echo "song eval    $TAG  job $S (both learned hands)"
  done
done
