#!/bin/bash
# Round 6 (2026-12-05), from the project root on the cluster (account from SBATCH_ACCOUNT):  bash slurm/submit_v6.sh
#   tier 1  dev at 2 ms physics (the two-hand scene's step) for every policy with song results:
#             v4+cue, v4+timing (42 1 2), v5 (42 1 2 3 4). Same changes, 3 s evaluation vs songs disagree;
#             is it the physics step?
#           v4+cue+chordout (level 2 with the on-cue reward)        seeds 42 1 2, scored on chordout and dev
#           chordout scores of v4 and v4+cue (the same changes, all chords seen)
#           held-out split, once, for v4, v4+cue, v4+timing (42 1 2) and v5 (42 1 2 3 4)
#   tier 2  v4 and v4+cue                                           seeds 3 4, scored on dev, train and held-out
#   tier 3  v4+outcome (chord_ok weight 7, no deadlines)            seeds 42 1 2, scored on dev and train
# Options: TIERS (default "1 2 3"), GPU (default v100), DRY=1 (print only).
set -euo pipefail
GPU="${GPU:-v100}"; IT=6000; TIERS="${TIERS:-1 2 3}"
mkdir -p logs
submit() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"; return; fi; sbatch --parsable "$@"; }
tier() { [[ " $TIERS " == *" $1 "* ]]; }

evaluate() {   # evaluate <after job or ""> <run> <variant> <split> [physics dt]
  local DEP="" ROLL=256 TIME=03:00:00 TAG=eval EXTRA="" E
  [ -n "$1" ] && DEP="--dependency=afterok:$1"
  [ "$4" = train ] && ROLL=64
  if [ -n "${5:-}" ]; then TIME=06:00:00; TAG=eval2ms; EXTRA=",PHYSICS_DT=$5"; fi
  E=$(submit $DEP --gpus-per-task="$GPU:1" --time="$TIME" --job-name="$TAG-$4-$2" \
      --export=ALL,RUN_NAME="$2",ITERATIONS="$IT",VARIANT="$3",SPLIT="$4",ROLLOUTS="$ROLL$EXTRA" slurm/fret_eval.sbatch)
  echo "  $TAG $4  $2  job $E"
}
fret() {       # fret <variant> <seed> <eval splits>
  local NAME="$1-s$2" J
  J=$(submit --gpus-per-task="$GPU:1" --time=20:00:00 --job-name="fret-$NAME" \
      --export=ALL,VARIANT="$1",RUN_NAME="$NAME",SEED="$2",ITERATIONS="$IT" slurm/fret_train.sbatch)
  echo "fret train  $NAME  job $J"
  for SPLIT in $3; do evaluate "$J" "$NAME" "$1" "$SPLIT"; done
}

if tier 1; then
  for S in 42 1 2; do for V in v4+cue v4+timing; do evaluate "" "$V-s$S" "$V" dev .002; done; done
  for S in 42 1 2 3 4; do evaluate "" "v5-s$S" v5 dev .002; done
  for S in 42 1 2; do fret v4+cue+chordout "$S" "chordout dev"; done
  for S in 42 1 2; do for V in v4 v4+cue; do evaluate "" "$V-s$S" "$V" chordout; done; done
  for S in 42 1 2; do for V in v4 v4+cue v4+timing; do evaluate "" "$V-s$S" "$V" heldout; done; done
  for S in 42 1 2 3 4; do evaluate "" "v5-s$S" v5 heldout; done
fi
if tier 2; then
  for S in 3 4; do for V in v4 v4+cue; do fret "$V" "$S" "dev train heldout"; done; done
fi
if tier 3; then
  for S in 42 1 2; do fret v4+outcome "$S" "dev train"; done
fi
