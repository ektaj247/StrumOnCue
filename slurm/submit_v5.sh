#!/bin/bash
# Round 5 (2026-12-05), from the project root on the cluster (account from SBATCH_ACCOUNT):  bash slurm/submit_v5.sh
#   fretting  v5        v4+timing + chord changes every 1.2-3.5 s in training + on-cue reward doubled  seeds 42 1 2 3 4
#             v4+cue    v4 + deadlines and the on-cue reward, NOT told the time (control for level 3)  seeds 42 1 2
#   strumming strum-v3-ref  strum-v2-ref + dense reward for pressing the strings during mutes          seeds 42 1 2
# Queued behind them: dev and train evaluations of every fretting run; level-5 songs of every v5 seed with each
# existing strum-v2-ref seed (5 x 3) and with strum-v3-ref of the same seed (3); and one diagnostic: strum-v2 and
# strum-v2-ref with the scripted fretting hand (why strum-v2 fails in songs).
# Options: GPU (default v100), FRET_IT=6000, STRUM_IT=6000, DRY=1 (print only).
set -euo pipefail
GPU="${GPU:-v100}"; FRET_IT="${FRET_IT:-6000}"; STRUM_IT="${STRUM_IT:-6000}"
mkdir -p logs
submit() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"; return; fi; sbatch --parsable "$@"; }
declare -A FRET STRUM

fret() {   # fret <variant> <seed> <eval splits>
  local V=$1 S=$2 NAME="$1-s$2"
  FRET[$NAME]=$(submit --gpus-per-task="$GPU:1" --time=20:00:00 --job-name="fret-$NAME" \
      --export=ALL,VARIANT="$V",RUN_NAME="$NAME",SEED="$S",ITERATIONS="$FRET_IT" slurm/fret_train.sbatch)
  echo "fret train   $NAME  job ${FRET[$NAME]}"
  for SPLIT in $3; do
    local ROLL=256; [ "$SPLIT" = train ] && ROLL=64
    E=$(submit --dependency=afterok:"${FRET[$NAME]}" --gpus-per-task="$GPU:1" --time=03:00:00 --job-name="eval-$SPLIT-$NAME" \
        --export=ALL,RUN_NAME="$NAME",ITERATIONS="$FRET_IT",VARIANT="$V",SPLIT="$SPLIT",ROLLOUTS="$ROLL" slurm/fret_eval.sbatch)
    echo "  eval $SPLIT  job $E"
  done
}
song() {   # song <dependency> <fret run> <fret variant> <strum run> <strum variant> <strum iterations> <tag>
  local DEP=""; [ -n "$1" ] && DEP="--dependency=afterok:$1"
  S=$(submit $DEP --gpus-per-task="$GPU:1" --job-name="song-$7" \
      --export=ALL,FRET_RUN="$2",FRET_ITERATIONS="$FRET_IT",FRET_VARIANT="$3",STRUM_RUN="$4",STRUM_ITERATIONS="$6",STRUM_VARIANT="$5",TAG="$7" \
      slurm/song_eval.sbatch)
  echo "song eval    $7  job $S"
}

for S in 42 1 2 3 4; do fret v5 "$S" "dev train"; done
for S in 42 1 2; do fret v4+cue "$S" "dev train"; done
for S in 42 1 2; do
  NAME="strum-v3-ref-s$S"
  STRUM[$NAME]=$(submit --gpus-per-task="$GPU:1" --time=20:00:00 --job-name="strum-$NAME" \
      --export=ALL,VARIANT=strum-v3-ref,RUN_NAME="$NAME",SEED="$S",ITERATIONS="$STRUM_IT" slurm/strum_train.sbatch)
  echo "strum train  $NAME  job ${STRUM[$NAME]} (scores train and dev at the end)"
done

# Level 5: every v5 seed with each existing strum-v2-ref seed (6000 iterations, round 4), and with strum-v3-ref.
for F in 42 1 2 3 4; do for T in 42 1 2; do
  song "${FRET[v5-s$F]}" "v5-s$F" v5 "strum-v2-ref-s$T" strum-v2-ref 6000 "v5-s$F-v2ref-s$T"
done; done
for S in 42 1 2; do
  song "${FRET[v5-s$S]}:${STRUM[strum-v3-ref-s$S]}" "v5-s$S" v5 "strum-v3-ref-s$S" strum-v3-ref "$STRUM_IT" "v5-v3ref-s$S"
done

# Diagnostic (no training needed): both round-4 strumming hands with the scripted fretting hand.
for V in strum-v2 strum-v2-ref; do
  song "" scripted v2 "$V-s2" "$V" 6000 "diag-scriptedfret-$V-s2"
done
