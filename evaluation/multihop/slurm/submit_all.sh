#!/usr/bin/env bash
set -euo pipefail

: "${RDR_EVAL_ROOT:?}" "${MODEL_TAG:?}" "${CHECKPOINT_STEP:?}" "${BASE_MODEL:?}"
HERE="$RDR_EVAL_ROOT/code/multihop/slurm"
CHECKPOINT="$RDR_EVAL_ROOT/checkpoints/$MODEL_TAG/checkpoint-$CHECKPOINT_STEP"
test -s "$CHECKPOINT/model.safetensors"

for dataset in musique fanoutqa browsecomp; do
  encode_job="$(sbatch --parsable --export="ALL,DATASET=$dataset" "$HERE/encode.sbatch")"
  eval_job="$(sbatch --parsable --dependency="afterok:$encode_job" \
    --export="ALL,DATASET=$dataset" "$HERE/evaluate.sbatch")"
  printf '%-12s encode=%s evaluate=%s\n' "$dataset" "$encode_job" "$eval_job"
  if [[ "$dataset" == musique ]]; then
    recovery_job="$(sbatch --parsable --dependency="afterok:$encode_job" \
      --export="ALL,DATASET=musique,SEARCH_MODE=recovery_ablation,RUN_VARIANT=recovery-ablation" \
      "$HERE/evaluate.sbatch")"
    printf '%-12s recovery-ablation=%s\n' "$dataset" "$recovery_job"
  fi
done
