#!/usr/bin/env bash
# Parameterized checkpoint transfer from the training cluster to a Slurm cluster (remote-to-remote).
# Run on a machine that sees the source checkpoint (e.g. a shell on the training cluster).
#
# Fill in campaign.env first, then:
#   source campaigns/new_checkpoint/campaign.env
#   bash campaigns/new_checkpoint/transfer_checkpoint_to_slurm.sh

set -euo pipefail

: "${MODEL_TAG:?Set MODEL_TAG in campaign.env}"
: "${CHECKPOINT_STEP:?Set CHECKPOINT_STEP in campaign.env}"
: "${SOURCE_CHECKPOINT:?Set SOURCE_CHECKPOINT in campaign.env}"

: "${SLURM_REMOTE:?Set SLURM_REMOTE in campaign.env}"
: "${SLURM_SSH_KEY:?Set SLURM_SSH_KEY in campaign.env}"
REMOTE="$SLURM_REMOTE"
ROOT="${RDR_EVAL_ROOT:?Set RDR_EVAL_ROOT in campaign.env}"
DEST_CHECKPOINT="$ROOT/checkpoints/$MODEL_TAG/checkpoint-$CHECKPOINT_STEP"

KEY="$SLURM_SSH_KEY"
test -r "$KEY"
SSH_OPTS=(-i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new)

echo "=== preflight source ==="
test -s "$SOURCE_CHECKPOINT/model.safetensors"
find "$SOURCE_CHECKPOINT" -maxdepth 1 -type f -printf '%s %f\n' | sort
SRC_DIGEST="$(sha256sum "$SOURCE_CHECKPOINT/model.safetensors" | awk '{print $1}')"
echo "source sha256: $SRC_DIGEST"

echo "=== transfer -> $REMOTE:$DEST_CHECKPOINT (scp) ==="
PARENT="$(dirname "$DEST_CHECKPOINT")"
ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p '$PARENT'"
# Copy checkpoint-862/ as a whole dir (/. syntax is not supported on all scp builds).
scp "${SSH_OPTS[@]}" -r "$SOURCE_CHECKPOINT" "$REMOTE:$PARENT/"
test "$(basename "$SOURCE_CHECKPOINT")" = "checkpoint-$CHECKPOINT_STEP"

printf '%s  model.safetensors\n' "$SRC_DIGEST" | \
  ssh "${SSH_OPTS[@]}" "$REMOTE" \
  "cat > '$DEST_CHECKPOINT/model.safetensors.sha256'"
ssh "${SSH_OPTS[@]}" "$REMOTE" \
  "cd '$DEST_CHECKPOINT' && sha256sum -c model.safetensors.sha256"

echo "=== done ==="
echo "Slurm checkpoint: $DEST_CHECKPOINT"
