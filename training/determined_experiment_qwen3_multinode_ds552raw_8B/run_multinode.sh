#!/bin/bash
# Multinode launcher for RDR-8B training (Qwen3-Embedding-8B on RRW, 32 GPUs).
# This script is sourced, not executed.
#
# Required environment variables (set them in experiment.yaml or before launching):
#   RDR_WORKSPACE    shared workspace visible on all nodes (code, caches, outputs)
#   RDR_PYTHON_ENV   prefix of the Python environment (contains bin/python)
#   RDR_TRAIN_DATA   the RRW training set, saved with datasets.save_to_disk
# Optional: RDR_OUTPUT_DIR (default: $RDR_WORKSPACE/models/$run_name), RUN_NAME, WANDB_RUN_ID.
: "${RDR_WORKSPACE:?set RDR_WORKSPACE}"
: "${RDR_PYTHON_ENV:?set RDR_PYTHON_ENV}"
: "${RDR_TRAIN_DATA:?set RDR_TRAIN_DATA}"

# Add the Python environment to PATH
export PATH="$RDR_PYTHON_ENV/bin:$PATH"
export PYTHONPATH="$RDR_WORKSPACE:$PYTHONPATH"

# ---------------------------------------------------------------------------
# FAST GPU PREFLIGHT (2026-07-19). If this node's GPUs aren't usable, FAIL IN
# SECONDS instead of after ~14 min of dataset preprocessing — so Determined
# restarts onto another node quickly. CAVEAT: the cluster's pre-container
# `nvidia-container-cli: detection error` hook aborts BEFORE this script runs,
# so this cannot catch that specific failure; it catches flaky/missing-GPU
# nodes whose container did start. (This script is sourced, so exit 1 aborts
# the container.)
# ---------------------------------------------------------------------------
if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "❌ PREFLIGHT FAIL: nvidia-smi broken on $(hostname) — bad GPU node, aborting fast"
    exit 1
fi
echo "✅ PREFLIGHT OK: $(nvidia-smi -L 2>/dev/null | wc -l) GPUs visible on $(hostname)"

# Hugging Face & Transformers cache on the shared workspace, so all nodes read the same
# Qwen3-Embedding-8B snapshot (download it once beforehand). OFFLINE so compute nodes never
# attempt a download.
export HF_HOME="$RDR_WORKSPACE/.hf_cache"
export HF_HUB_CACHE="$RDR_WORKSPACE/.hf_cache"
export TRANSFORMERS_CACHE="$RDR_WORKSPACE/.hf_cache"
export HF_DATASETS_CACHE="$RDR_WORKSPACE/.hf_cache/datasets"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="$RDR_WORKSPACE/.tmp"

# CUDA configuration
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
export CUDA_LAUNCH_BLOCKING=0

# NCCL settings - CRITICAL for GritLM FSDP + GradCache
# Increased timeout to handle variable-length batch processing
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=1800
export TORCH_NCCL_BLOCKING_WAIT=0
# Prevent timeout during long tokenization of variable-length batches
export NCCL_IB_TIMEOUT=24
export NCCL_IB_RETRY_CNT=13

# ============================================================================
# FSDP via Accelerate ENV VARS (2026-07-19 — THE fix for the 8B OOM).
# The trainer builds Accelerator() with NO fsdp_plugin and reads FSDP from
# accelerator.state.fsdp_plugin, which Accelerate only populates from these env
# vars (we launch via determined.launch.torch_distributed, NOT `accelerate
# launch`, so the accelerate YAML is never parsed). Without these the 8B model +
# AdamW is REPLICATED per GPU (~77 GiB, constant regardless of batch/seq → OOM).
# These mirror accelerate_config_fsdp_multinode.yaml → FULL_SHARD across all 32
# GPUs (~sharded params/opt ≈ a few GB/GPU) + activation checkpointing.
# ============================================================================
export ACCELERATE_USE_FSDP=true
export FSDP_SHARDING_STRATEGY=FULL_SHARD
export FSDP_AUTO_WRAP_POLICY=TRANSFORMER_BASED_WRAP
export FSDP_TRANSFORMER_CLS_TO_WRAP=Qwen3DecoderLayer
export FSDP_BACKWARD_PREFETCH=NO_PREFETCH
export FSDP_STATE_DICT_TYPE=FULL_STATE_DICT
export FSDP_OFFLOAD_PARAMS=false
export FSDP_USE_ORIG_PARAMS=true
export FSDP_SYNC_MODULE_STATES=true
# 2026-07-20 THE BUG: setting this =true together with the trainer's
# gradient_checkpointing=True makes HF Trainer.__init__ raise
# "ValueError: activation_checkpointing in FSDP config and gradient_checkpointing
# in training arg can't be set to True simultaneously" (transformers/trainer.py:463)
# -> all ranks crash at `trainer = Qwen3GradCacheTrainer(` -> exit 137 -> restart
# storm hits the flaky nvidia hook. This was the REAL, deterministic killer of
# every run (NOT host-RAM, NOT the cluster — 0 MemoryError/CUDA-OOM in logs).
# Earlier runs trained with gradient_checkpointing=True and FSDP-AC effectively OFF
# (accelerate YAML never parsed under torch_distributed). Keep AC via the HF arg.
export FSDP_ACTIVATION_CHECKPOINTING=false
export FSDP_CPU_RAM_EFFICIENT_LOADING=true   # only rank0 loads model to host RAM

# Other settings
export TOKENIZERS_PARALLELISM=false
export BF16=1

# WandB: log in with `wandb login` or set WANDB_API_KEY in the environment.
export WANDB_MODE=online
# RESUME=allow + a fixed run id: a restarted job continues the same W&B run; use a new id for a
# new run. Only global rank 0 calls wandb.init.
export WANDB_RESUME=allow
export WANDB_RUN_ID="${WANDB_RUN_ID:-rdr-8b-rrw}"

# HF specific settings
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

# =============================================================================
# TRAINING CONFIGURATION  —  RRW, Qwen3-Embedding-8B, LR 1e-5
# =============================================================================
run_name="${RUN_NAME:-Qwen3-Embedding-8B-RRW-2Neg-32GPU}"

# The RRW training set: 4,749,724 rows. The three document-side instruction fields
# (Document_Instruction, Hard_Negative_1/2_Instruction) are empty, so the trainer renders every
# passage RAW. Query and Query_Instruction (incl. the recovery and multi-hop task strings) are
# rendered as stored. The run auto-computes its LR schedule from the dataset length.
DATASET_PATH="$RDR_TRAIN_DATA"

# Model: Qwen3-Embedding-8B (instruction-following prior)
MODEL_NAME="Qwen/Qwen3-Embedding-8B"

# =============================================================================
# PREEMPTION-SAFE CHECKPOINTING (2026-07-18)
# =============================================================================
# STABLE output dir (NO timestamp) so that a Determined restart after preemption
# lands in the SAME folder. We pass --continue_from == --output_dir on EVERY
# launch: first run finds no checkpoint -> starts fresh; a restart finds the
# latest checkpoint (with optimizer state) and auto-resumes. Combined with
# max_restarts: 10 in experiment.yaml, a preemption loses at most the steps
# since the last persistent checkpoint (every 50 steps), not the whole run.
OUTPUT_DIR="${RDR_OUTPUT_DIR:-$RDR_WORKSPACE/models/${run_name}}"
CONTINUE_FROM="$OUTPUT_DIR"
if ls "$OUTPUT_DIR"/checkpoint-* >/dev/null 2>&1; then
    echo "🔄 Existing checkpoints in $OUTPUT_DIR -> will AUTO-RESUME"
else
    echo "🆕 Fresh run -> $OUTPUT_DIR"
fi

# Batch size (2026-07-19). The trainer repurposes per_device_train_batch_size as
# the GradCache CHUNK size (gc_chunk_size = original per_device) and pins the
# EFFECTIVE batch to per_device * GAS * world_size. First 32-GPU attempt used
# per_device=8 (gc_chunk=8) x GAS-default(8) x 32 = 2048 and OOM'd on the first
# step (A100 80GB full — the mixture has long context-injected sequences at
# 4096 tokens). FIX: halve the GradCache micro-batch to gc_chunk=4 (≈half the
# peak activation memory) and DOUBLE GAS to 16 so the product stays 64 →
# EFFECTIVE BATCH UNCHANGED = 4 * 16 * 32 = 2048. LR schedule (2108 steps) and
# LR 1e-5 are therefore unaffected; only peak memory drops.
PER_DEVICE_BATCH=4
GRAD_ACCUM=16      # gc_chunk(4) x GAS(16) x 32 GPUs = 2048 effective (FSDP now shards the 8B, so memory has headroom)

# LR Schedule: warmup_stable_decay, auto-sized to the FINAL dataset length.
# CHANGE 2026-07-18: peak LR 2e-5 -> 1e-5 (continuing from an already-good
# init; 2e-5 was too aggressive for the larger/harder mix). Warmup kept at
# the SAME RELATIVE length (10% linear) — auto-scales with total steps so the
# ramp-to-peak stays proportional; peak is just lower. (To instead hold the
# ABSOLUTE 488-step warmup of the old 10M run, set WARMUP_STEPS_OVERRIDE=488.)
LEARNING_RATE=1e-5
WARMUP_RATIO=0.1
LR_SCHEDULER="warmup_stable_decay"
MIN_LR_RATIO=0.0

# --- auto-compute steps from the actual merged dataset (runs at launch) ---
EFFECTIVE_BATCH=2048   # 4 per_device (GradCache chunk) x 16 accumulation x 32 GPUs
DATASET_SIZE=$("$RDR_PYTHON_ENV/bin/python" -c \
  "from datasets import load_from_disk; print(len(load_from_disk('$DATASET_PATH')))" 2>/dev/null || echo 0)
if [ "$DATASET_SIZE" -gt 0 ]; then
    TOTAL_STEPS=$(( DATASET_SIZE / EFFECTIVE_BATCH ))
    NUM_STABLE_STEPS=$(( TOTAL_STEPS * 70 / 100 ))
    NUM_DECAY_STEPS=$(( TOTAL_STEPS * 20 / 100 ))
    echo "📐 dataset=$DATASET_SIZE rows -> total_steps=$TOTAL_STEPS "\
         "(warmup 10% + stable $NUM_STABLE_STEPS + decay $NUM_DECAY_STEPS)"
else
    echo "⚠️  DATASET not found at $DATASET_PATH — merge it first. Using placeholder steps."
    NUM_STABLE_STEPS=1400   # placeholder (~2M/2048*0.7); recomputed once data exists
    NUM_DECAY_STEPS=400
fi

# Sequence lengths
QUERY_MAX_LEN=4096
PASSAGE_MAX_LEN=2048

RUN_ARGS=(
    --model_name_or_path "$MODEL_NAME"
    --output_dir "$OUTPUT_DIR"
    --train_data "$DATASET_PATH"
    # 2026-07-20: use PRE-TOKENIZED memory-mapped Arrow (loaded shared, not an
    # 8x-per-node Python list) — fixes the reproducible host-RAM SIGKILL (exit
    # 137) at trainer construction (~4.7M rows x 8 procs/node would need ~1.7TB of
    # host RAM). Memory-mapped => near-zero per-proc RAM.
    # (on-the-fly LAZY dataset via --train_data + patched ReasonIRDataset; no pre-tokenization)
    --do_train
    --num_train_epochs 1
    --per_device_train_batch_size $PER_DEVICE_BATCH
    --gradient_accumulation_steps $GRAD_ACCUM
    --learning_rate $LEARNING_RATE
    --weight_decay 0.01
    --lr_scheduler_type "$LR_SCHEDULER"
    --warmup_ratio $WARMUP_RATIO
    --lr_scheduler_kwargs "{\"num_stable_steps\": $NUM_STABLE_STEPS, \"num_decay_steps\": $NUM_DECAY_STEPS, \"min_lr_ratio\": $MIN_LR_RATIO}"
    --logging_steps 10
    # 2026-07-21: save every 50 (was 10). With persistent_checkpoint_steps=50 every
    # save is now a persistent checkpoint (no more emergency ones). Resuming from
    # step 200 => next checkpoint at 250.
    --save_steps 50
    --persistent_checkpoint_steps 50
    # 2026-07-21 DISK FIX: was 100 (=> up to 100 x ~90GB = 9TB!). That over-retention
    # is what filled the workspace quota at step ~210. Keep only the newest 3.
    --save_total_limit 3
    # keep the (60GB) optimizer state in the latest 2 checkpoints only -> always a
    # healthy resume point + one fallback, without paying 60GB on every retained ckpt.
    --optimizer_state_save_limit 2
    --seed 42
    --dataloader_drop_last
    --dataloader_num_workers 0
    --bf16
    --temperature 0.02
    --negatives_cross_device
    --pooling_method "lasttoken"
    --normalized
    --attn_implementation "flash_attention_2"
    --query_max_len $QUERY_MAX_LEN
    --passage_max_len $PASSAGE_MAX_LEN
    # CRITICAL (2026-07-18): group_size=2 (1 pos + 1 neg), NOT 3.
    # The multi-hop part of RRW (about 43% of the rows) is a 1-negative format
    # (Hard_Negative_2 empty for ALL rows). At group_size=3 the trainer drops
    # every row whose HN2 is empty -> it would silently delete the ENTIRE
    # multi-hop core. group_size=2 uses only HN1, so empty HN2 is a non-issue
    # and nothing is dropped. In-batch + cross-device negatives supply the rest.
    --train_group_size 2
    --use_harmonized_batching False
    --report_to "wandb"
    --logging_dir "./logs"
    --save_optimizer_state True
    --ddp_backend "nccl"
    --ddp_find_unused_parameters false
    --ddp_timeout 1800
)

# Add resume argument if CONTINUE_FROM is set
if [ -n "$CONTINUE_FROM" ]; then
    RUN_ARGS+=(--continue_from "$CONTINUE_FROM")
    echo "📍 Will resume from: $CONTINUE_FROM"
fi

echo "============================================================"
echo "🚀 RRW — Qwen3-Embedding-8B — LR 1e-5"
echo "============================================================"
echo "📊 Dataset: $DATASET_PATH  (rows: ${DATASET_SIZE:-unknown})"
echo "🤖 Model: $MODEL_NAME"
echo "📁 Output/Resume: $OUTPUT_DIR"
echo "🎯 Effective batch size: 2048 (4 per_device × 16 accumulation × 32 GPUs)"
echo "📈 LR: $LEARNING_RATE ($LR_SCHEDULER)  Warmup 10% | Stable $NUM_STABLE_STEPS | Decay $NUM_DECAY_STEPS"
echo "💾 Checkpoints: every 50 steps, keep 3 (preemption-safe auto-resume)"
echo "============================================================"

echo "mode is '$1'"

if [ "$1" = multinode ]; then
    # Export the args like colleague does
    export RUN_ARGS_DUMP
    RUN_ARGS_DUMP="$(declare -p RUN_ARGS)"
fi

echo "RUN_ARGS prepared with ${#RUN_ARGS[@]} arguments"
