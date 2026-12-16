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
# GPU preflight: if this node's GPUs are not usable, fail in seconds instead of after the dataset
# preprocessing, so that Determined restarts the trial on another node. (This script is sourced, so
# exit 1 aborts the container.)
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

# NCCL settings for FSDP + GradCache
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
# FSDP via Accelerate environment variables. The job is launched with determined.launch.torch_distributed,
# not `accelerate launch`, so the trainer's Accelerator() reads its FSDP plugin from these variables.
# They mirror accelerate_config_fsdp_multinode.yaml: FULL_SHARD across all 32 GPUs.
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
# Activation checkpointing comes from the trainer argument gradient_checkpointing=True. Setting
# FSDP activation checkpointing as well makes the HF Trainer raise a ValueError (both may not be set).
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
# PREEMPTION-SAFE CHECKPOINTING
# =============================================================================
# A fixed output folder with --continue_from == --output_dir: a fresh launch starts from the base
# model, a restart after preemption resumes from the newest checkpoint in the same folder.
OUTPUT_DIR="${RDR_OUTPUT_DIR:-$RDR_WORKSPACE/models/${run_name}}"
CONTINUE_FROM="$OUTPUT_DIR"
if ls "$OUTPUT_DIR"/checkpoint-* >/dev/null 2>&1; then
    echo "🔄 Existing checkpoints in $OUTPUT_DIR -> will AUTO-RESUME"
else
    echo "🆕 Fresh run -> $OUTPUT_DIR"
fi

# Batch size. The trainer uses per_device_train_batch_size as the GradCache chunk size and keeps the
# effective batch at per_device x gradient accumulation x world size = 4 x 16 x 32 = 2048 (with RRW's
# 4,749,724 rows: 2,319 optimizer steps). A chunk of 4 keeps the peak activation memory of the
# 4096-token context states within an 80 GB GPU.
PER_DEVICE_BATCH=4
GRAD_ACCUM=16      # gc_chunk(4) x GAS(16) x 32 GPUs = 2048 effective

# LR schedule: warmup_stable_decay, sized to the dataset length at launch; 10% linear warmup to the
# peak LR of 1e-5. (WARMUP_STEPS_OVERRIDE sets an absolute warmup length instead.)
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
    # the training set stays memory-mapped (Arrow) and is tokenized on the fly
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
    # a persistent checkpoint every 50 steps
    --save_steps 50
    --persistent_checkpoint_steps 50
    # keep the newest 3 checkpoints (an 8B checkpoint with optimizer state is about 90 GB)
    --save_total_limit 3
    # the optimizer state (about 60 GB) only in the newest 2 checkpoints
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
    # 1 positive + 1 hard negative: the multi-hop rows of RRW (about 43%) have no second hard negative,
    # and train_group_size 3 would drop them. In-batch and cross-device negatives add the rest.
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
    # pass the argument array to the per-node launcher
    export RUN_ARGS_DUMP
    RUN_ARGS_DUMP="$(declare -p RUN_ARGS)"
fi

echo "RUN_ARGS prepared with ${#RUN_ARGS[@]} arguments"
