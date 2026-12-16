#!/bin/bash
# Wrapper script that runs INSIDE each distributed process
# This ensures conda environment is properly activated in EACH subprocess

# Clear the container's LD_LIBRARY_PATH which conflicts with conda PyTorch
unset LD_LIBRARY_PATH

# Set up conda environment
: "${RDR_PYTHON_ENV:?set RDR_PYTHON_ENV}"; : "${RDR_WORKSPACE:?set RDR_WORKSPACE}"
export CONDA_PREFIX="$RDR_PYTHON_ENV"
export PATH=$CONDA_PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib

# Set PYTHONPATH
export PYTHONPATH="$RDR_WORKSPACE:$PYTHONPATH"

# HuggingFace caches
export HF_HOME="$RDR_WORKSPACE/.hf_cache"
export HF_HUB_CACHE="$RDR_WORKSPACE/.hf_cache"
export TRANSFORMERS_CACHE="$RDR_WORKSPACE/.hf_cache"
export HF_DATASETS_CACHE="$RDR_WORKSPACE/.hf_cache/datasets"
export TMPDIR="$RDR_WORKSPACE/.tmp"

# Tell transformers that distributed is already initialized by determined
# The env vars MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE, LOCAL_RANK are set by determined
# Set a longer timeout for distributed initialization
export NCCL_TIMEOUT=300
export TORCH_DISTRIBUTED_DEBUG=DETAIL
echo "[Wrapper] Rank $RANK/$WORLD_SIZE starting on $(hostname) - MASTER=$MASTER_ADDR:$MASTER_PORT"

# Now run the actual training script with conda Python
exec $CONDA_PREFIX/bin/python "$@"

