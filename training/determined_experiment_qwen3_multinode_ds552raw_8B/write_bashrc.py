# Write the .bashrc of the training container (Determined startup hook).
# Direct PATH modification instead of conda init (simpler, no base conda needed).
# RDR_PYTHON_ENV (environment prefix) and RDR_WORKSPACE (shared workspace) come from experiment.yaml.
import os

CONDA_ENV = os.environ["RDR_PYTHON_ENV"]
WORKSPACE = os.environ["RDR_WORKSPACE"]

with open("/run/determined/workdir/.bashrc", "w") as f:
    f.write(f"""
# Add conda environment bin to PATH (direct, no conda init needed)
export PATH={CONDA_ENV}/bin:$PATH

# Environment variables
export HF_HOME="{WORKSPACE}/.hf_cache"
export HF_HUB_CACHE="{WORKSPACE}/.hf_cache"
export TRANSFORMERS_CACHE="{WORKSPACE}/.hf_cache"
export HF_DATASETS_CACHE="{WORKSPACE}/.hf_cache/datasets"
export TMPDIR="{WORKSPACE}/.tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH={CONDA_ENV}/lib:$LD_LIBRARY_PATH
export PYTHONPATH={WORKSPACE}:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false
export BF16=1
# WandB mode set via run_multinode.sh
# export WANDB_DISABLED=true
# export WANDB_MODE=disabled

cd {WORKSPACE}
""")
print("Wrote to .bashrc")
