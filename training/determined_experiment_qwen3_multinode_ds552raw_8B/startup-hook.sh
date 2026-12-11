#!/bin/bash
# Startup hook of the training container (RDR_WORKSPACE and RDR_PYTHON_ENV come from experiment.yaml)

python write_bashrc.py
source .bashrc

# Install determined package in the conda env (needed for determined.launch.torch_distributed)
pip install determined --quiet

cd "$RDR_WORKSPACE"

echo "startup hook finished successfully"
