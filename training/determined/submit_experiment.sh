#!/bin/bash
# Submit the RDR-8B training experiment (experiment.yaml)

cd "$(dirname "$0")"
source ./setup_det_env.sh

echo ""
echo "🚀 Submitting the RDR-8B training experiment..."
echo ""

det experiment create experiment.yaml .
