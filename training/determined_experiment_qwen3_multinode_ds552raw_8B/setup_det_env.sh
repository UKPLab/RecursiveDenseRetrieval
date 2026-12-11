#!/bin/bash
# Determined client setup for submitting the experiment.
# Set DET_MASTER to your Determined master, e.g. export DET_MASTER=https://<master-host>:8080

: "${DET_MASTER:?set DET_MASTER to your Determined master URL}"
echo "DET_MASTER set to: $DET_MASTER"

# Log in once interactively if needed:  det user login --username <your-user>
if ! det user whoami >/dev/null 2>&1; then
  echo "⚠️  Not authenticated — run: det user login --username <your-user>"
fi
