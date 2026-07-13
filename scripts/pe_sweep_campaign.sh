#!/usr/bin/env bash
# P/E cycle sweep to locate the QLC retention cliff (Phase 3).
# At each checkpoint: precondition to the target wear, then run a bounded
# hardware discovery pass with an endurance budget, and archive results.
#
#   sudo scripts/pe_sweep_campaign.sh /dev/nvme0n1 /dev/nvme0 runs/<sim_run>/best/best_model
#
# WARNING: consumes drive endurance across the whole sweep. Budget accordingly —
# reaching PE=150 on a QLC drive is near its rated end of life.
set -euo pipefail

DEVICE="${1:?usage: pe_sweep_campaign.sh <dev> <ctrl> <model>}"
CTRL="${2:?controller node, e.g. /dev/nvme0}"
MODEL="${3:?sim-trained model path}"
PY="./.venv/bin/python"

# Checkpoints in P/E cycles. Each step's delta drives one precondition burst.
CHECKPOINTS=(0 50 80 100 120 150)
PREV=0
BUDGET_PER_CHECKPOINT=3   # P/E cycles the discovery pass may spend at each point

for PE in "${CHECKPOINTS[@]}"; do
    DELTA=$(( PE - PREV ))
    echo "==================================================="
    echo " Checkpoint PE=${PE}  (precondition +${DELTA} passes)"
    echo "==================================================="
    if [ "${DELTA}" -gt 0 ]; then
        sudo scripts/precondition.sh "${DEVICE}" "${DELTA}"
    fi
    sudo "${PY}" run_hardware.py discover \
        --device "${DEVICE}" --device-ctrl "${CTRL}" \
        --model "${MODEL}" --budget-pe "${BUDGET_PER_CHECKPOINT}" \
        --pe-rated 150 --outdir "runs/pe_sweep/PE_${PE}" \
        --i-understand-this-erases-the-drive || echo "  (checkpoint ${PE} ended on failure/budget)"
    PREV="${PE}"
done

echo "Sweep complete. Compare failure_trajectories.json across runs/pe_sweep/PE_* "
echo "to locate the P/E count where UECC/RETENTION_CLIFF rates spike."
