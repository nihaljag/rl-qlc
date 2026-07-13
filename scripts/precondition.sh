#!/usr/bin/env bash
# Precondition a drive to a target fill / wear state before a discovery run.
# Full-drive sequential write = ~1 P/E cycle. Repeat to reach a P/E checkpoint.
#
#   sudo scripts/precondition.sh /dev/nvme0n1 <full_fill_passes>
#
# WARNING: erases the drive. Sacrificial validation drive only.
set -euo pipefail

DEVICE="${1:?usage: precondition.sh /dev/nvmeXn1 <passes>}"
PASSES="${2:-1}"

# Refuse if mounted.
if grep -q "^${DEVICE}" /proc/mounts; then
    echo "REFUSING: ${DEVICE} is mounted." >&2
    exit 1
fi

echo "Preconditioning ${DEVICE}: ${PASSES} full sequential-write pass(es)."
for i in $(seq 1 "${PASSES}"); do
    echo "  pass ${i}/${PASSES} ..."
    fio --filename="${DEVICE}" --name=precond \
        --rw=write --bs=128k --iodepth=32 --ioengine=io_uring \
        --direct=1 --group_reporting --output-format=normal \
        --size=100% >/dev/null
done

echo "Done. Current wear:"
nvme smart-log "${DEVICE%n[0-9]}" 2>/dev/null | grep -Ei "percent_used|available_spare|data_units_written" || \
    nvme smart-log "${DEVICE}" | grep -Ei "percent_used|available_spare|data_units_written" || true
