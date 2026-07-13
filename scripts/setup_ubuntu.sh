#!/usr/bin/env bash
# One-time setup on the Ubuntu 26 test host.
# Installs system tools + a Python venv, then runs the sim smoke test.
set -euo pipefail

echo "== apt packages =="
sudo apt update
sudo apt install -y nvme-cli fio python3-venv python3-pip sysstat

echo "== io_uring / high-QD tuning =="
# QD=1024 bursts need a large async I/O ceiling.
echo 1048576 | sudo tee /proc/sys/fs/aio-max-nr >/dev/null || true

echo "== python venv =="
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt

echo "== versions =="
nvme version || true
fio --version || true
./.venv/bin/python -c "import gymnasium, stable_baselines3, torch; print('py deps OK')"

echo "== simulator smoke test (no hardware touched) =="
./.venv/bin/python -m pytest tests -q

cat <<'EOF'

Setup complete.

Identify your sacrificial drive:
    sudo nvme list
    lsblk -d -o NAME,MODEL,SERIAL,SIZE

Confirm it is NOT mounted and NOT the OS disk, then:
    sudo ./.venv/bin/python run_hardware.py smoke \
        --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
        --i-understand-this-erases-the-drive

Only after smoke passes, run discovery with an endurance budget:
    sudo ./.venv/bin/python run_hardware.py discover \
        --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
        --model runs/<sim_run>/best/best_model --budget-pe 5 \
        --i-understand-this-erases-the-drive
EOF
