# Hardware Setup & Operation (Ubuntu 26 + QLC NVMe)

This is the operational runbook for taking a real QLC consumer NVMe SSD to a
failure state under RL/policy control. Read all of it before the first run —
this harness **erases the target drive**.

> ⚠️ **Every hardware command here destroys all data on the target device.**
> Use a dedicated, sacrificial validation drive that is not mounted and is not
> the OS disk. The safety layer refuses obvious mistakes, but you own the
> device selection.

---

## 1. One-time setup

```bash
git clone <this repo> && cd rl-qlc
sudo bash scripts/setup_ubuntu.sh
```

This installs `nvme-cli`, `fio`, a Python venv, raises `fs.aio-max-nr` for
high-QD bursts, and runs the simulator test suite (no hardware touched).

## 2. Identify the sacrificial drive

```bash
sudo nvme list
lsblk -d -o NAME,MODEL,SERIAL,SIZE,MOUNTPOINT
```

Pick the QLC drive with **no mountpoint** that is **not** your OS disk. Note
its block device (`/dev/nvmeXn1`) and controller node (`/dev/nvmeX`). Record
the serial — you can pin the harness to it with `--serial-allowlist`.

## 3. Smoke test (confirms telemetry before spending endurance)

```bash
sudo ./.venv/bin/python run_hardware.py smoke \
    --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
    --i-understand-this-erases-the-drive
```

Runs a handful of gentle actions. You should see SMART temperature, spare, and
latency change step to step. If `csts` ever reads 1 here, stop — the drive is
already unstable. Smoke is low-stress but still writes to the raw device, so the
safety layer requires the destructive-consent flag here too — there is no
non-destructive hardware mode.

## 4. Discovery run (takes the drive toward failure)

```bash
sudo ./.venv/bin/python run_hardware.py discover \
    --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
    --model runs/<sim_run>/best/best_model \
    --budget-pe 5 \
    --i-understand-this-erases-the-drive
```

- `--model` loads a simulator-trained policy to *guide* the drive into compound
  failures far faster than random. Omit it for random search.
- `--budget-pe` caps how many P/E cycles this run may consume (see §6). The run
  halts when the budget is spent or a fatal failure (CSTS/UECC) terminates the
  episode.
- On each CRITICAL failure a bug report (JSON + Markdown) is written to
  `runs/hw_<ts>/` with the exact reproduction sequence and full device state.

## 5. Vendor telemetry (dims 14–19)

Without vendor log-page offsets, dims 14–19 (ECC budget, read retries, disturb,
SLC occupancy) are **SMART-derived proxies** and every step is flagged
`vendor_available=false`. Proxies keep the agent running but are not accurate
enough to localize the retention cliff.

To enable real vendor telemetry:
1. Get the log-page ID, length, and field byte-offsets from the SSIR firmware
   team.
2. Copy `data/vendor_config.example.json` → `data/vendor_config.json`, fill in
   offsets, set `"available": true`.
3. Pass `--vendor-config data/vendor_config.json` to `run_hardware.py`.

Validate offsets first with `nvme get-log /dev/nvmeX --log-id=0xCA --log-len=512 -b | xxd`.

## 6. Endurance budget — what "how much can you spend" means

QLC endurance is ~100–150 P/E cycles total. One full-drive write ≈ 1 P/E cycle.
A discovery run can burn several cycles quickly (fills + GC amplification). The
`EnduranceTracker` estimates consumed P/E from SMART `data_units_written`
deltas × WAF ÷ capacity and stops at `--budget-pe`. Plan the whole campaign's
budget up front:

| Activity | Rough P/E cost |
|---|---|
| One `smoke` run | < 0.1 |
| One `discover` run to first CSTS | 1–5 |
| Full P/E sweep to 150 | ≈ the drive's entire rated life |

Set per-run budgets so the drive survives the campaign you planned, not just
the current run.

## 7. Recovering a fatally-asserted controller

A CSTS.CFS=1 (firmware assert) makes the drive unresponsive; `fio`/`nvme` hang.
The harness watchdogs every command and, on assert, calls
`nvme reset` + `nvme ns-rescan` automatically. If the drive stays dark, a PCIe
rescan or host reboot is required:

```bash
echo 1 | sudo tee /sys/bus/pci/devices/<BDF>/remove
echo 1 | sudo tee /sys/bus/pci/rescan
```

## 8. Reproducing a captured failure

```bash
sudo ./.venv/bin/python replay.py \
    --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
    --trajectory runs/hw_<ts>/bug_CSTS_ASSERT_<ts>.json \
    --i-understand-this-erases-the-drive
```

Re-runs the exact recorded action sequence. Deterministic replay is the Phase 4
deliverable for firmware root-cause handoff.

## 9. P/E sweep campaign (retention cliff)

```bash
sudo bash scripts/pe_sweep_campaign.sh /dev/nvmeXn1 /dev/nvmeX runs/<sim_run>/best/best_model
```

Preconditions to each P/E checkpoint (0→50→80→100→120→150) and runs a bounded
discovery pass at each. Compare `failure_trajectories.json` across
`runs/pe_sweep/PE_*` to find where UECC/RETENTION_CLIFF rates spike. This
consumes most of a drive's life — use a drive you can sacrifice entirely.
