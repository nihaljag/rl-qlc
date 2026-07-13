# RL-QLC — Compound Failure Discovery for QLC Consumer NVMe SSDs

RL agent that learns multi-step stress recipes which drive a QLC consumer NVMe
SSD into compound cross-domain failure states — firmware asserts, silent data
corruption, timeout cascades — before the product ships. Trains in a causal
simulator (any OS, no hardware); runs the trained policy on a **real drive** via
an interchangeable hardware backend (Linux).

Docs:
- **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** — plan, phase status, and the
  rationale for every deviation from `RL_QLC_NVMe_Implementation_Spec.md` v3.0.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — how sim and hardware share one policy.
- **[docs/HARDWARE_SETUP.md](docs/HARDWARE_SETUP.md)** — Ubuntu runbook (⚠️ erases the drive).
- **[CLAUDE.md](CLAUDE.md)** — how to work on this codebase without breaking its invariants.

## Layout

```
ssd_rl/
  actions.py      32 discrete stress actions (spec §6)
  simulator.py    Causal QLC SSD model — SLC cache, thermal, GC backlog,
                  disturb, retention cliff, latent silent corruption
  env.py          Gymnasium env: Box(28) obs / Discrete(32) actions (spec §5)
  rewards.py      Edge-triggered 3-domain reward with repeat decay
  claims.py       RMA field-return data -> field-impact reward weights
  failure_logger.py, callbacks.py, config.py
train.py          PPO / RecurrentPPO training entry point
evaluate.py       Trained-vs-random failure discovery comparison
tests/            Env contract + causality gate + claims tests
data/example_claims.csv   Expected RMA export schema (replace with real data)
```

## Quick start (Windows or Linux, no hardware needed)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# Run the test suite (includes the causality gate)
.venv\Scripts\python -m pytest tests -q

# Train on a worn drive checkpoint (P/E = 100) with claims-weighted rewards
.venv\Scripts\python train.py --timesteps 50000 --pe-cycles 100 --claims data/example_claims.csv

# Compare against random search
.venv\Scripts\python evaluate.py --model runs/<run_id>/final_model --pe-cycles 100

# TensorBoard
.venv\Scripts\tensorboard --logdir runs
```

## The causal chains the agent must learn

1. **GC stall -> timeout -> firmware assert**: fill the drive, exhaust the SLC
   cache, keep writes coming until the GC backlog stalls the media, then hit it
   with a QD1024 burst while hot or heavily worn.
2. **Read disturb -> ECC load -> latency breach**: repeated reads accumulate
   disturb (worse at high P/E), consuming the LDPC budget over several steps.
3. **Throttle -> interrupted SLC fold -> silent corruption**: thermal throttle
   during a fold sets a *latent* inconsistency — only surfaced by a later
   verify/compare action. No verify, no reward: the agent learns to check.
4. **Retention cliff**: ECC demand jumps non-linearly at high P/E × temperature.

The test suite enforces that these chains are causal, not noise
(`tests/test_simulator_causality.py`). If those tests pass, RL training on the
simulator is meaningful; if they fail, fix the simulator before training.

## Using real RMA claims data

Export claims to CSV matching `data/example_claims.csv`
(`claim_id,date,drive_model,firmware_rev,failure_code,symptom,severity,qty`),
extend `ssd_rl/claims.py::FAILURE_CODE_MAP` for your failure-code vocabulary,
and pass `--claims your_export.csv` to `train.py`. Reward weights scale from
0.5× (never seen in field) to 2× (dominant warranty cost).

## Running on real hardware (Ubuntu 26)

> ⚠️ The hardware path **erases the target drive**. Dedicated sacrificial
> validation drive only. Full runbook: [docs/HARDWARE_SETUP.md](docs/HARDWARE_SETUP.md).

```bash
sudo bash scripts/setup_ubuntu.sh                 # tools + venv + sim tests
sudo nvme list                                    # find the sacrificial drive

# 1) confirm telemetry flows (low stress, but still writes to the raw device)
sudo ./.venv/bin/python run_hardware.py smoke \
    --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
    --i-understand-this-erases-the-drive

# 2) drive it toward failure with a sim-trained policy, capped by endurance
sudo ./.venv/bin/python run_hardware.py discover \
    --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
    --model runs/<sim_run>/best/best_model --budget-pe 5 \
    --i-understand-this-erases-the-drive

# 3) reproduce a captured failure deterministically
sudo ./.venv/bin/python replay.py \
    --device /dev/nvmeXn1 --device-ctrl /dev/nvmeX \
    --trajectory runs/hw_<ts>/bug_CSTS_ASSERT_<ts>.json \
    --i-understand-this-erases-the-drive
```

The same 28-dim policy runs in both simulation and hardware — only the backend
changes. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
