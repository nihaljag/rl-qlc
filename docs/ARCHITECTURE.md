# Architecture

One RL stack, two interchangeable telemetry sources. The policy network, reward
function, observation layout, and failure logger are identical whether the
numbers come from the causal simulator or a real drive. That is the whole point
of the design — a policy trained in simulation runs on hardware unchanged.

## Data flow

```
                        ┌──────────────────────────────────────────┐
   action_id  ───────▶  │            SSDWorstCaseEnv (env.py)       │
                        │  - owns np_random, action bookkeeping     │
                        │  - _assemble_obs(): snapshot -> 28-dim     │  ◀── ONE obs
                        └──────────────────┬───────────────────────┘      code path
                                           │ backend.step(action_def)
                        ┌──────────────────▼───────────────────────┐
                        │              Backend (ABC)                │
                        │   reset() / step() -> StepOutcome         │
                        └──────┬──────────────────────────┬────────┘
                    (Phase 1)  │                          │  (Phase 3+)
              ┌────────────────▼──────┐      ┌────────────▼─────────────────────┐
              │  SimulatorBackend     │      │       HardwareBackend            │
              │  wraps QLCSSDSimulator│      │  FioRunner  -> real fio          │
              │  (causal physics)     │      │  Smart/Protocol/Vendor readers   │
              │  emits events itself  │      │  detect_events() from deltas     │
              └───────────────────────┘      │  safety.preflight + endurance    │
                                             └──────────────────────────────────┘
                                           │
                        ┌──────────────────▼───────────────────────┐
                        │   StepOutcome(snapshot, fio, events, ...)  │
                        └──────────────────┬───────────────────────┘
                                           │
              RewardComputer (edge-triggered)  +  FailureLogger  +  policy update
```

## The contract: `TelemetrySnapshot`

`backends/base.py` defines `TelemetrySnapshot` — physical-unit drive state whose
fields map 1:1 onto observation dims. Both backends produce it; the env's
`_assemble_obs` is the single place normalization happens. **To add an
observation signal:** add a field to `TelemetrySnapshot`, populate it in *both*
backends, and read it in `_assemble_obs`. Never normalize inside a backend.

## Events: emitted vs. detected

- **Simulator** emits taxonomy events directly from its physics (validated by
  `tests/test_simulator_causality.py`).
- **Hardware** reads raw telemetry and derives the same events by comparing this
  step's snapshot to the previous one (`backends/event_detect.py`).

Both are **edge-triggered** (fire on a transition, not while a condition
stands), matching the reward function's contract. The thresholds in
`event_detect.py` intentionally mirror the simulator's edge logic — if you tune
one, tune the other, or sim and hardware will disagree about what a failure is.

## Module map

| Path | Responsibility |
|---|---|
| `ssd_rl/actions.py` | 32 discrete stress actions (spec §6) |
| `ssd_rl/simulator.py` | Causal QLC model: SLC/thermal/GC/disturb/retention/fold |
| `ssd_rl/env.py` | Gymnasium env; obs assembly; termination |
| `ssd_rl/rewards.py` | Edge-triggered 3-domain reward; taxonomy tables |
| `ssd_rl/claims.py` | RMA field-return data → field-impact reward weights |
| `ssd_rl/backends/base.py` | `Backend` ABC, `TelemetrySnapshot`, `StepOutcome` |
| `ssd_rl/backends/simulator_backend.py` | Sim → snapshot adapter |
| `ssd_rl/backends/hardware_backend.py` | Real drive → snapshot + event detection |
| `ssd_rl/backends/event_detect.py` | Edge-triggered classifier from deltas |
| `ssd_rl/hw/shell.py` | Subprocess with watchdog; never raises |
| `ssd_rl/hw/smart_reader.py` | `nvme smart-log` + `parse_smart` |
| `ssd_rl/hw/protocol_reader.py` | CSTS/error-log/PS/reset + parsers |
| `ssd_rl/hw/vendor.py` | Vendor log-page map for dims 14–19 |
| `ssd_rl/hw/fio_runner.py` | fio command build/run/parse; verify; watchdog |
| `ssd_rl/hw/safety.py` | Device guards (mount/root/consent/allowlist) |
| `ssd_rl/hw/endurance.py` | P/E budget tracker |
| `ssd_rl/hw/bug_report.py` | Structured failure capture (Phase 4) |
| `train.py` / `evaluate.py` | Sim training / discovery-vs-random comparison |
| `run_hardware.py` / `replay.py` | Hardware discovery / deterministic replay |

## Why this shape

The original spec trained PPO directly on hardware, which the drive's ~150 P/E
endurance makes impossible (see `IMPLEMENTATION_PLAN.md` §2). Inverting it — RL
in simulation, hardware for confirmation/calibration — requires that the sim and
hardware be substitutable at exactly one seam. That seam is `Backend` +
`TelemetrySnapshot`. Keep it thin and keep both sides honoring it.
