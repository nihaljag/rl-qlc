# Working guide for LLM agents on rl-qlc

This is a how-to-work guide, not a what-is-it guide. For what the project *is*,
read `docs/ARCHITECTURE.md` and `IMPLEMENTATION_PLAN.md` once, then come back
here for how to make changes without breaking things.

## Orient in 60 seconds

- `docs/ARCHITECTURE.md` — the module map and the one seam that matters.
- `IMPLEMENTATION_PLAN.md` — why the design deviates from the original spec.
- `RL_QLC_NVMe_Implementation_Spec.md` — the original v3.0 spec. Treat it as a
  **requirements document, not a correct implementation** — it has known bugs
  (reward hacking, endurance-infeasible training) that this repo deliberately
  fixes. Don't "restore" spec behavior without checking the plan's §2 table.

## The rules that keep this project working

1. **The causality gate is sacred.** `tests/test_simulator_causality.py` proves
   failures are caused by action *sequences*, not RNG. If it fails, the
   simulator has regressed into noise and RL on it is worthless. Never weaken
   these tests to make a change pass — fix the simulator instead.
2. **The observation layout is frozen.** 28 dims, spec §5 order. A sim-trained
   policy only runs on hardware because both backends fill the same
   `TelemetrySnapshot` and `env._assemble_obs` is the sole normalizer. To add a
   signal: add a `TelemetrySnapshot` field, populate it in **both** backends,
   read it in `_assemble_obs`. Changing dim *meaning* silently invalidates every
   saved model — don't.
3. **Rewards are edge-triggered.** Fire on a transition, never while a condition
   stands (a standing CSTS or old mismatch must not pay every step). Both
   `simulator.py` and `backends/event_detect.py` follow this. If you add a
   failure type, add it edge-triggered in both, plus `rewards.py`
   (`BASE_REWARD_WEIGHTS`, `FAILURE_DOMAIN`, `FAILURE_SEVERITY`) and
   `claims.py::FAILURE_CODE_MAP` if it maps to an RMA code.
4. **Sim and hardware event thresholds must agree.** `event_detect.py` mirrors
   the simulator's edge conditions on purpose. Tune one → tune the other.
5. **The hardware path is destructive and Linux-only.** Anything under
   `ssd_rl/hw/` that shells out can erase a drive. `safety.preflight` must run
   before any hardware I/O — never add a code path that bypasses it.

## How to verify a change (do this, don't skip it)

- Always: `.venv\Scripts\python -m pytest tests -q` (Windows) or
  `./.venv/bin/python -m pytest tests -q` (Linux). All must pass.
- Touched the simulator or rewards? Also eyeball a short train + eval:
  `python train.py --timesteps 3000 --pe-cycles 100` then
  `python evaluate.py --model runs/<id>/final_model` — the trained policy should
  beat random on critical/protocol hits per step. A policy that no longer learns
  the kill chain is a regression even if unit tests pass.
- Touched hardware parsing? You almost certainly can't test on real hardware
  from here. Add a fixture-based case to `tests/test_hw_parsers.py` with
  captured `nvme`/`fio` output and assert the normalized result. Keep parse
  logic in **pure functions** (`parse_smart`, `parse_fio`, `extract_csts_register`,
  `build_fio_cmd`, `unpack_log_page`) so it's testable without a drive. The
  `*Reader.read()` / `FioRunner.run()` wrappers just shell out — keep them thin.
- Never claim the hardware path "works" — you can only claim it's *correct by
  construction and unit-tested*. It is unvalidated on silicon until someone runs
  it on the Ubuntu rig. Say so honestly.

## Conventions to match

- Pure-first: separate "compute from data" (pure, tested) from "go get data"
  (subprocess, thin). This is why every reader has a `parse_*` function beside it.
- No emoji in console output (Windows cp1252 consoles crash on it) — use ASCII
  tags like the `[CRIT]/[HIGH]` in `failure_logger.py`.
- `hw/shell.run` never raises — a timeout is data (`timed_out`), because a hung
  drive is a signal, not an exception. Preserve that.
- Config lives in dataclasses (`config.py`): `SimParams` (physics constants),
  `SSDEnvConfig` (episode/RL). Add tunables there, don't hardcode.
- Windows is the dev box; the shell tool is PowerShell. Use the venv at
  `.venv\Scripts\python.exe`. The Linux rig is the deploy target.

## Common tasks

- **Add a stress action:** append to `ACTIONS` in `actions.py` (keep ids
  contiguous — there's an assert), teach `simulator._workload`/`step` any new
  parameter, and handle it in `fio_runner.build_fio_cmd` for hardware.
- **Add a failure type:** see rule 3 above — five places, all edge-triggered.
- **Wire RND curiosity (Phase 2):** add it as a `VecEnvWrapper` that *adds*
  intrinsic reward to the env reward. The spec's callback only logged it and
  never fed it back — don't repeat that.
- **Enable vendor telemetry:** fill `data/vendor_config.json` from firmware-team
  offsets, set `available: true`. Until then dims 14–19 are proxies; the backend
  flags every such step `vendor_available=false`. Don't trust proxy magnitudes
  for retention-cliff work — only real vendor log pages localize it.

## What NOT to do

- Don't point hardware scripts at a mounted or OS drive to "test quickly."
- Don't trust the simulator's absolute numbers — thresholds transfer, magnitudes
  don't (it's physics-informed, not measured). Phase 3 hardware runs recalibrate.
- Don't add per-episode state that re-farms novelty/rewards (the persistent
  `_visited_states` set in `rewards.py` is deliberate — see the spec-bug note).
- Don't spawn subagents or heavy tooling for small edits; make the change, run
  the tests, report honestly.
