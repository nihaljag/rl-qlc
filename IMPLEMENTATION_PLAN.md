# Implementation Plan — RL-Based Compound Failure Discovery for QLC Consumer NVMe SSDs

**Supersedes / amends:** `RL_QLC_NVMe_Implementation_Spec.md` v3.0
**Status:** Phase 1 complete (simulation); hardware integration layer built and
unit-tested, pending on-silicon validation on the Ubuntu 26 rig.
**Last updated:** 2026-07-12

> **Operational runbook for real hardware:** `docs/HARDWARE_SETUP.md`.
> **Architecture / how the sim and hardware share one policy:** `docs/ARCHITECTURE.md`.
> **How to work on this codebase (for humans and LLMs):** `CLAUDE.md`.

---

## 1. Goal (restated)

Use reinforcement learning — plus neural/statistical models informed by **past field-return (RMA) claims data** — to autonomously discover **compound, cross-domain failure states** in QLC consumer NVMe SSDs *before* the product ships, producing reproducible failure recipes for firmware root-cause analysis.

The spec v3.0 taxonomy (Domain A: QLC NAND physics, B: NVMe protocol, C: consumer product attributes, D: compound) is retained unchanged. Everything below documents what is **changed** relative to the spec and why.

---

## 2. Key changes vs. spec v3.0

| # | Spec v3.0 | Problem | Change |
|---|---|---|---|
| 1 | RL training directly on real hardware (200k–500k steps) | QLC endurance is 100–150 P/E cycles; each step is 10–60 s of fio, many actions are full-drive fills. The device dies orders of magnitude before PPO converges. | **Invert the architecture:** all RL training runs against a *causal simulator*. Real hardware (future phase) is used only for short, policy-guided confirmation campaigns and for calibrating the simulator. |
| 2 | Dry-run mode = random noise conditioned only on `pe_cycle_count` | No action→state→failure causality, so nothing learned in dry-run transfers. Phase 1 "success criteria" were satisfiable by a random policy. | Replace with a **stateful causal simulator** (`ssd_rl/simulator.py`): SLC cache fill/drain, thermal accumulation + throttle, GC backlog, read/program disturb, retention cliff, latent metadata corruption from interrupted folds. Compound failures only emerge from the correct multi-step stress chains. |
| 3 | Rewards keyed on session-cumulative counters (`obs[21]`, `obs[23]`) | Once triggered, the agent farms +120/+70 every subsequent step for doing nothing (reward hacking). | All failure rewards are **edge-triggered on step events**, not on levels of cumulative observations. |
| 4 | Novelty set cleared each episode | +5 novelty bonus re-farmable every episode. | Novelty fingerprint set **persists across episodes** for the life of the training run. |
| 5 | UECC double-counted with fio integrity error; RND callback computes bonus but never adds it to reward | Distorted credit assignment. | Reward events are mutually exclusive where the spec conflated them. RND stays a Phase 2 item and will be wired through a `VecEnvWrapper` that actually adds the intrinsic reward. |
| 6 | No mention of claims data despite "weighted by Consumer field impact" in the north-star KPI | The weighting was undefined. | New module `ssd_rl/claims.py`: loads RMA field-return records, maps claim failure codes onto the taxonomy, and derives **field-impact-weighted reward weights** (frequency × severity). The agent is thereby steered toward the failure classes that actually cost money in the field. |
| 7 | `fio --verify=md5` on time-based random writes; QD=1024 via libaio; fragile `nvme show-regs` text parsing | False mismatches from in-flight overwrites; kernel QD caps; nvme-cli version drift. | Deferred to the hardware phase with fixes noted: io_uring/SPDK for QD>256, LBA-partitioned verify regions, `nvme show-regs -o json`. Not needed in Phase 1. |
| 8 | Emoji console output | Crashes on Windows cp1252 consoles. | ASCII severity tags. |

Retained from the spec unchanged: 28-dim observation layout, 32-action space, taxonomy + base reward magnitudes, PPO → RecurrentPPO progression, PPO hyperparameters, failure logger design, KPI definitions.

---

## 3. Where the claims data (RMA records) plugs in

You confirmed the available data is **field return / RMA records** (failure codes, symptoms, severity). Three integration points, in order of increasing ambition:

1. **Phase 1 (built now): reward weighting.** `claims.py` computes, per taxonomy failure type, a field-impact score = normalized(claim frequency × severity). Reward weights become `base_weight × (0.5 + 1.5 × impact)`. Failures that dominate real warranty cost get up to 2× emphasis; failures never seen in the field are de-emphasized but never zeroed (they may simply be pre-empted by existing tests). Ships with `data/example_claims.csv` showing the expected schema; swap in the real export.
2. **Phase 1.5: failure-mode prior.** Train a simple classifier/frequency model on RMA records (failure_code ~ firmware_rev, capacity, usage proxy) to identify which taxonomy classes are trending per firmware release, and re-derive reward weights per firmware under test.
3. **Phase 2+ (needs richer data): simulator calibration.** If SMART dumps from returned drives become available, fit the simulator's degradation curves (ECC-vs-P/E, disturb rates) to real field distributions instead of physics-informed defaults.

Expected claims CSV schema (one row per claim):

```
claim_id, date, drive_model, firmware_rev, failure_code, symptom, severity, qty
```

`failure_code` values are mapped to taxonomy types in `claims.FAILURE_CODE_MAP` (extend as needed for your RMA coding system).

---

## 4. Phase 1 architecture (this codebase)

```
actions.py     32 discrete actions (spec §6, unchanged)
     │
     ▼
simulator.py   Causal QLC SSD model — the replacement for "dry-run noise"
     │           state: fill%, SLC free%, temp, GC backlog, read/program
     │           disturb, ECC budget, latent metadata corruption, P/E
     │           step(action) → (sim events, fio-like stats)
     ▼
env.py         Gymnasium env: Box(28) obs / Discrete(32) actions,
     │           obs assembly per spec §5, termination on CSTS/UECC
     ▼
rewards.py     Edge-triggered three-domain reward, weights injectable
     │           from claims.py
     ▼
train.py       PPO (Phase 1) / RecurrentPPO --use-lstm (Phase 2 prep),
                FailureTrackingCallback, TensorBoard, checkpoints
```

### The causal chains the simulator implements

These are the spec §3 chains, made mechanistic so the agent must *learn* them:

- **GC stall → timeout → CSTS:** high fill% + sustained random writes + exhausted SLC → GC backlog grows → latency multiplies → at QD ≥ 512 during a stall, timeouts fire; timeout during stall under thermal throttle or high P/E → high probability of controller fatal status. A random policy almost never completes this chain; the scripted recipe (fill → exhaust SLC → heat → QD1024 burst) reliably does. This is verified by an automated causality test.
- **Read disturb → ECC load → retry → latency breach:** repeated read-heavy actions accumulate disturb (worse at high P/E), pushing ECC utilization and read retries up, inflating latency over 3–5 steps — the temporal chain that motivates the LSTM in Phase 2.
- **Throttle → fold interruption → silent mismatch:** if thermal throttle engages while an SLC→QLC fold is active and cache pressure is high, a *latent* metadata-inconsistency flag is set. It produces **no reward and no observable error** until the agent runs a verify/compare action — teaching the agent to interleave integrity checks after thermal stress.
- **Retention cliff:** ECC demand jumps non-linearly when P/E > ~100 and temp > 60 °C, reproducing the cliff the Phase 3 P/E sweep is meant to locate.

### Success criteria (replacing spec §10 Phase 1 criteria)

1. All 28 obs dims populated and bounded; 50k-step training runs clean. *(kept from spec)*
2. **Causality test passes:** scripted compound recipe triggers `CSTS_ASSERT`/`IO_TIMEOUT` at ≥ 5× the rate of a random policy over seeded trials. *(new — this is what makes the phase meaningful)*
3. Trained PPO agent achieves higher unique-failure discovery rate (WCSD proxy) than a random policy at equal step budget. *(new)*
4. Claims-derived reward weights load from CSV and demonstrably reorder failure emphasis. *(new)*

---

## 5. Roadmap (revised)

| Phase | Status | Content | Exit criteria |
|---|---|---|---|
| **1 — Simulation foundation** | ✅ built | Causal simulator, env, edge-triggered rewards, claims weighting, PPO training, tests | §4 success criteria met; causality gate passes |
| **1.5 — Claims calibration** | pending data | Load real RMA export, tune `FAILURE_CODE_MAP`, per-firmware weight derivation, retrain and compare discovery profiles | Agent emphasis matches field impact ranking |
| **2 — Memory + curiosity** | partial | RecurrentPPO/LSTM path wired (`train.py --use-lstm`); RND still to add as a reward-adding `VecEnvWrapper`; curriculum over P/E checkpoints | LSTM agent beats MLP agent on compound (Domain D) discovery |
| **3 — Hardware bring-up** | ✅ code built, ⏳ unvalidated on silicon | `HardwareBackend` behind the same env: nvme-cli/fio readers (spec §13–15 with §2 fixes), CSTS watchdog + controller recovery, vendor log-page map, safety guards, endurance budget. `run_hardware.py` runs a sim-trained policy on the real drive; every step is also calibration data. | ≥ 3 failure types spanning ≥ 2 domains confirmed on hardware within the endurance budget |
| **4 — Characterisation + handoff** | ✅ code built | P/E sweep + precondition scripts, deterministic `replay.py`, structured `bug_report` (SMART + error-log + CSTS + dmesg + reproduction sequence) | All captured failures reproducible via replay |

**Built this iteration (Phases 3–4 code):** backend seam (`backends/`), hardware
telemetry + I/O (`ssd_rl/hw/`), `run_hardware.py`, `replay.py`, campaign scripts
(`scripts/`), and 19 hardware unit tests that run without a drive. What remains
is *on-silicon validation* on the Ubuntu 26 rig and the vendor log-page offsets.

**The one hard external dependency** is still vendor log-page offsets (dims
14–19) from the SSIR firmware team. Until supplied, the hardware backend runs on
SMART-derived proxies for those dims and flags every step `vendor_available=false`.
Flag this to the firmware team now — it gates retention-cliff localization.

---

## 6. Open items / decisions deferred

- **On-silicon validation** — the hardware layer is correct-by-construction and
  unit-tested against captured `nvme`/`fio` output, but **unvalidated on a real
  drive**. First bring-up on the Ubuntu 26 rig should follow
  `docs/HARDWARE_SETUP.md` §3 (smoke) before any endurance is spent. Expect to
  adjust parse edge-cases against the actual nvme-cli version on the host.
- **Vendor log-page offsets (dims 14–19)** — required from the firmware team;
  proxies until then (see roadmap note).
- **RND intrinsic reward** — Phase 2; add via `VecEnvWrapper` so it actually
  reaches the reward signal (spec's callback only logged it).
- **Sim-to-real gap** — the simulator's constants are physics-informed defaults,
  not measurements. Phase 3 treats every hardware run as calibration data; do not
  over-trust absolute sim numbers (thresholds, not magnitudes, transfer).
- **Real claims export** — plan assumes the CSV schema in §3; adjust `claims.py`
  when the real RMA extract format is known.
- **Windows vs Linux** — Phases 1–2 run anywhere (pure Python). Phase 3 requires
  Linux (nvme-cli, fio, io_uring); the safety layer refuses the hardware path on
  any other OS.

## 7. File inventory (what to hand to the Ubuntu rig)

```
ssd_rl/               core package (sim + env + rewards + claims)
  backends/           Backend seam: base, simulator_backend, hardware_backend, event_detect
  hw/                 Linux hardware I/O: shell, smart/protocol/vendor readers, fio_runner,
                      safety, endurance, bug_report
train.py evaluate.py  simulation training / evaluation
run_hardware.py       hardware discovery (smoke | discover)   ← erases the drive
replay.py             deterministic failure reproduction       ← erases the drive
scripts/              setup_ubuntu.sh, precondition.sh, pe_sweep_campaign.sh
data/                 example_claims.csv, vendor_config.example.json
tests/                33 tests (sim + causality + claims + hw parsers + backends)
docs/                 HARDWARE_SETUP.md, ARCHITECTURE.md
CLAUDE.md             how-to-work guide for future contributors / LLMs
```
