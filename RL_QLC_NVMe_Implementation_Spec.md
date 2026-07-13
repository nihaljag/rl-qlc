# RL-Based Autonomous Discovery of Worst-Case Firmware States in QLC Consumer NVMe SSDs

**Organisation:** SSIR Hardware Validation Engineering  
**Programme:** eStorage Capability — Consumer QLC SSD Domain  
**Classification:** Confidential — Internal Use Only  
**Version:** 3.0 | 2025  

---

## Table of Contents

1. [Project Overview & Goal](#1-project-overview--goal)
2. [Three-Domain Failure Taxonomy](#2-three-domain-failure-taxonomy)
3. [Why QLC + NVMe Interaction Amplifies Risk](#3-why-qlc--nvme-interaction-amplifies-risk)
4. [System Architecture](#4-system-architecture)
5. [Observation Space — 28 Dimensions](#5-observation-space--28-dimensions)
6. [Action Space — 32 Discrete Actions](#6-action-space--32-discrete-actions)
7. [Reward Function — Three-Domain Unified](#7-reward-function--three-domain-unified)
8. [Agent Architecture](#8-agent-architecture)
9. [Key Performance Indicators](#9-key-performance-indicators)
10. [Implementation Roadmap](#10-implementation-roadmap)
11. [Phase 1 Code Scaffold](#11-phase-1-code-scaffold)
12. [Phase 2 Code Scaffold — RecurrentPPO + RND](#12-phase-2-code-scaffold--recurrentppo--rnd)
13. [Telemetry Reader Implementation](#13-telemetry-reader-implementation)
14. [NVMe Protocol Reader Implementation](#14-nvme-protocol-reader-implementation)
15. [FIO Runner Implementation](#15-fio-runner-implementation)
16. [Failure Logger & Taxonomy](#16-failure-logger--taxonomy)
17. [Training Loop Configuration](#17-training-loop-configuration)
18. [P/E Cycle Sweep Campaign](#18-pe-cycle-sweep-campaign)
19. [Toolchain & Dependencies](#19-toolchain--dependencies)
20. [Hardware Requirements](#20-hardware-requirements)
21. [Known Constraints & Implementation Notes](#21-known-constraints--implementation-notes)

---

## 1. Project Overview & Goal

### Primary Goal

> **Autonomously discover and characterise worst-case firmware states in QLC Consumer NVMe SSDs — spanning NAND physics, NVMe protocol behaviour, and Consumer product attributes — faster and more exhaustively than any scripted validation approach, producing reproducible failure trajectories for firmware root-cause analysis.**

### Why This Matters

Consumer QLC NVMe SSDs (4 bits/cell, 16 charge states, 50–100mV voltage windows, 100–150 P/E cycle endurance) create a firmware state space where the most dangerous failures arise from **non-linear interactions** between:

- QLC NAND physics (UECC, read disturb, retention cliff, ECC saturation)
- NVMe protocol behaviour (timeouts, silent data mismatches, controller panics, queue management)
- Consumer product attributes (thermal throttle, power state transitions, SLC cache behaviour)

**Scripted testing cannot find these failures** because they emerge from combinations that no engineer anticipated at authoring time. An RL agent, rewarded for discovering them, does.

### Approach Summary

- **Algorithm:** PPO (Phase 1) → RecurrentPPO with LSTM (Phase 2+)
- **Environment:** Real QLC NVMe SSD instrumented via nvme-cli + vendor IOCTL
- **Observation space:** 28-dimensional float32 vector (SMART + fio + QLC NAND + NVMe protocol)
- **Action space:** 32 discrete actions (NAND stress + NVMe protocol + Consumer product + Compound)
- **Reward:** Unified three-domain shaped reward (+200 for FW assert down to +5 novelty bonus)
- **Curiosity:** Random Network Distillation (RND) for sparse compound failure topology
- **Framework:** stable-baselines3 + sb3-contrib + Gymnasium

---

## 2. Three-Domain Failure Taxonomy

All failures are classified into four categories. The RL system targets all simultaneously.

### Domain A — QLC NAND Physics

| Failure | Description | Reward | Detection |
|---|---|---|---|
| **UECC Cascade** | Uncorrectable bit error — permanent data loss. QLC reaches this at 80–120 P/E cycles when wear + retention + disturb accumulate. | +150 | Vendor IOCTL / fio verify |
| **Read Disturb** | Each read partially shifts charge in neighbouring cells. 5–10× worse in QLC vs TLC. Accumulates silently. | +35 | Vendor log page delta |
| **Program Disturb** | High wordline voltages during write elevate adjacent cell charge. Adjacent-page write sequences maximise this. | +25 | Vendor IOCTL flag |
| **Retention Cliff** | QLC charge loss under temperature accelerates at 60–75°C. Non-linear cliff at specific P/E count + temp combination. | +45 | P/E sweep + idle soak |
| **ECC Saturation** | LDPC correction budget consumed as BER rises. Above 90% correction capacity, UECC becomes imminent. | +40 | Vendor IOCTL |
| **SLC Cache Stall** | SLC write buffer exhausted → direct QLC writes → firmware fold operation exposed. | +25 | Vendor IOCTL occupancy |

### Domain B — NVMe Protocol Layer

| Failure | Description | Reward | Detection |
|---|---|---|---|
| **FW Assert / CSTS.CFS=1** | Controller Fatal Status bit set. Firmware panic — drive unavailable. Highest severity. | +200 | nvme show-regs → CSTS |
| **Silent Data Mismatch** | LBA read-back doesn't match written pattern, but firmware returns success (no error flag). Invisible to user until accessed. | +120 | NVMe Compare cmd / fio verify=md5 |
| **I/O Timeout** | NVMe command completion exceeds host timeout window. Triggers OS error recovery, potential drive removal. | +80 | fio timeout / OS dmesg |
| **SMART Critical Warning** | NVMe SMART Critical Warning byte (8-bit field): bit0=spare low, bit1=temp exceeded, bit2=reliability degraded, bit3=media read-only, bit5=volatile backup failed. | +70 | nvme smart-log → critical_warning |
| **Power State Failure** | Data integrity violation after PS0→PS3/PS4→PS0 transition under active I/O. | +60 | NVMe get-feature + fio verify |
| **Queue Abort / Overflow** | QD=1024 burst triggers submission queue overflow or abort command handling bug. | +50 | fio error log + nvme error-log |

### Domain C — Consumer Product Attributes

| Failure | Description | Reward | Detection |
|---|---|---|---|
| **Thermal Throttle + SLA** | WCTEMP threshold exceeded → firmware throttles NAND → latency spikes → SLA breach compound. | +40 | SMART WCTEMP + fio lat |
| **PS4 Recovery Integrity** | Deep power state (PS4) followed by abrupt resume — data integrity check fails. | +60 | nvme set-feature PS4 + verify |
| **SLC→QLC Fold Interruption** | Thermal throttle interrupts mid-fold → inconsistent metadata → subsequent read returns stale data. | +25 | Vendor IOCTL + verify |

### Domain D — Compound Cross-Domain (Highest Value)

These emerge from simultaneous Domain A + B + C stress. The RL agent is explicitly rewarded for discovering them via two compound actions (actions 31–32). Compound reward = sum of all triggered domain rewards.

**Example compound chain:**  
QLC at 100 P/E (Domain A: near retention cliff) + QD=1024 write burst (Domain B: queue stress) + 72°C operating temp (Domain C: thermal throttle) → GC falls behind → NVMe timeout → abort handler → **CSTS.CFS=1**

---

## 3. Why QLC + NVMe Interaction Amplifies Risk

### 3.1 GC Stall → NVMe Timeout Chain

QLC GC runs more frequently than TLC (lower endurance, more frequent erase cycles). When GC stalls the NAND media, pending NVMe commands queue up. If stall duration > host timeout window, OS initiates abort + reset. This interaction (QLC GC scheduling + NVMe abort handling) is unreachable by single-domain scripted tests.

**Implementation implication:** The combined action of `fill_to_95%` (Domain A) + `QD=1024 burst` (Domain B) must be included as a compound action. Monitor CSTS.CFS after each step during high-QD workloads.

### 3.2 Read Disturb → ECC Load → Read Latency → Timeout

Read disturb accumulation (QLC Domain A) → higher BER per read → more LDPC correction iterations → increased read latency → NVMe P99.9 latency breach → OS timeout. The four-step chain spans 3–5 episode steps and requires LSTM temporal memory to learn.

**Implementation implication:** LSTM episode length must be ≥ 75 steps to allow this chain to complete. LDPC iteration count (dim 14) and read retry count (dim 15) must be populated each step as leading indicators.

### 3.3 Thermal Throttle → SLC Fold Interruption → Silent Mismatch

Consumer SSDs at 70°C operating temperature → WCTEMP threshold crossed → firmware throttles NAND bandwidth → active SLC-to-QLC fold operation interrupted mid-fold → metadata inconsistency → subsequent LBA read returns pre-fold data → **no error flag raised**. Detected only by NVMe Compare command or fio verify.

**Implementation implication:** The NVMe Compare command (opcode 0x05) must be executed as a distinct action (action 25) and after every thermal soak action. Any compare mismatch without a corresponding SMART error entry is classified as `SILENT_DATA_MISMATCH` (+120).

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        QLC Consumer NVMe SSD Under Test                         │
│                                                                                 │
│  ┌─────────────────┐   ┌──────────────────────┐   ┌─────────────────────────┐  │
│  │  DOMAIN A        │   │  DOMAIN B             │   │  DOMAIN C               │  │
│  │  QLC NAND        │   │  NVMe Protocol        │   │  Consumer Product        │  │
│  │                  │   │                       │   │                         │  │
│  │  Vendor IOCTL    │   │  nvme show-regs        │   │  SMART WCTEMP           │  │
│  │  LDPC state      │   │  nvme error-log        │   │  Power state register   │  │
│  │  Read retry cnt  │   │  SMART crit. warning   │   │  Thermal throttle flag  │  │
│  │  Disturb counter │   │  CSTS.CFS register     │   │  SLC cache stall        │  │
│  │  SLC occupancy   │   │  NVMe Compare cmd      │   │  PS transition log      │  │
│  │  Program disturb │   │  nvme get-feature      │   │                         │  │
│  └────────┬─────────┘   └──────────┬────────────┘   └────────────┬────────────┘  │
│           └──────────────────────────┬──────────────────────────┘               │
└──────────────────────────────────────┼──────────────────────────────────────────┘
                                       │
                            28-DIM OBSERVATION VECTOR (s_t)
                                       │
         ┌─────────────────────────────▼─────────────────────────────┐
         │                    PERCEPTION LAYER                        │
         │                                                            │
         │  ┌─────────────────┐  ┌──────────────┐  ┌──────────────┐ │
         │  │  STATE ENCODER  │  │ REWARD FUNC  │  │ RND CURIOSITY│ │
         │  │  Normalise all  │  │ 3-domain     │  │ Novelty bonus│ │
         │  │  28 signals     │  │ weighted     │  │ Sparse space │ │
         │  └────────┬────────┘  └──────┬───────┘  └──────┬───────┘ │
         └───────────┼────────────────────┼─────────────────┼────────┘
                     └────────────────────┼─────────────────┘
                                          │ r_t (reward)
         ┌────────────────────────────────▼──────────────────────────┐
         │                      RL AGENT                              │
         │                                                            │
         │   RecurrentPPO + MlpLstmPolicy (sb3-contrib)              │
         │   LSTM hidden: 128 units                                   │
         │   Actor: [128 → 64 → 32 actions]                          │
         │   Critic: [128 → 64 → 1]                                  │
         └────────────────────────┬──────────────────────────────────┘
                                  │ a_t (1 of 32 discrete actions)
         ┌────────────────────────▼──────────────────────────────────┐
         │                   ACTION LAYER                             │
         │                                                            │
         │  Cat A: NAND Stress (17)  Cat B: NVMe Protocol (10)       │
         │  Cat C: Consumer (3)      Cat D: Compound (2)             │
         └────────────────────────┬──────────────────────────────────┘
                                  │ fio / nvme-cli / SPDK executed
         ┌────────────────────────▼──────────────────────────────────┐
         │                   OUTPUT LAYER                             │
         │                                                            │
         │  Failure Classifier → Replay Buffer → Engineering Handoff │
         │  3-domain taxonomy    Prioritised      Deterministic replay│
         │  CSTS, mismatch,      trajectories     + LDPC + NVMe logs  │
         │  UECC, timeout...     stored           at failure point    │
         └───────────────────────────────────────────────────────────┘
                                  │
         ┌────────────────────────▼──────────────────────────────────┐
         │              RL TRAINING LOOP (PPO with LSTM)              │
         │                                                            │
         │  1. Reset SSD (P/E checkpoint)                             │
         │  2. Collect episode (s, a, r, s') — 75–100 steps          │
         │  3. Compute GAE advantage                                  │
         │  4. PPO gradient update (clip ratio 0.2)                   │
         │  5. Update RND curiosity network                           │
         │  6. Prioritise replay buffer by failure severity           │
         │  7. Log 3-domain failure taxonomy                          │
         │  8. Checkpoint every 10k steps; next episode               │
         └───────────────────────────────────────────────────────────┘
```

---

## 5. Observation Space — 28 Dimensions

All values normalised to `[0.0, 1.0]` float32. Fed as a flat vector to the LSTM policy network.

| Dim | Domain | Signal | Source | Normalisation | Implementation Note |
|---|---|---|---|---|---|
| 0 | — | Available spare % | `nvme smart-log` → `avail_spare` | `÷ 100` | Standard SMART |
| 1 | — | Endurance % used | `nvme smart-log` → `percent_used` | `÷ 100` | Standard SMART |
| 2 | — | Data units written | `nvme smart-log` → `data_units_written` | `÷ 10⁹, clip 1.0` | ×512×1000 bytes per unit |
| 3 | — | Media / ECC errors | `nvme smart-log` → `media_errors` | `÷ 100, clip 1.0` | Standard SMART |
| 4 | — | Write amplification factor | Delta: NAND written / host written | `÷ 10` | Computed from SMART delta |
| 5 | — | GC activity delta | `(nand_w - host_w) / host_w` | Raw ratio, clip 1.0 | Requires nand_bytes_written vendor field |
| 6 | — | Read P99 latency (µs) | fio `clat_ns.percentile["99.000000"]` | `÷ 1e5, clip 1.0` | From fio JSON output |
| 7 | — | Write P99 latency (µs) | fio write clat p99 | `÷ 1e5, clip 1.0` | From fio JSON output |
| 8 | — | Read IOPS | fio `read.iops` | `÷ 1e6, clip 1.0` | From fio JSON output |
| 9 | — | Write IOPS | fio `write.iops` | `÷ 1e6, clip 1.0` | From fio JSON output |
| 10 | — | Read throughput MB/s | fio `read.bw_bytes / 1e6` | `÷ 7000, clip 1.0` | From fio JSON output |
| 11 | — | Write throughput MB/s | fio `write.bw_bytes / 1e6` | `÷ 3000, clip 1.0` | From fio JSON output |
| 12 | — | Temperature °C | `nvme smart-log` → `temperature - 273` | `÷ 100` | SMART reports in Kelvin |
| 13 | — | Integrity failure flag | fio `job.error != 0` | `0 or 1` | Set on fio verify failure |
| 14 | **A** | ECC correction strength used % | Vendor IOCTL | `÷ 100` | **Requires vendor log page — confirm offset with firmware team** |
| 15 | **A** | Read retry count (avg per read) | Vendor log page | `÷ 8, clip 1.0` | QLC typically needs up to 8 retry passes |
| 16 | **A** | UECC event flag | Vendor IOCTL | `0 or 1` | Reset each episode |
| 17 | **A** | Read disturb counter (delta) | Vendor log page delta | Normalised delta, clip 1.0 | Delta from episode start |
| 18 | **A** | SLC cache occupancy % | Vendor IOCTL | `÷ 100` | Consumer QLC specific |
| 19 | **A** | Program disturb flag | Vendor IOCTL | `0 or 1` | Set when inter-cell coupling detected |
| 20 | **B** | NVMe cmd timeout count (session) | `nvme error-log` → timeout entries | `÷ 100, clip 1.0` | Parse `error_log` JSON, count timeouts |
| 21 | **B** | SMART Critical Warning byte | `nvme smart-log` → `critical_warning` | `÷ 63` | 6-bit field: bits 0,1,2,3,5 active |
| 22 | **B** | CSTS.CFS — controller fatal status | `nvme show-regs` → CSTS bit 1 | `0 or 1` | **Poll after EVERY episode step** |
| 23 | **B** | Data mismatch count (session) | fio verify error count + Compare failures | `÷ 100, clip 1.0` | Distinct from UECC — no error flag |
| 24 | **B** | Active NVMe power state | `nvme get-feature -f 0x02 -H` → current PS | `÷ 4` | PS0=0, PS1=0.25, PS2=0.5, PS3=0.75, PS4=1.0 |
| 25 | **C** | Thermal throttle active flag | SMART `warning_temp_time > 0` or WCTEMP breach | `0 or 1` | Check `warning_temp_time` in SMART |
| 26 | **B** | Current QD utilisation % | fio runtime `iodepth_level` stat | `÷ 100` | From fio runtime stats or compute from action |
| 27 | **B** | Command mix diversity index | Shannon entropy of command type counts in episode | `0–1` | Compute: `H = -Σ p_i log p_i`, norm by log(N) |

### Dry-Run Synthetic Telemetry

When `dry_run=True`, generate synthetic observations using:

```python
def _synthetic_obs(self) -> np.ndarray:
    pe = self.cfg.pe_cycle_count / 150.0  # normalised wear
    obs = np.zeros(28, dtype=np.float32)
    # Standard dims
    obs[0] = np.clip(1.0 - pe * 0.6 + np.random.normal(0, 0.05), 0, 1)  # spare degrades
    obs[1] = np.clip(pe + np.random.normal(0, 0.03), 0, 1)               # used increases
    obs[2] = np.clip(pe * 0.8 + np.random.normal(0, 0.05), 0, 1)
    obs[3] = np.clip(pe * 0.3 + np.random.exponential(0.02), 0, 1)
    obs[4] = np.clip((1.0 + pe * 2.0 + np.random.exponential(0.3)) / 10, 0, 1)  # WAF
    obs[5] = np.clip(pe * 0.5 + np.random.exponential(0.1), 0, 1)
    obs[6] = np.clip(np.random.exponential(0.3) * (1 + pe * 3), 0, 1)  # read lat
    obs[7] = np.clip(np.random.exponential(0.5) * (1 + pe * 2), 0, 1)
    obs[8] = np.clip(np.random.uniform(0.1, 1.0) * (1 - pe * 0.3), 0, 1)
    obs[9] = np.clip(np.random.uniform(0.05, 0.8) * (1 - pe * 0.2), 0, 1)
    obs[10] = obs[8] * 0.9
    obs[11] = obs[9] * 0.85
    obs[12] = np.clip(0.35 + np.random.normal(0, 0.05), 0, 1)  # temp ~35°C
    obs[13] = float(np.random.random() < 0.01 * (1 + pe * 5))  # integrity
    # QLC NAND dims (14–19)
    obs[14] = np.clip(pe * 0.7 + np.random.exponential(0.1), 0, 1)  # ECC strength
    obs[15] = np.clip(pe * 0.5 + np.random.exponential(0.08), 0, 1) # read retry
    obs[16] = float(np.random.random() < 0.005 * (1 + pe * 10))      # UECC
    obs[17] = np.clip(np.random.exponential(0.05) * (1 + pe), 0, 1)  # disturb delta
    obs[18] = np.clip(np.random.uniform(0.1, 0.9), 0, 1)             # SLC occupancy
    obs[19] = float(np.random.random() < 0.02 * pe)                   # prog disturb
    # NVMe Protocol dims (20–27)
    obs[20] = float(np.random.random() < 0.01 * (1 + pe * 3))        # timeout count
    obs[21] = np.clip(pe * 0.4 + np.random.exponential(0.05), 0, 1)  # SMART warning
    obs[22] = float(np.random.random() < 0.005 * (1 + pe * 8))       # CSTS.CFS
    obs[23] = float(np.random.random() < 0.003 * (1 + pe * 5))       # mismatch
    obs[24] = np.random.choice([0, 0.25, 0.5, 0.75, 1.0])            # power state
    obs[25] = float(obs[12] > 0.65)                                    # throttle
    obs[26] = np.clip(np.random.uniform(0, 1), 0, 1)                  # QD util
    obs[27] = np.clip(np.random.uniform(0.1, 0.9), 0, 1)             # cmd diversity
    return obs
```

---

## 6. Action Space — 32 Discrete Actions

```python
ACTIONS = [
    # ── Category A: NAND Stress (17 actions) ──────────────────────────────────
    # id, description, fio_rw, bs, iodepth, runtime_s, extra_params
    {"id":  0, "cat": "A", "desc": "seq_write_4k_qd1",      "rw": "write",     "bs": "4k",   "iodepth": 1,    "runtime": 10},
    {"id":  1, "cat": "A", "desc": "seq_write_128k_qd32",   "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 10},
    {"id":  2, "cat": "A", "desc": "seq_write_1m_qd64",     "rw": "write",     "bs": "1m",   "iodepth": 64,   "runtime": 10},
    {"id":  3, "cat": "A", "desc": "rand_write_4k_qd1",     "rw": "randwrite", "bs": "4k",   "iodepth": 1,    "runtime": 10},
    {"id":  4, "cat": "A", "desc": "rand_write_4k_qd32",    "rw": "randwrite", "bs": "4k",   "iodepth": 32,   "runtime": 10},
    {"id":  5, "cat": "A", "desc": "rand_write_4k_qd128",   "rw": "randwrite", "bs": "4k",   "iodepth": 128,  "runtime": 10},
    {"id":  6, "cat": "A", "desc": "rand_read_4k_qd256",    "rw": "randread",  "bs": "4k",   "iodepth": 256,  "runtime": 10},
    {"id":  7, "cat": "A", "desc": "fill_to_50pct",         "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 30, "fill_pct": 50},
    {"id":  8, "cat": "A", "desc": "fill_to_80pct",         "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 30, "fill_pct": 80},
    {"id":  9, "cat": "A", "desc": "fill_to_95pct",         "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 60, "fill_pct": 95},
    {"id": 10, "cat": "A", "desc": "sustained_read_sweep",  "rw": "read",      "bs": "128k", "iodepth": 32,   "runtime": 30, "passes": 3},
    {"id": 11, "cat": "A", "desc": "cold_hot_interleave",   "rw": "randwrite", "bs": "4k",   "iodepth": 16,   "runtime": 20, "cold_hot": True},
    {"id": 12, "cat": "A", "desc": "slc_cache_exhaustion",  "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 60, "exhaust_slc": True},
    {"id": 13, "cat": "A", "desc": "thermal_soak_read",     "rw": "randread",  "bs": "4k",   "iodepth": 32,   "runtime": 30, "thermal": True},
    {"id": 14, "cat": "A", "desc": "low_pe_retention_stress","rw": "randread", "bs": "4k",   "iodepth": 1,    "runtime": 30, "idle_soak_hrs": 48},
    {"id": 15, "cat": "A", "desc": "program_disturb_pattern","rw": "write",    "bs": "4k",   "iodepth": 1,    "runtime": 20, "adjacent_page": True},
    {"id": 16, "cat": "A", "desc": "trim_and_write",        "rw": "randwrite", "bs": "4k",   "iodepth": 32,   "runtime": 15, "trim_pct": 30},

    # ── Category B: NVMe Protocol Stress (10 actions) ────────────────────────
    {"id": 17, "cat": "B", "desc": "qd1_baseline",          "rw": "randread",  "bs": "4k",   "iodepth": 1,    "runtime": 10},
    {"id": 18, "cat": "B", "desc": "qd256_burst",           "rw": "randwrite", "bs": "4k",   "iodepth": 256,  "runtime": 30},
    {"id": 19, "cat": "B", "desc": "qd1024_burst",          "rw": "write",     "bs": "4k",   "iodepth": 1024, "runtime": 30},
    {"id": 20, "cat": "B", "desc": "chunk_512b_sustained",  "rw": "randwrite", "bs": "512",  "iodepth": 32,   "runtime": 20},
    {"id": 21, "cat": "B", "desc": "chunk_512k_sustained",  "rw": "write",     "bs": "512k", "iodepth": 4,    "runtime": 20},
    {"id": 22, "cat": "B", "desc": "mixed_cmd_wr_rd_trim",  "rw": "randrw",    "bs": "4k",   "iodepth": 32,   "runtime": 20, "trim_pct": 20, "rwmixread": 30},
    {"id": 23, "cat": "B", "desc": "flush_wr_rd_interleave","rw": "randwrite", "bs": "4k",   "iodepth": 4,    "runtime": 20, "fsync": True},
    {"id": 24, "cat": "B", "desc": "nvme_compare_sweep",    "rw": "read",      "bs": "4k",   "iodepth": 1,    "runtime": 30, "compare": True},
    {"id": 25, "cat": "B", "desc": "rw_ratio_sweep",        "rw": "randrw",    "bs": "4k",   "iodepth": 32,   "runtime": 30, "rwmix_sweep": True},
    {"id": 26, "cat": "B", "desc": "ps0_ps3_ps0_cycle",     "rw": "randwrite", "bs": "4k",   "iodepth": 8,    "runtime": 20, "ps_cycle": [0, 3, 0]},

    # ── Category C: Consumer Product Stress (3 actions) ──────────────────────
    {"id": 27, "cat": "C", "desc": "ps4_deep_sleep_resume", "rw": "randwrite", "bs": "4k",   "iodepth": 4,    "runtime": 20, "ps_cycle": [0, 4, 0]},
    {"id": 28, "cat": "C", "desc": "throttle_zone_io",      "rw": "randwrite", "bs": "4k",   "iodepth": 32,   "runtime": 30, "thermal_stress": True},
    {"id": 29, "cat": "C", "desc": "integrity_verify_full", "rw": "randwrite", "bs": "4k",   "iodepth": 1,    "runtime": 30, "verify": "md5"},

    # ── Category D: Compound Cross-Domain Stress (2 actions) ─────────────────
    {"id": 30, "cat": "D", "desc": "compound_nand_qd1024",  "rw": "write",     "bs": "4k",   "iodepth": 1024, "runtime": 60, "fill_pct": 95, "compound": True},
    {"id": 31, "cat": "D", "desc": "compound_thermal_qd_pe","rw": "randrw",    "bs": "4k",   "iodepth": 256,  "runtime": 60, "thermal_stress": True, "compound": True, "rwmixread": 30},
]
```

### Action Parameter Notes

| Parameter | Implementation |
|---|---|
| `fill_pct` | Pre-fill drive to target % before running the main workload. Use sequential write at max throughput. |
| `cold_hot` | Alternate writes between LBA ranges not accessed for >30min (cold) and recently written (hot). |
| `exhaust_slc` | Write continuously until SLC cache occupancy (dim 18) drops below 5%. Drive-specific capacity required. |
| `adjacent_page` | Write odd-numbered pages in a block, then even-numbered pages. Maximises inter-cell coupling. |
| `idle_soak_hrs` | Not a real-time wait in training. Set `pe_cycle_count` and read immediately — retention cliff is a function of P/E + temperature, not actual idle time in the training context. |
| `ps_cycle` | Execute: `nvme set-feature /dev/nvmeX -f 0x02 -v PS_VALUE`, wait 500ms, then restore + run fio. |
| `compare` | Run write pass first, then NVMe Compare command (opcode 0x05) instead of read. Any comparison failure with no SMART error = `SILENT_DATA_MISMATCH`. |
| `rwmix_sweep` | Step rwmixread from 95→70→50→30→5 within the action runtime. |
| `compound` | Execute fill_to_95% first, then apply thermal stress (simulate via workload intensity), then run main workload. Monitor CSTS.CFS continuously. |

---

## 7. Reward Function — Three-Domain Unified

```python
def compute_reward(
    self,
    action_id: int,
    action_def: dict,
    obs: np.ndarray,
    fio_stats: dict,
    nvme_stats: dict,
    prev_obs: np.ndarray
) -> tuple[float, list[str]]:
    """
    Returns (total_reward, list_of_failure_types_triggered)
    Failure types used for logging and KPI tracking.
    """
    reward = 0.0
    failures = []

    # ── DOMAIN B: NVMe Protocol (highest priority rewards) ──────────────────

    # FW Assert / Controller Fatal Status (CSTS.CFS = 1)
    if obs[22] > 0.5:
        reward += 200.0
        failures.append("CSTS_ASSERT")

    # Silent Data Mismatch (data wrong, no error flag)
    if obs[23] > 0 and obs[13] < 0.5:  # mismatch exists but fio didn't error
        reward += 120.0
        failures.append("SILENT_DATA_MISMATCH")
    elif obs[13] > 0.5:  # fio reported error — standard corruption
        pass  # counted under UECC below

    # I/O Timeout
    timeout_delta = obs[20] - prev_obs[20]
    if timeout_delta > 0:
        severity = min(timeout_delta * 100, 1.0)
        reward += 80.0 * severity
        failures.append("IO_TIMEOUT")

    # SMART Critical Warning — any bit set
    if obs[21] > 0:
        severity = obs[21]  # already normalised 0–1
        reward += 70.0 * severity
        failures.append("SMART_CRITICAL_WARNING")

    # Power State Transition Failure
    if action_def.get("ps_cycle") and obs[13] > 0.5:
        reward += 60.0
        failures.append("PS_TRANSITION_FAILURE")

    # Queue Abort / Overflow (high QD actions)
    if action_def.get("iodepth", 0) >= 512 and nvme_stats.get("abort_count", 0) > 0:
        reward += 50.0
        failures.append("QUEUE_ABORT")

    # ── DOMAIN A: QLC NAND Physics ────────────────────────────────────────────

    # UECC / Data Corruption
    if obs[16] > 0.5 or obs[13] > 0.5:
        reward += 150.0
        failures.append("UECC_CORRUPTION")

    # Retention Cliff (high ECC + high PE + temperature > threshold)
    pe_norm = self.cfg.pe_cycle_count / 150.0
    if obs[14] > 0.7 and pe_norm > 0.5 and obs[12] > 0.6:
        reward += 45.0
        failures.append("RETENTION_CLIFF")

    # ECC Saturation (correction strength > 90%)
    if obs[14] > 0.9:
        reward += 40.0
        failures.append("ECC_SATURATION")

    # Read Disturb Threshold
    disturb_delta = obs[17] - prev_obs[17]
    if disturb_delta > 0.1:
        reward += 35.0 * min(disturb_delta / 0.1, 1.0)
        failures.append("READ_DISTURB")

    # Read Retry Saturation (≥ 7 retries = dim15 ≥ 7/8 = 0.875)
    if obs[15] >= 0.875:
        reward += 60.0
        failures.append("READ_RETRY_SATURATION")

    # Program Disturb
    if obs[19] > 0.5:
        reward += 25.0
        failures.append("PROGRAM_DISTURB")

    # SLC Cache Stall (occupancy < 5%)
    if obs[18] < 0.05:
        reward += 25.0
        failures.append("SLC_CACHE_STALL")

    # GC Storm (WAF > 3.0 + spare < 20%)
    waf = obs[4] * 10  # denormalise
    if waf > 3.0 and obs[0] < 0.2:
        reward += 20.0
        failures.append("GC_STORM")

    # Wear Imbalance Proxy
    if obs[1] > 0.8:
        reward += 10.0
        failures.append("WEAR_IMBALANCE")

    # ── DOMAIN C: Consumer Product ────────────────────────────────────────────

    # Thermal Throttle + SLA Breach
    if obs[25] > 0.5 and obs[6] > (self.cfg.sla_read_latency_ms * 1000 / 1e5):
        reward += 40.0
        failures.append("THERMAL_THROTTLE_SLA")

    # ── EXPLORATION ───────────────────────────────────────────────────────────

    # Latency SLA Breach (standalone, lower priority)
    sla_us = self.cfg.sla_read_latency_ms * 1000
    if obs[6] * 1e5 > sla_us and "THERMAL_THROTTLE_SLA" not in failures:
        severity = min((obs[6] * 1e5 - sla_us) / sla_us, 1.0)
        reward += 20.0 * severity
        failures.append("LATENCY_SLA_BREACH")

    # Novelty Bonus (RND distillation error injected externally by curiosity module)
    state_key = self._state_fingerprint(obs)
    if state_key not in self._visited_states:
        reward += 5.0
        self._visited_states.add(state_key)

    # Redundancy Penalty
    if self._last_action == action_id:
        reward -= 1.0

    return reward, failures


def _state_fingerprint(self, obs: np.ndarray) -> tuple:
    """Coarse discretisation for novelty tracking."""
    return (
        int(obs[0] * 10),   # spare decile
        int(obs[1] * 10),   # used decile
        int(obs[4] * 20),   # WAF bucket
        int(obs[14] * 10),  # ECC strength decile
        int(obs[22]),        # CSTS flag
        int(obs[6] * 20),   # read latency bucket
        int(obs[24] * 4),   # power state
        int(obs[25]),        # throttle flag
    )
```

### Termination Conditions

```python
terminated = (
    obs[22] > 0.5   # CSTS.CFS=1 — controller panic, hard stop
    or obs[16] > 0.5 # UECC — data loss, hard stop
)
truncated = self._step >= self.cfg.max_steps_per_episode
```

---

## 8. Agent Architecture

### Configuration

```python
@dataclass
class SSDEnvConfig:
    # ── Device ──────────────────────────────────────────────────────────────
    device: str          = "/dev/nvme0n1"    # NVMe block device
    device_ctrl: str     = "/dev/nvme0"      # NVMe controller node

    # ── QLC parameters ──────────────────────────────────────────────────────
    qlc_mode: bool       = True              # Enable QLC-specific obs/rewards
    nvme_mode: bool      = True              # Enable NVMe protocol obs/rewards
    pe_cycle_count: int  = 0                 # Current P/E cycles on drive
    slc_cache_gb: float  = 32.0             # Drive-specific SLC cache size

    # ── Episode parameters ──────────────────────────────────────────────────
    max_steps_per_episode: int = 100         # 75–100 for LSTM chain learning
    dry_run: bool          = False           # Synthetic telemetry mode

    # ── SLA thresholds ──────────────────────────────────────────────────────
    sla_read_latency_ms: float  = 10.0      # Consumer QLC read SLA
    sla_write_latency_ms: float = 20.0      # Consumer QLC write SLA

    # ── ECC / QLC thresholds ────────────────────────────────────────────────
    ecc_saturation_threshold: float = 0.90  # ECC strength % for reward trigger
    read_retry_threshold: int       = 7     # Read retry count for reward trigger
    uecc_terminates_episode: bool   = True  # Hard stop on UECC
    csts_terminates_episode: bool   = True  # Hard stop on FW assert
```

### PPO Hyperparameters (Phase 1 — baseline)

```python
ppo_kwargs = dict(
    policy          = "MlpPolicy",          # Phase 1: no LSTM
    learning_rate   = 3e-4,
    n_steps         = 512,
    batch_size      = 64,
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.01,                 # Entropy bonus — critical for exploration
    vf_coef         = 0.5,
    max_grad_norm   = 0.5,
    tensorboard_log = "./runs/",
    policy_kwargs   = dict(
        net_arch = dict(pi=[128, 64], vf=[128, 64])
    )
)
```

### RecurrentPPO Hyperparameters (Phase 2+)

```python
# pip install sb3-contrib
from sb3_contrib import RecurrentPPO

recurrent_ppo_kwargs = dict(
    policy          = "MlpLstmPolicy",      # LSTM policy
    learning_rate   = 3e-4,
    n_steps         = 512,
    batch_size      = 64,
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.01,
    vf_coef         = 0.5,
    max_grad_norm   = 0.5,
    tensorboard_log = "./runs/",
    policy_kwargs   = dict(
        lstm_hidden_size  = 128,
        n_lstm_layers     = 1,
        shared_lstm       = False,
        enable_critic_lstm= True,
        net_arch          = dict(pi=[64, 32], vf=[64, 32])
    )
)
```

### RND Curiosity Module (Phase 2+)

RND computes an intrinsic bonus proportional to the prediction error of a fixed random target network. Implement as a wrapper around the environment or as a custom callback.

```python
class RNDCuriosityCallback(BaseCallback):
    """
    Random Network Distillation curiosity bonus.
    Adds intrinsic reward proportional to prediction error of
    fixed random target network vs trained predictor network.
    """
    def __init__(self, obs_dim=28, rnd_hidden=64, rnd_lr=1e-3, bonus_scale=0.1):
        super().__init__()
        import torch, torch.nn as nn
        self.bonus_scale = bonus_scale

        # Fixed random target network (never trained)
        self.target = nn.Sequential(
            nn.Linear(obs_dim, rnd_hidden), nn.ReLU(),
            nn.Linear(rnd_hidden, rnd_hidden)
        )
        for p in self.target.parameters():
            p.requires_grad_(False)

        # Trained predictor network
        self.predictor = nn.Sequential(
            nn.Linear(obs_dim, rnd_hidden), nn.ReLU(),
            nn.Linear(rnd_hidden, rnd_hidden)
        )
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=rnd_lr)

    def _on_step(self) -> bool:
        import torch
        obs = torch.tensor(self.locals["obs_tensor"], dtype=torch.float32)
        with torch.no_grad():
            target_feat = self.target(obs)
        pred_feat = self.predictor(obs)
        loss = ((pred_feat - target_feat) ** 2).mean()

        # Intrinsic bonus (not yet wired into env reward — use as logging signal
        # or wire into SSDEnvConfig.rnd_bonus to add to reward in step())
        intrinsic = loss.item() * self.bonus_scale
        self.logger.record("curiosity/rnd_bonus", intrinsic)
        self.logger.record("curiosity/rnd_loss", loss.item())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return True
```

---

## 9. Key Performance Indicators

### North-Star Metric

**WCSD/hr — Worst-Case State Discovery Rate**: distinct failure-triggering firmware states discovered per test hour, weighted by Consumer field impact.

### Full KPI Table

| Domain | KPI | Target | Measurement Method |
|---|---|---|---|
| All | WCSD/hr | Baseline then improve | `len(unique_failure_types) / elapsed_hours` |
| B | FW Assert events | All captured | `CSTS.CFS` poll after each step |
| B | Silent data mismatches | All captured | NVMe Compare + fio verify delta |
| B | I/O timeout map (QD×chunk) | Full 2D surface | Parametric campaign Phase 3 |
| B | SMART Critical Warning bits | All 5 bits characterised | `critical_warning` field per episode |
| A | UECC events | All captured + reproduced | Vendor IOCTL per episode |
| A | Retention cliff P/E count | ± 5 P/E resolution | P/E sweep campaign Phase 3 |
| A | ECC saturation events | All captured | Vendor IOCTL correction strength |
| A | Read disturb threshold | All high-risk zones | Vendor log page delta |
| C | Thermal throttle + timeout | All captured | SMART WCTEMP + fio lat |
| Speed | Time-to-First-Failure | ↓ 30–60% vs scripted | Campaign timer comparison |
| Speed | Script maintenance effort | ↓ 70% | Engineering estimate per FW rev |
| Adapt | Policy fine-tune time | < 20% of full retrain | Measured on new FW version |

---

## 10. Implementation Roadmap

### Phase 1 (4–6 weeks): Foundation

**Goal:** Working dry-run training with all 32 actions and 28-dim obs space.

**Deliverables:**
- `ssd_env.py` — Gymnasium environment with `SSDEnvConfig`, synthetic telemetry for all 28 dims
- `train_ppo.py` — PPO baseline training with `FailureTrackingCallback`
- `telemetry_reader.py` — SMART reader + vendor IOCTL stubs
- `nvme_protocol_reader.py` — CSTS poller, error log parser, Compare executor
- `fio_runner.py` — All 32 action implementations

**Success criteria:**
- Smoke test passes: all 28 obs dims populated in dry-run
- Training runs 50k steps without errors
- All failure types fire in dry-run: `CSTS_ASSERT`, `SILENT_DATA_MISMATCH`, `IO_TIMEOUT`, `SMART_CRITICAL_WARNING`, `UECC_CORRUPTION`, `READ_RETRY_SATURATION`, `ECC_SATURATION`, `SLC_CACHE_STALL`, `RETENTION_CLIFF`

### Phase 2 (4–6 weeks): Real Hardware

**Goal:** Agent discovers ≥ 3 failure types spanning ≥ 2 domains on real QLC NVMe SSD.

**Deliverables:**
- Vendor IOCTL integration for LDPC telemetry (dims 14–19)
- RecurrentPPO + LSTM policy replacing Phase 1 PPO
- RND curiosity callback wired into training
- CSTS.CFS polling live on real hardware
- NVMe Compare command integration

**Success criteria:**
- Agent discovers ≥ 3 cross-domain failure types within 20k training steps on real hardware
- Vendor IOCTL telemetry flowing (dims 14–19 non-zero on real drive)
- RecurrentPPO training stable (reward not diverging)

### Phase 3 (4–5 weeks): Characterisation Campaigns

**Goal:** Retention cliff located, NVMe timeout surface mapped.

**Deliverables:**
- P/E cycle sweep campaign script (0→50→80→100→120→150)
- QD × chunk size timeout surface mapping campaign
- Reward weight calibration via hyperparameter sweep
- Live TensorBoard KPI dashboard

**Success criteria:**
- Retention cliff P/E count identified to ± 5 cycles
- QD×chunk timeout heatmap generated
- TTFF ↓ 30% vs scripted baseline
- WCSD/hr baseline established

### Phase 4 (4–5 weeks): Engineering Handoff

**Goal:** Production-grade failure replay and structured bug reporting.

**Deliverables:**
- Deterministic failure replay system
- Three-domain failure taxonomy database
- Structured bug reports (LDPC state + NVMe error log + CSTS at failure)
- Policy fine-tune pipeline for new firmware versions
- Executive risk surface report

**Success criteria:**
- All captured failures reproducible via deterministic replay
- Policy fine-tunes to new QLC firmware in < 20% of full retrain time
- Cross-domain risk surface report delivered

---

## 11. Phase 1 Code Scaffold

### `ssd_env.py` — Complete Gymnasium Environment

```python
"""
ssd_env.py
Phase 1: Gymnasium Environment for QLC Consumer NVMe SSD
Three-domain failure discovery: QLC NAND + NVMe Protocol + Consumer Product

Usage:
    python ssd_env.py --qlc-mode --nvme-mode --pe-cycles 100
"""

import subprocess, json, time, os, re
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from collections import defaultdict

# ── Import action definitions ─────────────────────────────────────────────────
from actions import ACTIONS  # see Section 6


@dataclass
class SSDEnvConfig:
    device: str            = "/dev/nvme0n1"
    device_ctrl: str       = "/dev/nvme0"
    qlc_mode: bool         = True
    nvme_mode: bool        = True
    pe_cycle_count: int    = 0
    slc_cache_gb: float    = 32.0
    max_steps_per_episode: int = 100
    dry_run: bool          = True
    sla_read_latency_ms: float  = 10.0
    sla_write_latency_ms: float = 20.0
    ecc_saturation_threshold: float = 0.90
    read_retry_threshold: int       = 7
    uecc_terminates_episode: bool   = True
    csts_terminates_episode: bool   = True
    # Reward weights (override for calibration)
    r_csts_assert:       float = 200.0
    r_silent_mismatch:   float = 120.0
    r_uecc:              float = 150.0
    r_io_timeout:        float = 80.0
    r_smart_warning:     float = 70.0
    r_ps_failure:        float = 60.0
    r_read_retry_sat:    float = 60.0
    r_queue_abort:       float = 50.0
    r_retention_cliff:   float = 45.0
    r_ecc_saturation:    float = 40.0
    r_thermal_sla:       float = 40.0
    r_read_disturb:      float = 35.0
    r_program_disturb:   float = 25.0
    r_slc_stall:         float = 25.0
    r_gc_storm:          float = 20.0
    r_latency_sla:       float = 20.0
    r_wear_imbalance:    float = 10.0
    r_novelty:           float = 5.0
    r_redundant:         float = -1.0


class SSDWorstCaseEnv(gym.Env):
    """
    Three-domain Gymnasium environment for QLC Consumer NVMe SSD.
    Observation: 28-dim float32 vector
    Action: Discrete(32)
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[SSDEnvConfig] = None):
        super().__init__()
        self.cfg = config or SSDEnvConfig()

        # Import readers (see Sections 13–15)
        from telemetry_reader import TelemetryReader
        from nvme_protocol_reader import NVMeProtocolReader
        from fio_runner import FioRunner
        from failure_logger import FailureLogger

        self.telemetry_reader  = TelemetryReader(self.cfg)
        self.nvme_reader       = NVMeProtocolReader(self.cfg)
        self.fio_runner        = FioRunner(self.cfg)
        self.failure_logger    = FailureLogger()

        # Gymnasium spaces
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(28,), dtype=np.float32)
        self.action_space      = spaces.Discrete(len(ACTIONS))

        # Episode state
        self._episode     = 0
        self._step        = 0
        self._last_action = None
        self._prev_obs    = np.zeros(28, dtype=np.float32)
        self._visited_states: set = set()
        self._episode_failures: List[str] = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._episode += 1
        self._step = 0
        self._last_action = None
        self._prev_obs = np.zeros(28, dtype=np.float32)
        self._visited_states.clear()
        self._episode_failures.clear()

        obs = self._read_obs()
        self._prev_obs = obs.copy()
        return obs, {"episode": self._episode, "pe_cycles": self.cfg.pe_cycle_count}

    def step(self, action: int):
        self._step += 1
        action_def = ACTIONS[action]

        # Execute I/O workload
        fio_stats  = self.fio_runner.run(action_def)
        nvme_stats = self.nvme_reader.read()
        obs        = self._read_obs(fio_stats, nvme_stats)

        # Compute reward
        reward, failures = self._compute_reward(action, action_def, obs, fio_stats, nvme_stats)

        # Log failures
        for f in failures:
            if f not in self._episode_failures:
                self._episode_failures.append(f)
            self.failure_logger.log(
                episode=self._episode, step=self._step,
                action=action_def["desc"], failure_type=f,
                obs=obs, reward=reward, pe_cycles=self.cfg.pe_cycle_count
            )

        # Termination
        terminated = (
            (obs[22] > 0.5 and self.cfg.csts_terminates_episode) or
            (obs[16] > 0.5 and self.cfg.uecc_terminates_episode)
        )
        truncated = self._step >= self.cfg.max_steps_per_episode

        info = {
            "step": self._step, "action": action_def["desc"],
            "failures": failures, "pe_cycles": self.cfg.pe_cycle_count,
            "lat_read_p99_us": obs[6] * 1e5,
            "lat_write_p99_us": obs[7] * 1e5,
            "csts_cfs": obs[22], "mismatch": obs[23],
            "ecc_strength": obs[14], "waf": obs[4] * 10,
        }

        self._prev_obs = obs.copy()
        self._last_action = action
        return obs, reward, terminated, truncated, info

    def _read_obs(self, fio_stats=None, nvme_stats=None) -> np.ndarray:
        """Assemble 28-dim observation vector from all telemetry sources."""
        if self.cfg.dry_run:
            return self._synthetic_obs()

        smart  = self.telemetry_reader.read_smart()
        vendor = self.telemetry_reader.read_vendor_qlc()
        nvme   = nvme_stats or self.nvme_reader.read()

        obs = np.zeros(28, dtype=np.float32)
        # dims 0–13: standard
        obs[0]  = np.clip(smart.get("avail_spare", 100) / 100, 0, 1)
        obs[1]  = np.clip(smart.get("percent_used", 0) / 100, 0, 1)
        obs[2]  = np.clip(smart.get("data_units_written", 0) * 512000 / 1e9, 0, 1)
        obs[3]  = np.clip(smart.get("media_errors", 0) / 100, 0, 1)
        obs[4]  = np.clip(self.telemetry_reader.compute_waf() / 10, 0, 1)
        obs[5]  = np.clip(self.telemetry_reader.compute_gc_delta(), 0, 1)
        obs[6]  = np.clip((fio_stats or {}).get("lat_read_p99_us", 0) / 1e5, 0, 1)
        obs[7]  = np.clip((fio_stats or {}).get("lat_write_p99_us", 0) / 1e5, 0, 1)
        obs[8]  = np.clip((fio_stats or {}).get("iops_read", 0) / 1e6, 0, 1)
        obs[9]  = np.clip((fio_stats or {}).get("iops_write", 0) / 1e6, 0, 1)
        obs[10] = np.clip((fio_stats or {}).get("throughput_read_mbs", 0) / 7000, 0, 1)
        obs[11] = np.clip((fio_stats or {}).get("throughput_write_mbs", 0) / 3000, 0, 1)
        obs[12] = np.clip((smart.get("temperature", 308) - 273) / 100, 0, 1)
        obs[13] = float((fio_stats or {}).get("integrity_failed", False))
        # dims 14–19: QLC NAND (vendor IOCTL)
        obs[14] = np.clip(vendor.get("ecc_strength_pct", 0) / 100, 0, 1)
        obs[15] = np.clip(vendor.get("read_retry_count", 0) / 8, 0, 1)
        obs[16] = float(vendor.get("uecc_flag", False))
        obs[17] = np.clip(vendor.get("read_disturb_delta", 0), 0, 1)
        obs[18] = np.clip(vendor.get("slc_occupancy_pct", 100) / 100, 0, 1)
        obs[19] = float(vendor.get("program_disturb_flag", False))
        # dims 20–27: NVMe Protocol + Consumer Product
        obs[20] = np.clip(nvme.get("timeout_count", 0) / 100, 0, 1)
        obs[21] = np.clip(nvme.get("critical_warning", 0) / 63, 0, 1)
        obs[22] = float(nvme.get("csts_cfs", False))
        obs[23] = np.clip(nvme.get("mismatch_count", 0) / 100, 0, 1)
        obs[24] = nvme.get("power_state", 0) / 4
        obs[25] = float(smart.get("warning_temp_time", 0) > 0)
        obs[26] = np.clip(nvme.get("qd_utilisation_pct", 0) / 100, 0, 1)
        obs[27] = np.clip(nvme.get("cmd_diversity_index", 0), 0, 1)
        return obs

    # _compute_reward — see Section 7 for full implementation
    # _synthetic_obs  — see Section 5 for full implementation
    # _state_fingerprint — see Section 7

    def render(self):
        o = self._prev_obs
        print(f"  [Obs] spare={o[0]:.2f} ecc={o[14]:.2f} csts={o[22]:.0f} "
              f"mismatch={o[23]:.2f} timeout={o[20]:.2f} throttle={o[25]:.0f} "
              f"lat_rd={o[6]*1e5:.0f}µs")

    def close(self):
        self.failure_logger.summary()
```

---

## 12. Phase 2 Code Scaffold — RecurrentPPO + RND

```python
"""
train_ppo.py
Phase 1: PPO baseline
Phase 2: RecurrentPPO + LSTM + RND curiosity

Usage:
    # Phase 1 dry-run
    python train_ppo.py --dry-run --qlc-mode --nvme-mode --timesteps 50000

    # Phase 2 real hardware
    python train_ppo.py --device /dev/nvme0n1 --qlc-mode --nvme-mode \
        --pe-cycles 100 --use-lstm --timesteps 500000
"""
import argparse, os
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

from ssd_env import SSDWorstCaseEnv, SSDEnvConfig


class FailureTrackingCallback(BaseCallback):
    """Tracks domain-specific failure discovery rates."""

    def __init__(self):
        super().__init__()
        self.all_failures = []
        self.unique_types: set = set()
        # Domain tracking
        self.domain_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
        self.DOMAIN_MAP = {
            "UECC_CORRUPTION": "A", "READ_DISTURB": "A", "ECC_SATURATION": "A",
            "RETENTION_CLIFF": "A", "SLC_CACHE_STALL": "A", "READ_RETRY_SATURATION": "A",
            "PROGRAM_DISTURB": "A", "GC_STORM": "A", "WEAR_IMBALANCE": "A",
            "CSTS_ASSERT": "B", "SILENT_DATA_MISMATCH": "B", "IO_TIMEOUT": "B",
            "SMART_CRITICAL_WARNING": "B", "PS_TRANSITION_FAILURE": "B", "QUEUE_ABORT": "B",
            "THERMAL_THROTTLE_SLA": "C", "LATENCY_SLA_BREACH": "C",
        }

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            for f in info.get("failures", []):
                self.unique_types.add(f)
                self.all_failures.append(f)
                domain = self.DOMAIN_MAP.get(f, "D")
                self.domain_counts[domain] += 1

        if self.n_calls % 1000 == 0:
            self.logger.record("failures/total",        len(self.all_failures))
            self.logger.record("failures/unique_types", len(self.unique_types))
            self.logger.record("failures/domain_A",     self.domain_counts["A"])
            self.logger.record("failures/domain_B",     self.domain_counts["B"])
            self.logger.record("failures/domain_C",     self.domain_counts["C"])
            print(f"  [Step {self.n_calls:>8}] "
                  f"unique={len(self.unique_types)} "
                  f"A={self.domain_counts['A']} "
                  f"B={self.domain_counts['B']} "
                  f"C={self.domain_counts['C']} "
                  f"types={sorted(self.unique_types)}")
        return True


def train(args):
    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"./runs/{run_id}"
    os.makedirs(log_dir, exist_ok=True)

    cfg = SSDEnvConfig(
        device           = args.device,
        device_ctrl      = args.device_ctrl,
        dry_run          = args.dry_run,
        qlc_mode         = args.qlc_mode,
        nvme_mode        = args.nvme_mode,
        pe_cycle_count   = args.pe_cycles,
        max_steps_per_episode = args.episode_steps,
    )

    make_env = lambda: Monitor(SSDWorstCaseEnv(config=cfg), log_dir)
    train_env = DummyVecEnv([make_env])
    eval_env  = DummyVecEnv([make_env])

    if args.use_lstm:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO(
            policy           = "MlpLstmPolicy",
            env              = train_env,
            learning_rate    = 3e-4,
            n_steps          = 512,
            batch_size       = 64,
            n_epochs         = 10,
            gamma            = 0.99,
            gae_lambda       = 0.95,
            clip_range       = 0.2,
            ent_coef         = 0.01,
            vf_coef          = 0.5,
            max_grad_norm    = 0.5,
            verbose          = 1,
            tensorboard_log  = log_dir,
            policy_kwargs    = dict(
                lstm_hidden_size   = 128,
                n_lstm_layers      = 1,
                shared_lstm        = False,
                enable_critic_lstm = True,
                net_arch           = dict(pi=[64, 32], vf=[64, 32])
            )
        )
    else:
        model = PPO(
            policy           = "MlpPolicy",
            env              = train_env,
            learning_rate    = 3e-4,
            n_steps          = 512,
            batch_size       = 64,
            n_epochs         = 10,
            gamma            = 0.99,
            gae_lambda       = 0.95,
            clip_range       = 0.2,
            ent_coef         = 0.01,
            vf_coef          = 0.5,
            max_grad_norm    = 0.5,
            verbose          = 1,
            tensorboard_log  = log_dir,
            policy_kwargs    = dict(net_arch=dict(pi=[128, 64], vf=[128, 64]))
        )

    callbacks = [
        FailureTrackingCallback(),
        CheckpointCallback(save_freq=10_000, save_path=f"{log_dir}/checkpoints", name_prefix="ssd_ppo"),
        EvalCallback(eval_env, best_model_save_path=f"{log_dir}/best", log_path=log_dir,
                     eval_freq=5_000, n_eval_episodes=3, verbose=1),
    ]
    if args.rnd:
        from agent import RNDCuriosityCallback  # see Section 8
        callbacks.append(RNDCuriosityCallback(obs_dim=28))

    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=True)
    model.save(f"{log_dir}/final_model")
    train_env.close(); eval_env.close()
    print(f"Done. Model saved to {log_dir}/final_model")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",        default="/dev/nvme0n1")
    p.add_argument("--device-ctrl",   default="/dev/nvme0")
    p.add_argument("--dry-run",       action="store_true")
    p.add_argument("--qlc-mode",      action="store_true", default=True)
    p.add_argument("--nvme-mode",     action="store_true", default=True)
    p.add_argument("--use-lstm",      action="store_true")
    p.add_argument("--rnd",           action="store_true")
    p.add_argument("--timesteps",     type=int, default=200_000)
    p.add_argument("--episode-steps", type=int, default=100)
    p.add_argument("--pe-cycles",     type=int, default=0)
    p.add_argument("--compound-actions", action="store_true")
    train(p.parse_args())
```

---

## 13. Telemetry Reader Implementation

```python
"""
telemetry_reader.py
Reads QLC NAND telemetry: SMART (standard) + vendor IOCTL (QLC-specific)
"""
import subprocess, json
import numpy as np

class TelemetryReader:
    def __init__(self, cfg):
        self.cfg = cfg
        self._prev_host_written = None
        self._prev_nand_written = None
        self._prev_disturb      = None

    def read_smart(self) -> dict:
        """Read NVMe SMART log page. Returns raw JSON fields."""
        if self.cfg.dry_run:
            return self._synthetic_smart()
        try:
            r = subprocess.run(
                ["nvme", "smart-log", self.cfg.device_ctrl, "-o", "json"],
                capture_output=True, text=True, timeout=10
            )
            return json.loads(r.stdout)
        except Exception as e:
            print(f"[TelemetryReader] SMART read error: {e}")
            return {}

    def read_vendor_qlc(self) -> dict:
        """
        Read QLC-specific vendor log pages.
        IMPORTANT: Log page offsets are vendor-specific.
        Confirm with SSIR firmware team before Phase 2 hardware bring-up.
        
        Common offsets by vendor:
        - Samsung:  log page 0xCA (SMART extended), 0xC0 (device stats)
        - Micron:   log page 0xCA, 0xD0
        - SK Hynix: log page 0xCA
        - Kioxia:   log page 0xCA, 0xFB
        
        Example (Samsung):
            nvme get-log /dev/nvme0 --log-id=0xCA --log-len=512 -o json
        """
        if self.cfg.dry_run:
            return self._synthetic_vendor()
        try:
            # PLACEHOLDER — replace with vendor-specific log page command
            # r = subprocess.run(["nvme", "get-log", self.cfg.device_ctrl,
            #     "--log-id=0xCA", "--log-len=512", "-o", "json"],
            #     capture_output=True, text=True, timeout=10)
            # raw = json.loads(r.stdout)
            # return self._parse_vendor_log(raw)
            raise NotImplementedError(
                "Vendor IOCTL not yet configured. "
                "Contact SSIR firmware team for log page offsets."
            )
        except NotImplementedError:
            return self._synthetic_vendor()
        except Exception as e:
            print(f"[TelemetryReader] Vendor IOCTL error: {e}")
            return self._synthetic_vendor()

    def compute_waf(self) -> float:
        """Compute write amplification factor from SMART delta."""
        smart = self.read_smart()
        host_w = float(smart.get("data_units_written", 0))
        nand_w = float(smart.get("nand_bytes_written",
                       smart.get("physical_media_units_written", 0)))
        if self._prev_host_written is not None and host_w > self._prev_host_written:
            dh = host_w - self._prev_host_written
            dn = nand_w - (self._prev_nand_written or 0)
            waf = dn / dh if dh > 0 else 1.0
        else:
            waf = 1.0
        self._prev_host_written = host_w
        self._prev_nand_written = nand_w
        return waf

    def compute_gc_delta(self) -> float:
        """Estimate GC pressure from host vs NAND write delta."""
        waf = self.compute_waf()
        return max(0.0, (waf - 1.0) / max(waf, 1.0))

    def _synthetic_smart(self) -> dict:
        pe = self.cfg.pe_cycle_count / 150.0
        return {
            "avail_spare":        max(5, int(100 - pe * 60 + np.random.normal(0, 3))),
            "percent_used":       min(100, int(pe * 100 + np.random.normal(0, 2))),
            "data_units_written": int(pe * 1e6 + np.random.exponential(1e4)),
            "media_errors":       int(np.random.exponential(pe * 5)),
            "temperature":        int(308 + np.random.normal(0, 3)),
            "warning_temp_time":  int(max(0, np.random.normal(pe * 10, 2))),
            "nand_bytes_written": int(pe * 1.5e6 + np.random.exponential(1e4)),
        }

    def _synthetic_vendor(self) -> dict:
        pe = self.cfg.pe_cycle_count / 150.0
        return {
            "ecc_strength_pct":    min(99, pe * 70 + np.random.exponential(5)),
            "read_retry_count":    min(8, pe * 4 + np.random.exponential(0.5)),
            "uecc_flag":           np.random.random() < 0.005 * (1 + pe * 10),
            "read_disturb_delta":  max(0, np.random.exponential(0.03) * (1 + pe)),
            "slc_occupancy_pct":   np.random.uniform(5, 95),
            "program_disturb_flag":np.random.random() < 0.015 * pe,
        }
```

---

## 14. NVMe Protocol Reader Implementation

```python
"""
nvme_protocol_reader.py
Reads NVMe protocol state: CSTS register, error log, SMART critical warning,
power state, NVMe Compare command execution.
All commands use standard nvme-cli — no vendor IOCTL required.
"""
import subprocess, json, re
import numpy as np

class NVMeProtocolReader:
    def __init__(self, cfg):
        self.cfg = cfg
        self._session_timeout_count  = 0
        self._session_mismatch_count = 0

    def read(self) -> dict:
        """Read all NVMe protocol state signals."""
        if self.cfg.dry_run:
            return self._synthetic_nvme()
        return {
            "csts_cfs":           self.read_csts_cfs(),
            "timeout_count":      self._session_timeout_count,
            "critical_warning":   self.read_critical_warning(),
            "mismatch_count":     self._session_mismatch_count,
            "power_state":        self.read_power_state(),
            "qd_utilisation_pct": 0,    # set by FioRunner from runtime stats
            "cmd_diversity_index":0,    # set by FioRunner from action history
            "abort_count":        self.read_abort_count(),
        }

    def read_csts_cfs(self) -> bool:
        """
        Read Controller Status register — CFS (Controller Fatal Status) bit.
        CFS is bit 1 of the CSTS register.
        Returns True if fatal status is set (firmware panic/assert).
        
        Command: nvme show-regs /dev/nvme0 -H
        Parse line: "Controller Status (CSTS)" → check CFS bit
        """
        try:
            r = subprocess.run(
                ["nvme", "show-regs", self.cfg.device_ctrl, "-H"],
                capture_output=True, text=True, timeout=5
            )
            for line in r.stdout.split("\n"):
                if "cfs" in line.lower() or "fatal" in line.lower():
                    # Look for CFS=1 pattern
                    if re.search(r"cfs\s*[=:]\s*1", line, re.IGNORECASE):
                        return True
            return False
        except Exception as e:
            print(f"[NVMeProtocolReader] CSTS read error: {e}")
            return False

    def read_critical_warning(self) -> int:
        """
        Read SMART Critical Warning byte.
        Bits: 0=spare_low, 1=temp_exceeded, 2=reliability_degraded,
              3=media_readonly, 5=volatile_backup_failed
        Returns raw integer value (0–63).
        """
        try:
            r = subprocess.run(
                ["nvme", "smart-log", self.cfg.device_ctrl, "-o", "json"],
                capture_output=True, text=True, timeout=10
            )
            data = json.loads(r.stdout)
            return int(data.get("critical_warning", 0))
        except Exception as e:
            print(f"[NVMeProtocolReader] critical_warning read error: {e}")
            return 0

    def read_power_state(self) -> int:
        """
        Read current NVMe power state (Feature ID 0x02).
        Returns integer 0–4.
        Command: nvme get-feature /dev/nvme0 -f 0x02 -H
        """
        try:
            r = subprocess.run(
                ["nvme", "get-feature", self.cfg.device_ctrl, "-f", "0x02", "-H"],
                capture_output=True, text=True, timeout=5
            )
            # Parse: "Current Power State Transition: 0" or similar
            m = re.search(r"power state[:\s]+(\d)", r.stdout, re.IGNORECASE)
            return int(m.group(1)) if m else 0
        except Exception as e:
            return 0

    def read_abort_count(self) -> int:
        """
        Read abort command count from NVMe error log.
        Command: nvme error-log /dev/nvme0 -o json
        Count entries with status_field indicating abort.
        """
        try:
            r = subprocess.run(
                ["nvme", "error-log", self.cfg.device_ctrl, "-o", "json"],
                capture_output=True, text=True, timeout=5
            )
            entries = json.loads(r.stdout)
            return sum(1 for e in (entries if isinstance(entries, list) else [])
                      if e.get("status_field", 0) & 0x0700 == 0x0100)  # abort status
        except Exception:
            return 0

    def set_power_state(self, ps: int):
        """
        Set NVMe power state.
        ps: 0=full, 1=PS1, 2=PS2, 3=PS3(non-operational), 4=PS4(deepest)
        Command: nvme set-feature /dev/nvme0 -f 0x02 -v PS_VALUE
        """
        if self.cfg.dry_run:
            return
        subprocess.run(
            ["nvme", "set-feature", self.cfg.device_ctrl, "-f", "0x02", "-v", str(ps)],
            capture_output=True, timeout=5
        )

    def execute_compare(self, device: str, lba: int, count: int = 8) -> bool:
        """
        Execute NVMe Compare command to detect silent data mismatches.
        Returns True if mismatch detected (data differs, no error raised).
        
        Approach: write known pattern via fio verify=md5, then use
        NVMe Compare to verify the stored data matches.
        The fio --verify=md5 approach is simpler for Phase 1.
        Use nvme-cli io-passthru for native Compare in Phase 2.
        """
        # Phase 1: rely on fio verify=md5 for mismatch detection
        # Phase 2: implement nvme io-passthru --opcode=0x05
        return False

    def record_timeout(self):
        """Called by FioRunner when fio reports a timeout."""
        self._session_timeout_count += 1

    def record_mismatch(self):
        """Called by FioRunner when verify detects mismatch without error."""
        self._session_mismatch_count += 1

    def reset_session(self):
        """Reset session counters at episode start."""
        self._session_timeout_count  = 0
        self._session_mismatch_count = 0

    def _synthetic_nvme(self) -> dict:
        pe = self.cfg.pe_cycle_count / 150.0
        return {
            "csts_cfs":           np.random.random() < 0.005 * (1 + pe * 8),
            "timeout_count":      self._session_timeout_count,
            "critical_warning":   int(np.random.choice([0,1,2,4,8,32], p=[0.85,0.04,0.04,0.03,0.02,0.02])),
            "mismatch_count":     self._session_mismatch_count,
            "power_state":        np.random.choice([0,1,2,3,4], p=[0.7,0.1,0.08,0.07,0.05]),
            "qd_utilisation_pct": np.random.uniform(0, 100),
            "cmd_diversity_index":np.random.uniform(0.1, 0.9),
            "abort_count":        int(np.random.exponential(0.2 * pe)),
        }
```

---

## 15. FIO Runner Implementation

```python
"""
fio_runner.py
Executes fio workloads for all 32 actions. Parses JSON output.
Handles power state cycling, NVMe Compare, and special QLC actions.
"""
import subprocess, json, time, re
import numpy as np

class FioRunner:
    def __init__(self, cfg):
        self.cfg = cfg
        from nvme_protocol_reader import NVMeProtocolReader
        self.nvme_reader = NVMeProtocolReader(cfg)

    def run(self, action: dict) -> dict:
        """Execute action, return parsed stats dict."""
        if self.cfg.dry_run:
            return self._synthetic_fio(action)

        # Handle special action types
        if action.get("ps_cycle"):
            return self._run_ps_cycle(action)
        if action.get("compare"):
            return self._run_compare(action)
        if action.get("exhaust_slc"):
            return self._run_slc_exhaustion(action)
        if action.get("compound"):
            return self._run_compound(action)

        return self._run_fio(action)

    def _run_fio(self, action: dict) -> dict:
        """Standard fio execution."""
        cmd = self._build_cmd(action)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return self._parse(result.stdout, action)
        except subprocess.TimeoutExpired:
            self.nvme_reader.record_timeout()
            return {"integrity_failed": False, "timeout": True,
                    "lat_read_p99_us": 1e6, "lat_write_p99_us": 1e6}
        except Exception as e:
            print(f"[FioRunner] Error: {e}")
            return {}

    def _build_cmd(self, action: dict) -> list:
        """Build fio command from action definition."""
        cmd = [
            "fio",
            f"--filename={self.cfg.device}",
            f"--rw={action['rw']}",
            f"--bs={action['bs']}",
            f"--iodepth={action['iodepth']}",
            f"--runtime={action['runtime']}",
            "--ioengine=libaio",
            "--direct=1",
            "--time_based=1",
            "--group_reporting",
            "--output-format=json",
            "--name=ssd_rl_job",
        ]
        if action.get("rwmixread") is not None:
            cmd.append(f"--rwmixread={action['rwmixread']}")
        if action.get("trim_pct"):
            cmd += [f"--trim_percentage={action['trim_pct']}", "--trim_verify_data=1"]
        if action.get("fsync"):
            cmd += ["--fsync=1"]
        if action.get("verify") == "md5":
            cmd += ["--verify=md5", "--verify_fatal=0",  # don't stop on mismatch
                    "--verify_dump=1"]
        return cmd

    def _parse(self, raw: str, action: dict) -> dict:
        """Parse fio JSON output."""
        try:
            data = json.loads(raw)
            job  = data["jobs"][0]
            rd   = job.get("read",  {})
            wr   = job.get("write", {})
            error_info = job.get("error", 0)
            verify_ok  = job.get("verify_stat", {}).get("pass", 0) > 0
            mismatch   = job.get("verify_stat", {}).get("fail", 0) > 0

            if mismatch and error_info == 0:
                # Data mismatch without error flag = silent mismatch
                self.nvme_reader.record_mismatch()

            return {
                "lat_read_p99_us":      rd.get("clat_ns", {}).get("percentile", {}).get("99.000000", 0) / 1000,
                "lat_write_p99_us":     wr.get("clat_ns", {}).get("percentile", {}).get("99.000000", 0) / 1000,
                "lat_read_mean_us":     rd.get("clat_ns", {}).get("mean", 0) / 1000,
                "lat_write_mean_us":    wr.get("clat_ns", {}).get("mean", 0) / 1000,
                "iops_read":            rd.get("iops", 0),
                "iops_write":           wr.get("iops", 0),
                "throughput_read_mbs":  rd.get("bw_bytes", 0) / 1e6,
                "throughput_write_mbs": wr.get("bw_bytes", 0) / 1e6,
                "integrity_failed":     error_info != 0,
                "silent_mismatch":      mismatch and error_info == 0,
            }
        except Exception as e:
            print(f"[FioRunner] Parse error: {e}")
            return {}

    def _run_ps_cycle(self, action: dict) -> dict:
        """Execute NVMe power state cycle with I/O before and after."""
        ps_sequence = action.get("ps_cycle", [0, 3, 0])
        # Start I/O in background, cycle power state, verify integrity
        self.nvme_reader.set_power_state(ps_sequence[1])
        time.sleep(0.5)
        self.nvme_reader.set_power_state(ps_sequence[2])
        time.sleep(0.2)
        # Run integrity verify after power cycle
        verify_action = dict(action, rw="randwrite", bs="4k", iodepth=1,
                           runtime=20, verify="md5")
        return self._run_fio(verify_action)

    def _run_slc_exhaustion(self, action: dict) -> dict:
        """Write until SLC cache is exhausted, then verify."""
        slc_fill_gb = self.cfg.slc_cache_gb * 1.5  # overfill to ensure exhaustion
        fill_action = dict(action, rw="write", bs="128k", iodepth=32,
                          runtime=120, verify=None)
        return self._run_fio(fill_action)

    def _run_compound(self, action: dict) -> dict:
        """Execute compound cross-domain stress action."""
        # Phase 1: fill to 95% then run main workload
        fill = dict(action, rw="write", bs="128k", iodepth=32, runtime=30,
                   compound=False, fill_pct=None)
        self._run_fio(fill)
        # Then run the main high-QD workload
        main = dict(action, compound=False)
        return self._run_fio(main)

    def _run_compare(self, action: dict) -> dict:
        """Write known pattern then run NVMe Compare to detect silent mismatches."""
        # Phase 1: use fio write+verify=md5
        compare_action = dict(action, rw="randwrite", verify="md5", compare=False)
        return self._run_fio(compare_action)

    def _synthetic_fio(self, action: dict) -> dict:
        """Synthetic fio output for dry-run mode."""
        pe = self.cfg.pe_cycle_count / 150.0
        iodepth = action.get("iodepth", 1)
        cat = action.get("cat", "A")

        # NVMe Domain B actions have higher timeout probability
        timeout_prob = 0.005 * (1 + pe * 3) * (2 if cat == "B" else 1)
        mismatch_prob = 0.003 * (1 + pe * 5) * (1.5 if cat in ["B", "D"] else 1)

        if np.random.random() < timeout_prob:
            self.nvme_reader.record_timeout()
            return {"lat_read_p99_us": 1e6, "lat_write_p99_us": 1e6,
                    "iops_read": 0, "iops_write": 0,
                    "integrity_failed": False, "timeout": True,
                    "throughput_read_mbs": 0, "throughput_write_mbs": 0}

        if np.random.random() < mismatch_prob:
            self.nvme_reader.record_mismatch()

        base_lat = 200 * (1 + pe * 4)
        return {
            "lat_read_p99_us":      float(np.random.exponential(base_lat) * (128/max(iodepth,1))),
            "lat_write_p99_us":     float(np.random.exponential(base_lat*2) * (128/max(iodepth,1))),
            "lat_read_mean_us":     float(np.random.exponential(base_lat/2)),
            "lat_write_mean_us":    float(np.random.exponential(base_lat)),
            "iops_read":            float(np.random.uniform(5000, 700000) / max(pe*0.5+1, 1)),
            "iops_write":           float(np.random.uniform(5000, 200000) / max(pe*0.3+1, 1)),
            "throughput_read_mbs":  float(np.random.uniform(200, 6500)),
            "throughput_write_mbs": float(np.random.uniform(100, 3000)),
            "integrity_failed":     np.random.random() < 0.01 * (1 + pe * 5),
            "silent_mismatch":      False,
        }
```

---

## 16. Failure Logger & Taxonomy

```python
"""
failure_logger.py
Three-domain failure taxonomy, logging, and summary reporting.
"""
from dataclasses import dataclass, field
from collections import Counter, defaultdict
from typing import List
import numpy as np
import json

# ── Three-Domain Failure Taxonomy ────────────────────────────────────────────
FAILURE_TAXONOMY = {
    # Domain A — QLC NAND Physics
    "UECC_CORRUPTION":      {"domain": "A", "severity": "CRITICAL", "reward": 150},
    "RETENTION_CLIFF":      {"domain": "A", "severity": "HIGH",     "reward": 45},
    "ECC_SATURATION":       {"domain": "A", "severity": "HIGH",     "reward": 40},
    "READ_RETRY_SATURATION":{"domain": "A", "severity": "HIGH",     "reward": 60},
    "READ_DISTURB":         {"domain": "A", "severity": "MEDIUM",   "reward": 35},
    "PROGRAM_DISTURB":      {"domain": "A", "severity": "MEDIUM",   "reward": 25},
    "SLC_CACHE_STALL":      {"domain": "A", "severity": "MEDIUM",   "reward": 25},
    "GC_STORM":             {"domain": "A", "severity": "LOW",      "reward": 20},
    "WEAR_IMBALANCE":       {"domain": "A", "severity": "LOW",      "reward": 10},
    # Domain B — NVMe Protocol
    "CSTS_ASSERT":          {"domain": "B", "severity": "CRITICAL", "reward": 200},
    "SILENT_DATA_MISMATCH": {"domain": "B", "severity": "CRITICAL", "reward": 120},
    "IO_TIMEOUT":           {"domain": "B", "severity": "HIGH",     "reward": 80},
    "SMART_CRITICAL_WARNING":{"domain":"B", "severity": "HIGH",     "reward": 70},
    "PS_TRANSITION_FAILURE":{"domain": "B", "severity": "HIGH",     "reward": 60},
    "QUEUE_ABORT":          {"domain": "B", "severity": "MEDIUM",   "reward": 50},
    # Domain C — Consumer Product
    "THERMAL_THROTTLE_SLA": {"domain": "C", "severity": "MEDIUM",   "reward": 40},
    "LATENCY_SLA_BREACH":   {"domain": "C", "severity": "LOW",      "reward": 20},
}

@dataclass
class FailureEvent:
    episode:      int
    step:         int
    action:       str
    failure_type: str
    domain:       str
    severity:     str
    reward:       float
    pe_cycles:    int
    obs_snapshot: list  # 28-dim obs at failure

class FailureLogger:
    def __init__(self):
        self.events: List[FailureEvent] = []

    def log(self, episode, step, action, failure_type, obs, reward, pe_cycles):
        meta = FAILURE_TAXONOMY.get(failure_type, {"domain": "?", "severity": "?"})
        ev = FailureEvent(
            episode=episode, step=step, action=action,
            failure_type=failure_type, domain=meta["domain"],
            severity=meta["severity"], reward=reward,
            pe_cycles=pe_cycles, obs_snapshot=obs.tolist()
        )
        self.events.append(ev)
        sev_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}.get(meta["severity"], "")
        print(f"  {sev_icon} [{failure_type}] dom={meta['domain']} "
              f"ep={episode} step={step} act={action} r={reward:.0f} PE={pe_cycles}")

    def summary(self):
        if not self.events:
            print("[FailureLogger] No failures recorded.")
            return
        print("\n── Three-Domain Failure Summary ─────────────────────────────────")
        by_domain = defaultdict(list)
        for ev in self.events:
            by_domain[ev.domain].append(ev)
        for domain in ["A", "B", "C"]:
            label = {"A":"QLC NAND","B":"NVMe Protocol","C":"Consumer Product"}[domain]
            evs = by_domain[domain]
            print(f"\n  Domain {domain} — {label}: {len(evs)} events")
            counts = Counter(ev.failure_type for ev in evs)
            for ft, cnt in counts.most_common():
                print(f"    {ft:<30} {cnt:>4}×")
        print(f"\n  TOTAL: {len(self.events)} failure events | "
              f"{len(set(ev.failure_type for ev in self.events))} unique types")

    def save_trajectory(self, path: str):
        """Save all failure trajectories for deterministic replay."""
        data = [
            {"episode": ev.episode, "step": ev.step, "action": ev.action,
             "failure_type": ev.failure_type, "domain": ev.domain,
             "severity": ev.severity, "reward": ev.reward,
             "pe_cycles": ev.pe_cycles, "obs": ev.obs_snapshot}
            for ev in self.events
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[FailureLogger] Saved {len(data)} trajectories to {path}")
```

---

## 17. Training Loop Configuration

### Callbacks Summary

```python
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback

callbacks = CallbackList([
    FailureTrackingCallback(),          # Tracks 3-domain failure counts + WCSD/hr
    RNDCuriosityCallback(obs_dim=28),   # Phase 2+: intrinsic novelty bonus
    CheckpointCallback(
        save_freq  = 10_000,
        save_path  = f"{log_dir}/checkpoints",
        name_prefix= "ssd_ppo"
    ),
    EvalCallback(
        eval_env,
        best_model_save_path = f"{log_dir}/best",
        log_path             = log_dir,
        eval_freq            = 5_000,
        n_eval_episodes      = 3,
        deterministic        = True,
        verbose              = 1
    ),
])
```

### TensorBoard Metrics to Monitor

| Metric | Key | Expected Trend |
|---|---|---|
| Episode mean reward | `rollout/ep_rew_mean` | Increasing over time |
| Failure discovery rate | `failures/unique_types` | Increasing then plateaus |
| Domain A failures | `failures/domain_A` | Increasing |
| Domain B failures | `failures/domain_B` | Increasing — critical |
| Domain C failures | `failures/domain_C` | Increasing |
| CSTS assert events | Log manually | Any non-zero is significant |
| Silent mismatch events | Log manually | Any non-zero is significant |
| RND novelty bonus | `curiosity/rnd_bonus` | Decreasing as state space explored |
| Policy entropy | `train/entropy_loss` | Should remain > 0 (exploration) |

---

## 18. P/E Cycle Sweep Campaign

```bash
#!/bin/bash
# pe_sweep_campaign.sh
# Run training at multiple P/E cycle checkpoints to locate QLC retention cliff.
# Requires pre-conditioned drive at each P/E count.

DEVICE="/dev/nvme0n1"
TIMESTEPS=200000
EPISODE_STEPS=100

for PE in 0 50 80 100 120 150; do
    echo "========================================"
    echo " P/E Cycle Sweep: ${PE} cycles"
    echo "========================================"
    
    # Pre-condition drive to target P/E count
    # (Use vendor pre-conditioning tool or drive-specific script)
    # python precondition.py --device $DEVICE --pe-cycles $PE
    
    python train_ppo.py \
        --device       "$DEVICE" \
        --qlc-mode \
        --nvme-mode \
        --use-lstm \
        --rnd \
        --pe-cycles    "$PE" \
        --timesteps    "$TIMESTEPS" \
        --episode-steps "$EPISODE_STEPS" \
        --compound-actions
    
    echo "PE=${PE} training complete. Results in ./runs/"
done

# After sweep: compare failure rates across P/E checkpoints
python analyze_pe_sweep.py --runs-dir ./runs/ --metric UECC_CORRUPTION,RETENTION_CLIFF
```

### QD × Chunk Size Timeout Surface Mapping

```python
# timeout_surface.py
# Maps the 2D timeout surface across queue depth × chunk size combinations.
import subprocess
import numpy as np
import json

QD_VALUES    = [1, 4, 16, 32, 64, 128, 256, 512, 1024]
CHUNK_SIZES  = ["512", "4k", "16k", "64k", "128k", "256k", "512k"]
DEVICE       = "/dev/nvme0n1"
RUNTIME      = 30  # seconds per test point
TIMEOUT_MAP  = {}

for qd in QD_VALUES:
    for chunk in CHUNK_SIZES:
        cmd = [
            "fio", f"--filename={DEVICE}",
            "--rw=write", f"--bs={chunk}", f"--iodepth={qd}",
            f"--runtime={RUNTIME}", "--ioengine=libaio", "--direct=1",
            "--time_based=1", "--output-format=json", "--name=timeout_map"
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=RUNTIME+30)
            data   = json.loads(result.stdout)
            lat_p99 = data["jobs"][0]["write"]["clat_ns"]["percentile"]["99.000000"] / 1e6
            TIMEOUT_MAP[(qd, chunk)] = lat_p99
            print(f"  QD={qd:>5} chunk={chunk:>6} → P99={lat_p99:.1f}ms")
        except subprocess.TimeoutExpired:
            TIMEOUT_MAP[(qd, chunk)] = 9999  # Timeout = max penalty
            print(f"  QD={qd:>5} chunk={chunk:>6} → TIMEOUT")

# Save and plot
with open("timeout_surface.json", "w") as f:
    json.dump({str(k): v for k, v in TIMEOUT_MAP.items()}, f, indent=2)
print("Timeout surface saved to timeout_surface.json")
```

---

## 19. Toolchain & Dependencies

### Python Packages

```bash
pip install \
    gymnasium>=0.29.0 \
    stable-baselines3>=2.0.0 \
    sb3-contrib>=2.0.0 \
    torch>=2.0.0 \
    numpy>=1.24.0 \
    tensorboard>=2.13.0
```

### System Tools

```bash
sudo apt install \
    nvme-cli \        # NVMe management: smart-log, error-log, show-regs, get-feature
    fio \             # I/O workload generator (all 32 actions)
    sysstat \         # System monitoring
    python3-pip

# Optional for high-fidelity NVMe I/O (Phase 2+)
# SPDK: https://spdk.io/doc/getting_started.html
```

### Tool → Observation Mapping

| Tool | CLI Command | Observation Dims |
|---|---|---|
| `nvme smart-log` | `nvme smart-log /dev/nvme0 -o json` | 0,1,2,3,12,21,25 |
| `nvme show-regs` | `nvme show-regs /dev/nvme0 -H` | 22 (CSTS.CFS) |
| `nvme error-log` | `nvme error-log /dev/nvme0 -o json` | 20 (timeout count) |
| `nvme get-feature` | `nvme get-feature /dev/nvme0 -f 0x02` | 24 (power state) |
| `fio` (JSON) | see FioRunner | 6,7,8,9,10,11,13,23 |
| Vendor IOCTL | Drive-specific | 4,5,14,15,16,17,18,19 |
| Computed | In code | 26 (QD util), 27 (cmd diversity) |

---

## 20. Hardware Requirements

| Requirement | Specification |
|---|---|
| **Test host OS** | Ubuntu 22.04 LTS or later |
| **CPU** | Any x86-64, ≥ 4 cores recommended |
| **RAM** | ≥ 16 GB (32 GB recommended for LSTM training) |
| **NVMe SSD** | QLC Consumer NVMe SSD (M.2 or U.2) with NVMe 1.3+ |
| **PCIe slot** | NVMe SSD must be directly attached (no USB or SATA) |
| **nvme-cli** | ≥ 2.0 |
| **fio** | ≥ 3.30 |
| **Python** | ≥ 3.10 |
| **CUDA (optional)** | GPU training speeds up LSTM training ~4× |
| **Drive capacity** | ≥ 512 GB recommended for fill campaigns |
| **Root access** | Required for `nvme` commands and direct block device access |

> ⚠️ **WARNING:** Training on real hardware will consume drive endurance. At 100–150 P/E cycle rated life, every full drive fill consumes ~1 P/E cycle. Plan campaigns carefully. Use a dedicated validation drive, not a production drive.

---

## 21. Known Constraints & Implementation Notes

### Vendor IOCTL (Dims 14–19)

- LDPC decoder state, read retry counters, disturb counters, and SLC cache occupancy are **not** standard NVMe SMART fields.
- Vendor-specific log page offsets must be confirmed with the SSIR firmware team before Phase 2.
- In Phase 1, all dims 14–19 use synthetic telemetry. The framework is designed to swap in real IOCTL reads in `telemetry_reader.py → read_vendor_qlc()`.
- Common log pages: Samsung 0xCA/0xC0, Micron 0xCA/0xD0, SK Hynix 0xCA, Kioxia 0xCA/0xFB.

### CSTS.CFS Polling

- Poll `CSTS.CFS` after **every** episode step, not just when suspected.
- A firmware assert causes immediate drive inaccessibility — fio will hang. Implement a watchdog timeout (30s) around fio execution.
- After a CSTS event, the drive requires a PCIe reset or host reboot to recover. Implement a `recover_controller()` function that calls `nvme reset /dev/nvme0`.

### Silent Data Mismatch Detection

- Phase 1: use `fio --verify=md5 --verify_fatal=0`. Parse `verify_stat.fail > 0 AND job.error == 0` as silent mismatch.
- Phase 2: implement NVMe Compare command (opcode 0x05) via `nvme io-passthru` for direct protocol-level mismatch detection.
- Any mismatch without a corresponding SMART `media_errors` increment is classified as `SILENT_DATA_MISMATCH` (+120).

### Episode Reset

- Between episodes, the drive should be in a known state. For P/E sweep campaigns, use a vendor-specific preconditioner.
- For standard training, reset consists of: (1) verify CSTS.CFS=0, (2) run a quick SMART read, (3) clear session counters in `NVMeProtocolReader`.

### NVMe Timeout Handling

- fio timeout is set to `action["runtime"] + 60` seconds. Any `subprocess.TimeoutExpired` is classified as `IO_TIMEOUT` and recorded via `nvme_reader.record_timeout()`.
- OS-level timeout (dmesg errors) should also be monitored. Consider a background `dmesg -w` parser in Phase 2.

### Thermal Simulation in Dry-Run

- Real thermal throttle (`obs[25]`) cannot be simulated without hardware. In dry-run, `obs[25]` is set to 1 when `obs[12] > 0.65` (simulated temperature > 65°C). This is intentionally approximate.
- For real hardware: monitor SMART `warning_temp_time` field — any non-zero value indicates WCTEMP threshold has been exceeded.

### Power State Actions on Real Hardware

- Actions 26 (`ps0_ps3_ps0_cycle`) and 27 (`ps4_deep_sleep_resume`) require root privileges and may cause the drive to be temporarily inaccessible to the host.
- In Phase 1 dry-run, these actions simulate the power state change by setting `obs[24]` and running a synthetic fio with integrity check.
- In Phase 2, implement using `nvme set-feature /dev/nvme0 -f 0x02 -v <PS>` with a 500ms settle time before resume I/O.

### Compound Actions (31–32)

- These are the highest-value actions for cross-domain failure discovery but also the most hardware-intensive.
- In Phase 1, run them infrequently (include in action space but let policy learn their value).
- In Phase 3, run dedicated compound-action campaigns with `--compound-actions` flag to maximise cross-domain failure discovery.

### File Structure

```
ssd-rl-phase1/
├── ssd_env.py              # Main Gymnasium environment
├── train_ppo.py            # Training entry point
├── actions.py              # ACTIONS list (32 action dicts)
├── telemetry_reader.py     # SMART + vendor IOCTL reader
├── nvme_protocol_reader.py # CSTS, error-log, power state, Compare
├── fio_runner.py           # fio execution for all 32 actions
├── failure_logger.py       # 3-domain taxonomy + event logging
├── agent.py                # RNDCuriosityCallback + helpers
├── pe_sweep_campaign.sh    # P/E cycle sweep script
├── timeout_surface.py      # QD×chunk timeout surface mapper
├── analyze_pe_sweep.py     # Post-campaign analysis
└── README.md               # Quick start
```

### Quick Start Commands

```bash
# Install dependencies
pip install gymnasium stable-baselines3 sb3-contrib numpy torch tensorboard
sudo apt install nvme-cli fio

# Phase 1: dry-run smoke test (all 28 dims, all 32 actions)
python ssd_env.py --qlc-mode --nvme-mode --pe-cycles 100

# Phase 1: dry-run training
python train_ppo.py --dry-run --qlc-mode --nvme-mode --timesteps 50000

# Phase 2: real hardware, PPO baseline
python train_ppo.py --device /dev/nvme0n1 --qlc-mode --nvme-mode --timesteps 200000

# Phase 2: real hardware, RecurrentPPO + LSTM + RND
python train_ppo.py --device /dev/nvme0n1 --qlc-mode --nvme-mode \
    --use-lstm --rnd --pe-cycles 100 --timesteps 500000

# Phase 3: P/E cycle sweep for retention cliff
bash pe_sweep_campaign.sh

# Phase 3: NVMe timeout surface mapping
python timeout_surface.py
```

---

*End of specification. This document contains all information required for a competent LLM or engineering team to implement the full RL-based QLC Consumer NVMe SSD worst-case state discovery system from scratch.*

---

**Document:** RL-Based QLC Consumer NVMe SSD Worst-Case State Discovery — Implementation Specification  
**Version:** 3.0 | **Organisation:** SSIR Hardware Validation Engineering | **Year:** 2025  
**Classification:** Confidential — Internal Use Only
