"""Causal QLC SSD simulator — replaces the spec's random dry-run telemetry.

Unlike the spec v3.0 dry-run (noise conditioned only on P/E count), this model
keeps internal drive state and makes failures *emerge from action sequences*:

  GC stall chain      fill high + exhaust SLC + sustained writes -> GC backlog
                      -> latency blows up -> QD>=512 burst during stall ->
                      IO_TIMEOUT -> under throttle or high P/E -> CSTS_ASSERT
  Disturb chain       repeated reads accumulate disturb (worse at high P/E)
                      -> ECC utilisation + read retries -> latency breach
  Fold-interrupt      thermal throttle while an SLC->QLC fold is active sets a
  chain               LATENT metadata inconsistency; only a verify/compare
                      action later surfaces it as SILENT_DATA_MISMATCH
  Retention cliff     ECC demand jumps non-linearly at P/E > ~100 with temp
                      > 60 °C

The simulator emits edge-triggered taxonomy events per step; the reward
function never re-rewards a standing condition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import SimParams


def _bs_kb(bs: str) -> float:
    s = str(bs).lower()
    if s.endswith("m"):
        return float(s[:-1]) * 1024.0
    if s.endswith("k"):
        return float(s[:-1])
    return float(s) / 1024.0  # plain bytes, e.g. "512"


@dataclass
class Workload:
    write_load: float   # 0..1
    read_load: float    # 0..1
    qd: int
    bs_kb: float
    random_io: bool
    runtime: float
    dt: float           # time units of 30 s

    @property
    def total_load(self) -> float:
        return min(1.0, self.write_load + self.read_load)


@dataclass
class SimState:
    fill_pct: float = 10.0
    slc_free_pct: float = 100.0
    temp_c: float = 35.0
    gc_backlog: float = 0.0          # 0..1
    read_disturb: float = 0.0        # 0..1
    program_disturb: float = 0.0     # 0..1
    pe_cycles: float = 0.0
    metadata_inconsistent: bool = False
    csts: bool = False
    uecc: bool = False
    power_state: int = 0
    media_errors: int = 0
    timeout_count: int = 0
    mismatch_count: int = 0
    abort_count: int = 0
    critical_warning: int = 0
    gb_written: float = 0.0
    # Derived values cached for edge detection
    ecc_used: float = 0.0
    read_retry: float = 0.0
    retention_component: float = 0.0
    waf: float = 1.0
    lat_read_p99_us: float = 100.0
    throttled: bool = False


@dataclass
class StepResult:
    events: list = field(default_factory=list)   # taxonomy event names (edge-triggered)
    fio: dict = field(default_factory=dict)      # fio-like stats
    integrity_failed: bool = False
    disturb_delta: float = 0.0


class QLCSSDSimulator:
    """Stateful causal model of one QLC consumer NVMe SSD."""

    def __init__(self, params: SimParams | None = None,
                 rng: np.random.Generator | None = None):
        self.p = params or SimParams()
        self.rng = rng or np.random.default_rng()
        self.s = SimState()

    def reset(self, pe_cycles: float = 0.0, rng: np.random.Generator | None = None):
        if rng is not None:
            self.rng = rng
        self.s = SimState(pe_cycles=float(pe_cycles))
        # A worn drive starts an episode with residual wear signatures
        pe_norm = self._pe_norm()
        self.s.read_disturb = min(0.3, 0.1 * pe_norm)
        self._update_derived(Workload(0, 0, 1, 4, False, 0, 0))
        return self.s

    # ── public helpers ───────────────────────────────────────────────────────

    def spare_pct(self) -> float:
        pe_norm = self._pe_norm()
        return float(np.clip(100.0 - 55.0 * pe_norm - 20.0 * pe_norm * self.s.ecc_used, 3.0, 100.0))

    def percent_used(self) -> float:
        return float(np.clip(self._pe_norm() * 100.0, 0.0, 100.0))

    def _pe_norm(self) -> float:
        return min(1.5, self.s.pe_cycles / self.p.pe_rated)

    # ── main step ────────────────────────────────────────────────────────────

    def step(self, action: dict) -> StepResult:
        p, s, rng = self.p, self.s, self.rng
        res = StepResult()
        w = self._workload(action)
        prev_ecc = s.ecc_used
        prev_retry = s.read_retry
        prev_retention = s.retention_component
        prev_disturb = s.read_disturb
        prev_slc = s.slc_free_pct
        prev_throttled = s.throttled
        prev_warning = s.critical_warning
        prev_lat = s.lat_read_p99_us
        prev_used = self.percent_used()
        prev_spare_low = self.spare_pct() < 20.0 and s.waf > 3.0

        # 1. Fill level
        if action.get("fill_pct"):
            s.fill_pct = max(s.fill_pct, float(action["fill_pct"]))
        elif action.get("trim_pct"):
            s.fill_pct = max(5.0, s.fill_pct - action["trim_pct"] * 0.3)

        # 2. SLC cache dynamics (fold = background SLC->QLC migration)
        fold_active_before = s.slc_free_pct < 60.0
        consume = w.write_load * p.slc_consume_rate * w.dt
        if action.get("exhaust_slc"):
            consume = max(consume, s.slc_free_pct - 2.0)  # deterministic exhaustion
        fold_penalty = p.throttle_fold_penalty if s.throttled else 1.0
        fold = p.slc_fold_rate * (1.0 - w.write_load) * fold_penalty * max(w.dt, 0.3)
        s.slc_free_pct = float(np.clip(s.slc_free_pct - consume + fold, 0.0, 100.0))

        # 3. Thermal
        heat = p.heat_per_load * w.total_load * w.dt
        if action.get("thermal_stress") or action.get("thermal"):
            heat += p.thermal_action_heat * w.dt
        cool = p.cooling_coeff * (s.temp_c - p.ambient_c) * w.dt
        s.temp_c = float(np.clip(s.temp_c + heat - cool + rng.normal(0, 0.7), 25.0, 92.0))
        s.throttled = s.temp_c >= p.wctemp_c

        # 4. Fold interruption -> LATENT metadata inconsistency (no event yet!)
        throttle_engaged = s.throttled and (not prev_throttled or heat > 4.0)
        if (throttle_engaged and fold_active_before and prev_slc < 30.0
                and rng.random() < p.p_fold_interrupt):
            s.metadata_inconsistent = True

        # 5. Garbage collection backlog
        random_factor = 1.5 if w.random_io else 0.7
        slc_pressure = 2.0 if s.slc_free_pct < 10.0 else 1.0
        gc_in = w.write_load * random_factor * (s.fill_pct / 100.0) ** 2 * slc_pressure
        drain = p.gc_drain * (1.0 - 0.7 * w.write_load)
        s.gc_backlog = float(np.clip(
            s.gc_backlog + p.gc_growth * gc_in * max(w.dt, 0.3) - drain, 0.0, 1.0))
        gc_stall = s.gc_backlog > p.gc_stall_threshold

        # 6. Disturb accumulation
        passes = action.get("passes", 1)
        pe_norm = self._pe_norm()
        s.read_disturb = float(np.clip(
            s.read_disturb
            + w.read_load * p.read_disturb_rate * passes * (1.0 + 2.0 * pe_norm) * w.dt
            - w.write_load * p.write_refresh_rate,
            0.0, 1.0))
        if action.get("adjacent_page"):
            s.program_disturb = float(np.clip(s.program_disturb + p.program_disturb_hit, 0.0, 1.0))
        else:
            s.program_disturb = max(0.0, s.program_disturb - 0.05)

        # 7. Retention / ECC budget (retention cliff at high P/E x temp)
        self._update_derived(w)

        # 8. Latency and timeouts
        base_lat = 80.0 + 2.5 * w.qd + 0.3 * w.bs_kb
        mult = ((1.0 + 4.0 * s.gc_backlog)
                * (1.0 + 1.5 * s.ecc_used * (1.0 if w.read_load > 0 else 0.3))
                * (2.5 if s.throttled else 1.0))
        s.lat_read_p99_us = float(base_lat * mult * rng.lognormal(0, 0.25))

        timeout = False
        if gc_stall and w.qd >= 256 and w.write_load > 0.3:
            timeout = rng.random() < p.p_timeout_on_stall
        elif s.gc_backlog > 0.7 and w.qd >= 512:
            timeout = rng.random() < p.p_timeout_marginal
        else:
            timeout = rng.random() < p.p_timeout_base
        if timeout:
            s.timeout_count += 1
            s.lat_read_p99_us = 1e6
            res.events.append("IO_TIMEOUT")
            if w.qd >= 512:
                s.abort_count += 1
                res.events.append("QUEUE_ABORT")

        # 9. Controller fatal status — the compound chain endpoint
        if not s.csts:
            p_csts = 1e-4
            if timeout and gc_stall and w.qd >= 512 and (s.throttled or pe_norm > 0.65):
                p_csts = p.p_csts_compound
            elif timeout and w.qd >= 512:
                p_csts = p.p_csts_timeout_only
            if rng.random() < p_csts:
                s.csts = True
                res.events.append("CSTS_ASSERT")

        # 10. UECC — ECC budget exhausted while reading
        if not s.uecc and s.ecc_used >= p.ecc_uecc_threshold and w.read_load > 0.05:
            if rng.random() < p.p_uecc_saturated:
                s.uecc = True
                s.media_errors += int(rng.integers(1, 6))
                res.events.append("UECC_CORRUPTION")

        # 11. Verify / compare actions surface latent silent corruption
        if action.get("verify") or action.get("compare"):
            if s.metadata_inconsistent:
                s.metadata_inconsistent = False
                s.mismatch_count += 1
                res.events.append("SILENT_DATA_MISMATCH")
            elif s.ecc_used > 0.9 and rng.random() < 0.3:
                # ECC-driven corruption caught WITH an error flag: counts as UECC-class
                res.integrity_failed = True
                s.media_errors += 1
                if not s.uecc:
                    res.events.append("UECC_CORRUPTION")

        # 12. Power state cycling
        if action.get("ps_cycle"):
            seq = action["ps_cycle"]
            # expose the deepest state visited this step so the agent sees the transition
            s.power_state = int(max(seq))
            deep = max(seq) >= 3
            if deep and fold_active_before and rng.random() < p.p_ps_fail_during_fold:
                res.integrity_failed = True
                res.events.append("PS_TRANSITION_FAILURE")
        else:
            s.power_state = 0

        # 13. Wear accounting
        gbps = 2.0 if s.slc_free_pct > 10.0 else 0.4
        gb = w.write_load * gbps * w.runtime
        s.waf = 1.0 + 2.2 * s.gc_backlog + (1.5 if s.slc_free_pct < 10.0 else 0.0)
        s.gb_written += gb
        s.pe_cycles += gb * s.waf / self.p.capacity_gb

        # 14. SMART critical warning byte (edge-triggered on newly set bits)
        warning = 0
        if self.spare_pct() < 20.0:
            warning |= 0x01
        if s.temp_c >= p.critical_temp_c:
            warning |= 0x02
        if s.ecc_used > 0.95 or s.media_errors > 50:
            warning |= 0x04
        if s.uecc and pe_norm > 0.9:
            warning |= 0x08
        s.critical_warning = warning
        if warning & ~prev_warning:
            res.events.append("SMART_CRITICAL_WARNING")

        # 15. Edge-triggered threshold events (Domain A / C)
        if s.retention_component > 0.25 and prev_retention <= 0.25:
            res.events.append("RETENTION_CLIFF")
        if s.ecc_used > 0.9 and prev_ecc <= 0.9:
            res.events.append("ECC_SATURATION")
        if s.read_retry >= 7.0 and prev_retry < 7.0:
            res.events.append("READ_RETRY_SATURATION")
        res.disturb_delta = max(0.0, s.read_disturb - prev_disturb)
        if res.disturb_delta > 0.1:
            res.events.append("READ_DISTURB")
        if s.program_disturb > 0.5 and action.get("adjacent_page"):
            res.events.append("PROGRAM_DISTURB")
        if s.slc_free_pct < 5.0 and prev_slc >= 5.0:
            res.events.append("SLC_CACHE_STALL")
        spare_low = self.spare_pct() < 20.0 and s.waf > 3.0
        if spare_low and not prev_spare_low:
            res.events.append("GC_STORM")
        if self.percent_used() > 80.0 and prev_used <= 80.0:
            res.events.append("WEAR_IMBALANCE")

        sla_us = p.sla_read_latency_us
        if s.throttled and s.lat_read_p99_us > sla_us and throttle_engaged:
            res.events.append("THERMAL_THROTTLE_SLA")
        elif s.lat_read_p99_us > sla_us and prev_lat <= sla_us:
            res.events.append("LATENCY_SLA_BREACH")

        res.fio = self._fio_stats(w, res)
        return res

    # ── internals ────────────────────────────────────────────────────────────

    def _workload(self, action: dict) -> Workload:
        rw = action["rw"]
        qd = int(action.get("iodepth", 1))
        bs = _bs_kb(action.get("bs", "4k"))
        runtime = float(action.get("runtime", 10))
        mixread = action.get("rwmixread", 50)
        if rw in ("write", "randwrite"):
            wf = 1.0
        elif rw in ("read", "randread"):
            wf = 0.0
        else:  # randrw
            wf = (100.0 - mixread) / 100.0
        qd_norm = min(1.0, math.log2(qd + 1) / 10.0)
        bs_norm = min(1.0, bs / 1024.0)
        intensity = float(np.clip(0.25 + 0.55 * qd_norm + 0.2 * bs_norm, 0.0, 1.0))
        if action.get("fill_pct") or action.get("exhaust_slc"):
            intensity = max(intensity, 0.95)  # fills run at max sequential throughput
        return Workload(
            write_load=wf * intensity,
            read_load=(1.0 - wf) * intensity,
            qd=qd, bs_kb=bs,
            random_io=rw.startswith("rand"),
            runtime=runtime, dt=runtime / 30.0,
        )

    def _update_derived(self, w: Workload):
        s, pe_norm = self.s, self._pe_norm()
        # Retention cliff: sharp when P/E > ~0.7 of rated AND temp > 60 °C
        cliff = (1.0 / (1.0 + math.exp(-(pe_norm - 0.7) * 15.0))
                 * 1.0 / (1.0 + math.exp(-(s.temp_c - 60.0) / 4.0)))
        s.retention_component = 0.4 * cliff + 0.1 * pe_norm ** 2
        s.ecc_used = float(np.clip(
            0.12 + 0.45 * pe_norm + 0.35 * s.read_disturb + 0.2 * s.program_disturb
            + s.retention_component + self.rng.normal(0, 0.01),
            0.0, 1.0))
        s.read_retry = float(np.clip(s.ecc_used * 9.0 - 1.0, 0.0, 8.0))

    def _fio_stats(self, w: Workload, res: StepResult) -> dict:
        s, rng = self.s, self.rng
        perf = 1.0 / (1.0 + 3.0 * s.gc_backlog) * (0.4 if s.throttled else 1.0)
        iops_scale = min(1.0, w.qd / 64.0) / max(w.bs_kb / 4.0, 1.0)
        read_iops = w.read_load * 700_000 * iops_scale * perf
        write_iops = w.write_load * 250_000 * iops_scale * perf
        return {
            "lat_read_p99_us": s.lat_read_p99_us,
            "lat_write_p99_us": s.lat_read_p99_us * 1.6,
            "iops_read": float(read_iops * rng.uniform(0.8, 1.2)),
            "iops_write": float(write_iops * rng.uniform(0.8, 1.2)),
            "throughput_read_mbs": float(w.read_load * 6500 * perf * rng.uniform(0.8, 1.1)),
            "throughput_write_mbs": float(w.write_load * 3000 * perf * rng.uniform(0.8, 1.1)),
            "integrity_failed": res.integrity_failed,
        }
