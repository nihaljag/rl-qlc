"""Edge-triggered taxonomy event detection from telemetry deltas.

The simulator emits events from its own physics. On hardware we instead read
raw telemetry each step and classify failures by comparing this step's snapshot
to the previous one. The thresholds here mirror the simulator's edge logic so a
failure means the same thing in both worlds — keep them in sync when you tune
either side.

Pure function: (prev, cur, action, fio, extras) -> list[str].
"""

from __future__ import annotations

from .base import TelemetrySnapshot


def detect_events(prev: TelemetrySnapshot, cur: TelemetrySnapshot, action: dict,
                  fio: dict, *, disturb_delta: float, abort_delta: int,
                  sla_read_us: float, pe_rated: float) -> list[str]:
    ev: list[str] = []
    qd = int(action.get("iodepth", 1))
    pe_norm = min(1.5, cur.pe_cycles / max(pe_rated, 1.0))

    # ── Domain B: NVMe protocol ──────────────────────────────────────────────
    if cur.csts and not prev.csts:
        ev.append("CSTS_ASSERT")
    if cur.timeout_count > prev.timeout_count or fio.get("timeout"):
        ev.append("IO_TIMEOUT")
        if qd >= 512:
            ev.append("QUEUE_ABORT")
    elif abort_delta > 0 and qd >= 512:
        ev.append("QUEUE_ABORT")
    if fio.get("silent_mismatch") or cur.mismatch_count > prev.mismatch_count:
        ev.append("SILENT_DATA_MISMATCH")
    new_bits = cur.critical_warning & ~prev.critical_warning
    if new_bits:
        ev.append("SMART_CRITICAL_WARNING")
    if action.get("ps_cycle") and fio.get("integrity_failed"):
        ev.append("PS_TRANSITION_FAILURE")

    # ── Domain A: QLC NAND physics ───────────────────────────────────────────
    if (cur.uecc and not prev.uecc) or (fio.get("integrity_failed")
                                        and cur.media_errors > prev.media_errors):
        ev.append("UECC_CORRUPTION")
    # retention cliff: worn + hot + ecc spiking, first crossing
    ret_now = pe_norm > 0.5 and cur.temp_c > 60.0 and cur.ecc_used > 0.7
    ret_prev = (prev.pe_cycles / max(pe_rated, 1.0)) > 0.5 and prev.temp_c > 60.0 and prev.ecc_used > 0.7
    if ret_now and not ret_prev:
        ev.append("RETENTION_CLIFF")
    if cur.ecc_used > 0.9 and prev.ecc_used <= 0.9:
        ev.append("ECC_SATURATION")
    if cur.read_retry >= 7.0 and prev.read_retry < 7.0:
        ev.append("READ_RETRY_SATURATION")
    if disturb_delta > 0.1:
        ev.append("READ_DISTURB")
    if cur.program_disturb > 0.5 and action.get("adjacent_page"):
        ev.append("PROGRAM_DISTURB")
    if cur.slc_free_pct < 5.0 and prev.slc_free_pct >= 5.0:
        ev.append("SLC_CACHE_STALL")
    if cur.waf > 3.0 and cur.spare_pct < 20.0 and not (prev.waf > 3.0 and prev.spare_pct < 20.0):
        ev.append("GC_STORM")
    if cur.percent_used > 80.0 and prev.percent_used <= 80.0:
        ev.append("WEAR_IMBALANCE")

    # ── Domain C: consumer product ───────────────────────────────────────────
    lat = fio.get("lat_read_p99_us", cur.lat_read_p99_us)
    if cur.throttled and lat > sla_read_us and not prev.throttled:
        ev.append("THERMAL_THROTTLE_SLA")
    elif lat > sla_read_us and prev.lat_read_p99_us <= sla_read_us:
        ev.append("LATENCY_SLA_BREACH")
    return ev
