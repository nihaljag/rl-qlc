"""HardwareBackend — drives a real QLC NVMe SSD on Linux.

Data flow per step:
  action -> FioRunner (real fio) -> ProtocolReader (CSTS/abort/PS)
         -> SmartReader (spare/temp/wear/errors) -> VendorReader (dims 14-19,
            or SMART-derived proxies) -> TelemetrySnapshot
         -> detect_events(prev, cur) -> StepOutcome

Safety: construction runs `safety.preflight`. A CSTS.CFS during a step triggers
`recover_controller`; the episode terminates regardless (the env checks
snapshot.csts). Endurance is tracked every step and the runner stops when the
budget is spent.

This module is import-safe on any OS. It only shells out when actually stepped,
which only happens on the Linux host after preflight passes.
"""

from __future__ import annotations

import numpy as np

from ..config import SimParams
from ..hw import safety
from ..hw.endurance import EnduranceTracker
from ..hw.fio_runner import FioRunner
from ..hw.protocol_reader import ProtocolReader
from ..hw.smart_reader import SmartReader
from ..hw.vendor import VendorConfig, VendorReader
from .base import Backend, StepOutcome, TelemetrySnapshot
from .event_detect import detect_events


class HardwareBackend(Backend):
    def __init__(self, device: str, device_ctrl: str, *,
                 allow_destructive: bool = False,
                 serial_allowlist: list[str] | None = None,
                 vendor_config: VendorConfig | None = None,
                 sim_params: SimParams | None = None,
                 ioengine: str = "io_uring",
                 endurance: EnduranceTracker | None = None,
                 recover_on_assert: bool = True):
        safety.preflight(device, device_ctrl,
                         allow_destructive=allow_destructive,
                         serial_allowlist=serial_allowlist)
        self.device = device
        self.device_ctrl = device_ctrl
        self.params = sim_params or SimParams()
        self.smart = SmartReader(device_ctrl)
        self.proto = ProtocolReader(device_ctrl)
        self.vendor = VendorReader(device_ctrl, vendor_config or VendorConfig())
        self.fio = FioRunner(device, ioengine=ioengine)
        self.endurance = endurance
        self.recover_on_assert = recover_on_assert

        self._prev = TelemetrySnapshot()
        self._prev_disturb_raw: float | None = None
        self._session_timeouts = 0
        self._session_mismatches = 0
        self._prev_abort = 0

    # ── Backend API ──────────────────────────────────────────────────────────

    def reset(self, pe_cycles: float, rng) -> TelemetrySnapshot:
        # Ensure the controller is alive before starting an episode.
        csts = self.proto.read_csts()
        if csts.get("cfs"):
            self.proto.reset_controller()
        self._session_timeouts = 0
        self._session_mismatches = 0
        self._prev_abort = self.proto.read_abort_count()
        self._prev_disturb_raw = None
        snap = self._snapshot(fio={}, action={})
        self._prev = snap
        return snap

    def step(self, action_def: dict) -> StepOutcome:
        # 1. Run the workload (special actions handled inside the runner).
        if action_def.get("ps_cycle"):
            fio = self.fio.run_ps_cycle(action_def, self.proto)
        else:
            fio = self.fio.run(action_def)
        if fio.get("timeout"):
            self._session_timeouts += 1
        if fio.get("silent_mismatch"):
            self._session_mismatches += 1

        # 2. Read telemetry and assemble the snapshot.
        snap = self._snapshot(fio=fio, action=action_def)

        # 3. Disturb delta (vendor counter delta, normalized) or proxy.
        disturb_delta = self._disturb_delta(snap)

        # 4. Classify.
        abort_now = self.proto.read_abort_count()
        abort_delta = max(0, abort_now - self._prev_abort)
        self._prev_abort = abort_now
        events = detect_events(
            self._prev, snap, action_def, fio,
            disturb_delta=disturb_delta, abort_delta=abort_delta,
            sla_read_us=self.params.sla_read_latency_us, pe_rated=self.params.pe_rated,
        )

        # 5. Endurance accounting.
        if self.endurance is not None:
            self.endurance.update(snap.gb_written, snap.waf)

        # 6. Recover a fatally-asserted controller (episode still terminates).
        recovered = None
        if snap.csts and self.recover_on_assert:
            recovered = self.proto.reset_controller()

        outcome = StepOutcome(
            snapshot=snap, fio=fio, events=events,
            disturb_delta=disturb_delta,
            integrity_failed=bool(fio.get("integrity_failed")),
            raw={"abort_delta": abort_delta, "vendor_available": self.vendor.available,
                 "recovered": recovered, "endurance": (self.endurance.status()
                                                       if self.endurance else None)},
        )
        self._prev = snap
        return outcome

    def close(self) -> None:
        pass

    # ── snapshot assembly ────────────────────────────────────────────────────

    def _snapshot(self, fio: dict, action: dict) -> TelemetrySnapshot:
        smart = self.smart.read()
        csts = self.proto.read_csts()
        ps = self.proto.read_power_state()
        vend = self.vendor.read()  # {} if unavailable

        percent_used = float(smart.get("percent_used", self._prev.percent_used))
        pe_cycles = percent_used / 100.0 * self.params.pe_rated
        temp_c = float(smart.get("temperature_c", self._prev.temp_c))
        waf = self._compute_waf(smart)

        if vend:  # real vendor telemetry
            ecc_used = float(np.clip(vend.get("ecc_strength_pct", 0) / 100.0, 0, 1))
            read_retry = float(np.clip(vend.get("read_retry_count", 0), 0, 8))
            uecc = bool(vend.get("uecc_flag", False))
            slc_free = float(np.clip(100.0 - vend.get("slc_occupancy_pct", 0), 0, 100))
            program_disturb = 1.0 if vend.get("program_disturb_flag") else 0.0
        else:     # SMART-derived proxies (flagged via raw.vendor_available=False)
            ecc_used, read_retry, uecc, slc_free, program_disturb = \
                self._proxy_qlc(smart, action, temp_c, pe_cycles)

        return TelemetrySnapshot(
            spare_pct=float(smart.get("avail_spare", self._prev.spare_pct)),
            percent_used=percent_used,
            gb_written=float(smart.get("gb_written", self._prev.gb_written)),
            media_errors=int(smart.get("media_errors", self._prev.media_errors)),
            waf=waf,
            gc_backlog=self._estimate_gc_backlog(fio, waf),
            temp_c=temp_c,
            ecc_used=ecc_used,
            read_retry=read_retry,
            uecc=uecc,
            slc_free_pct=slc_free,
            program_disturb=program_disturb,
            timeout_count=self._session_timeouts,
            critical_warning=int(smart.get("critical_warning", 0)),
            csts=bool(csts.get("cfs")),
            mismatch_count=self._session_mismatches,
            power_state=int(ps),
            throttled=bool(smart.get("warning_temp_time", 0) > 0
                           or temp_c >= self.params.wctemp_c),
            lat_read_p99_us=float(fio.get("lat_read_p99_us", self._prev.lat_read_p99_us)),
            pe_cycles=pe_cycles,
        )

    def _compute_waf(self, smart: dict) -> float:
        host = smart.get("gb_written")
        nand = smart.get("nand_bytes_written", 0) / 1e9 if smart.get("nand_bytes_written") else 0
        prev_host = self._prev.gb_written
        if host and nand and host > prev_host:
            # instantaneous WAF from deltas if the drive exposes NAND writes
            dh = host - prev_host
            return float(np.clip(nand / dh, 1.0, 10.0)) if dh > 0 else self._prev.waf
        return self._prev.waf

    def _estimate_gc_backlog(self, fio: dict, waf: float) -> float:
        """No direct GC counter on stock NVMe; proxy from WAF + write latency."""
        lat = fio.get("lat_write_p99_us", 0.0)
        return float(np.clip((waf - 1.0) / 4.0 + min(lat / 5e5, 0.5), 0.0, 1.0))

    def _disturb_delta(self, snap: TelemetrySnapshot) -> float:
        """Normalized read-disturb increase since last step."""
        vend = self.vendor.read() if self.vendor.available else {}
        raw = vend.get("read_disturb_raw")
        if raw is None:
            # proxy: disturb rises with ecc while reading; small and rough
            return float(np.clip((snap.ecc_used - self._prev.ecc_used) * 0.5, 0.0, 1.0))
        if self._prev_disturb_raw is None:
            self._prev_disturb_raw = raw
            return 0.0
        delta = max(0.0, raw - self._prev_disturb_raw) / 1e6  # scale: tune per vendor
        self._prev_disturb_raw = raw
        return float(np.clip(delta, 0.0, 1.0))

    def _proxy_qlc(self, smart: dict, action: dict, temp_c: float, pe_cycles: float):
        """Coarse dims 14-19 from standard SMART when vendor telemetry is absent.

        These are ESTIMATES. They keep the pipeline running and let the agent
        act, but retention-cliff localization and true ECC saturation need real
        vendor log pages. raw.vendor_available=False marks every such step.
        """
        pe_norm = min(1.5, pe_cycles / max(self.params.pe_rated, 1.0))
        media = smart.get("media_errors", 0)
        ecc_used = float(np.clip(0.15 + 0.5 * pe_norm + min(media / 100.0, 0.3)
                                 + (0.1 if temp_c > 60 else 0.0), 0.0, 1.0))
        read_retry = float(np.clip(ecc_used * 9.0 - 1.0, 0.0, 8.0))
        uecc = bool(smart.get("media_errors", 0) > self._prev.media_errors
                    and pe_norm > 0.8)
        slc_free = self._prev.slc_free_pct  # unknown without vendor; hold last
        program_disturb = 1.0 if action.get("adjacent_page") else 0.0
        return ecc_used, read_retry, uecc, slc_free, program_disturb
