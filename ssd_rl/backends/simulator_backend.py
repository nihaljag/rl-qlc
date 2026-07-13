"""SimulatorBackend — adapts the causal QLCSSDSimulator to the Backend contract.

The simulator emits taxonomy events directly (validated by
tests/test_simulator_causality.py), so here we just translate its internal
state into a TelemetrySnapshot and pass its events/fio through unchanged.
"""

from __future__ import annotations

from typing import Optional

from ..config import SimParams
from ..simulator import QLCSSDSimulator
from .base import Backend, StepOutcome, TelemetrySnapshot


class SimulatorBackend(Backend):
    def __init__(self, sim_params: Optional[SimParams] = None):
        self.sim = QLCSSDSimulator(sim_params or SimParams())

    def _snapshot(self) -> TelemetrySnapshot:
        s = self.sim.s
        return TelemetrySnapshot(
            spare_pct=self.sim.spare_pct(),
            percent_used=self.sim.percent_used(),
            gb_written=s.gb_written,
            media_errors=s.media_errors,
            waf=s.waf,
            gc_backlog=s.gc_backlog,
            temp_c=s.temp_c,
            ecc_used=s.ecc_used,
            read_retry=s.read_retry,
            uecc=s.uecc,
            slc_free_pct=s.slc_free_pct,
            program_disturb=s.program_disturb,
            timeout_count=s.timeout_count,
            critical_warning=s.critical_warning,
            csts=s.csts,
            mismatch_count=s.mismatch_count,
            power_state=s.power_state,
            throttled=s.throttled,
            lat_read_p99_us=s.lat_read_p99_us,
            pe_cycles=s.pe_cycles,
        )

    def reset(self, pe_cycles: float, rng) -> TelemetrySnapshot:
        self.sim.reset(pe_cycles=pe_cycles, rng=rng)
        return self._snapshot()

    def step(self, action_def: dict) -> StepOutcome:
        res = self.sim.step(action_def)
        return StepOutcome(
            snapshot=self._snapshot(),
            fio=res.fio,
            events=res.events,
            disturb_delta=res.disturb_delta,
            integrity_failed=res.integrity_failed,
        )
