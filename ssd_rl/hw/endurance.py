"""Endurance budget tracker.

QLC drives are rated for ~100-150 P/E cycles. Every full-drive write consumes
about one cycle; a discovery campaign can burn a drive fast. This tracker
estimates consumed P/E from SMART `data_units_written` deltas times WAF over
drive capacity, and stops the campaign when the operator's budget is spent —
so a drive survives the planned campaign instead of dying mid-run.

This is the concrete answer to "how much endurance can you spend": set
`budget_pe_cycles` to what you're willing to consume on this drive; the runner
halts when reached.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EnduranceTracker:
    capacity_gb: float
    budget_pe_cycles: float          # stop after consuming this many P/E cycles
    pe_at_start: float = 0.0         # SMART percent_used-derived starting point

    _gb_written_start: float | None = None
    _gb_written_last: float = 0.0
    consumed_pe: float = 0.0

    def update(self, gb_written_cumulative: float, waf: float = 1.0) -> None:
        """Feed the latest cumulative host GB written (from SMART)."""
        if self._gb_written_start is None:
            self._gb_written_start = gb_written_cumulative
        self._gb_written_last = gb_written_cumulative
        host_gb = max(0.0, gb_written_cumulative - self._gb_written_start)
        nand_gb = host_gb * max(waf, 1.0)
        self.consumed_pe = nand_gb / max(self.capacity_gb, 1.0)

    @property
    def exhausted(self) -> bool:
        return self.consumed_pe >= self.budget_pe_cycles

    @property
    def remaining_pe(self) -> float:
        return max(0.0, self.budget_pe_cycles - self.consumed_pe)

    def status(self) -> str:
        return (f"endurance: consumed {self.consumed_pe:.2f} / "
                f"budget {self.budget_pe_cycles:.1f} P/E "
                f"({self.remaining_pe:.2f} remaining)")
