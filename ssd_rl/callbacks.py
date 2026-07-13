"""Training callbacks: three-domain failure discovery tracking (spec §12, fixed)."""

from __future__ import annotations

import time

from stable_baselines3.common.callbacks import BaseCallback

from .rewards import FAILURE_DOMAIN


class FailureTrackingCallback(BaseCallback):
    """Tracks per-domain failure discovery and the WCSD/hr north-star proxy."""

    def __init__(self, print_freq: int = 2000):
        super().__init__()
        self.print_freq = print_freq
        self.total_failures = 0
        self.unique_types: set = set()
        self.domain_counts = {"A": 0, "B": 0, "C": 0, "?": 0}
        self._t0 = None

    def _on_training_start(self) -> None:
        self._t0 = time.monotonic()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            for f in info.get("failures", []):
                self.unique_types.add(f)
                self.total_failures += 1
                self.domain_counts[FAILURE_DOMAIN.get(f, "?")] += 1

        if self.n_calls % self.print_freq == 0:
            hours = max((time.monotonic() - self._t0) / 3600.0, 1e-6)
            wcsd_hr = len(self.unique_types) / hours
            self.logger.record("failures/total", self.total_failures)
            self.logger.record("failures/unique_types", len(self.unique_types))
            self.logger.record("failures/wcsd_per_hr", wcsd_hr)
            for d in ("A", "B", "C"):
                self.logger.record(f"failures/domain_{d}", self.domain_counts[d])
            print(f"  [step {self.n_calls:>8}] unique={len(self.unique_types)} "
                  f"A={self.domain_counts['A']} B={self.domain_counts['B']} "
                  f"C={self.domain_counts['C']} types={sorted(self.unique_types)}")
        return True
