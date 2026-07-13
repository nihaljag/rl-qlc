"""Three-domain failure taxonomy logging and summary reporting (spec §16).

ASCII severity tags instead of emoji so output survives Windows cp1252
consoles and CI log scrapers.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List

from .rewards import FAILURE_DOMAIN, FAILURE_SEVERITY

_SEV_TAG = {"CRITICAL": "[CRIT]", "HIGH": "[HIGH]", "MEDIUM": "[MED ]", "LOW": "[LOW ]"}


@dataclass
class FailureEvent:
    episode: int
    step: int
    action: str
    failure_type: str
    domain: str
    severity: str
    reward: float
    pe_cycles: float
    obs_snapshot: list


class FailureLogger:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.events: List[FailureEvent] = []

    def log(self, episode, step, action, failure_type, obs, reward, pe_cycles):
        ev = FailureEvent(
            episode=episode, step=step, action=action, failure_type=failure_type,
            domain=FAILURE_DOMAIN.get(failure_type, "?"),
            severity=FAILURE_SEVERITY.get(failure_type, "?"),
            reward=float(reward), pe_cycles=float(pe_cycles),
            obs_snapshot=[float(x) for x in obs],
        )
        self.events.append(ev)
        if self.verbose:
            print(f"  {_SEV_TAG.get(ev.severity, '[????]')} [{failure_type}] "
                  f"dom={ev.domain} ep={episode} step={step} act={action} "
                  f"r={reward:.0f} PE={pe_cycles:.1f}")

    def summary(self):
        if not self.events:
            print("[FailureLogger] No failures recorded.")
            return
        print("\n-- Three-Domain Failure Summary ------------------------------")
        by_domain = defaultdict(list)
        for ev in self.events:
            by_domain[ev.domain].append(ev)
        for domain in ["A", "B", "C"]:
            label = {"A": "QLC NAND", "B": "NVMe Protocol", "C": "Consumer Product"}[domain]
            evs = by_domain[domain]
            print(f"\n  Domain {domain} — {label}: {len(evs)} events")
            for ft, cnt in Counter(ev.failure_type for ev in evs).most_common():
                print(f"    {ft:<30} {cnt:>5}x")
        print(f"\n  TOTAL: {len(self.events)} failure events | "
              f"{len(set(ev.failure_type for ev in self.events))} unique types")

    def save_trajectories(self, path: str):
        """Persist failure trajectories for deterministic replay / bug reports."""
        data = [
            {"episode": ev.episode, "step": ev.step, "action": ev.action,
             "failure_type": ev.failure_type, "domain": ev.domain,
             "severity": ev.severity, "reward": ev.reward,
             "pe_cycles": ev.pe_cycles, "obs": ev.obs_snapshot}
            for ev in self.events
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[FailureLogger] Saved {len(data)} failure events to {path}")
