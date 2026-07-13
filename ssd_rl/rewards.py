"""Edge-triggered three-domain reward (fixes spec §7 reward-hacking holes).

Differences vs spec v3.0:
  * Rewards fire on simulator *events* (state transitions), never on levels of
    cumulative observations — a standing SMART warning or an old mismatch
    cannot be farmed step after step.
  * Repeats of the same failure type within one episode decay geometrically:
    the first discovery pays full, re-triggering the same thing pays 30%, 9%...
  * Novelty fingerprints persist across episodes (spec cleared them per
    episode, making the +5 bonus infinitely re-farmable).
  * Weights are injectable — `claims.derive_reward_weights()` rescales them by
    real field impact from RMA records.
"""

from __future__ import annotations

# Base weights = spec §7 / §16 taxonomy, unchanged
BASE_REWARD_WEIGHTS = {
    # Domain B — NVMe protocol
    "CSTS_ASSERT":            200.0,
    "SILENT_DATA_MISMATCH":   120.0,
    "IO_TIMEOUT":              80.0,
    "SMART_CRITICAL_WARNING":  70.0,
    "PS_TRANSITION_FAILURE":   60.0,
    "QUEUE_ABORT":             50.0,
    # Domain A — QLC NAND physics
    "UECC_CORRUPTION":        150.0,
    "READ_RETRY_SATURATION":   60.0,
    "RETENTION_CLIFF":         45.0,
    "ECC_SATURATION":          40.0,
    "READ_DISTURB":            35.0,
    "PROGRAM_DISTURB":         25.0,
    "SLC_CACHE_STALL":         25.0,
    "GC_STORM":                20.0,
    "WEAR_IMBALANCE":          10.0,
    # Domain C — consumer product
    "THERMAL_THROTTLE_SLA":    40.0,
    "LATENCY_SLA_BREACH":      20.0,
}

FAILURE_DOMAIN = {
    "UECC_CORRUPTION": "A", "READ_DISTURB": "A", "ECC_SATURATION": "A",
    "RETENTION_CLIFF": "A", "SLC_CACHE_STALL": "A", "READ_RETRY_SATURATION": "A",
    "PROGRAM_DISTURB": "A", "GC_STORM": "A", "WEAR_IMBALANCE": "A",
    "CSTS_ASSERT": "B", "SILENT_DATA_MISMATCH": "B", "IO_TIMEOUT": "B",
    "SMART_CRITICAL_WARNING": "B", "PS_TRANSITION_FAILURE": "B", "QUEUE_ABORT": "B",
    "THERMAL_THROTTLE_SLA": "C", "LATENCY_SLA_BREACH": "C",
}

FAILURE_SEVERITY = {
    "CSTS_ASSERT": "CRITICAL", "SILENT_DATA_MISMATCH": "CRITICAL",
    "UECC_CORRUPTION": "CRITICAL",
    "IO_TIMEOUT": "HIGH", "SMART_CRITICAL_WARNING": "HIGH",
    "PS_TRANSITION_FAILURE": "HIGH", "READ_RETRY_SATURATION": "HIGH",
    "RETENTION_CLIFF": "HIGH", "ECC_SATURATION": "HIGH",
    "QUEUE_ABORT": "MEDIUM", "READ_DISTURB": "MEDIUM", "PROGRAM_DISTURB": "MEDIUM",
    "SLC_CACHE_STALL": "MEDIUM", "THERMAL_THROTTLE_SLA": "MEDIUM",
    "GC_STORM": "LOW", "WEAR_IMBALANCE": "LOW", "LATENCY_SLA_BREACH": "LOW",
}


class RewardComputer:
    def __init__(self, weights: dict[str, float] | None = None,
                 repeat_decay: float = 0.3,
                 novelty_bonus: float = 5.0,
                 redundancy_penalty: float = -1.0):
        self.weights = dict(BASE_REWARD_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.repeat_decay = repeat_decay
        self.novelty_bonus = novelty_bonus
        self.redundancy_penalty = redundancy_penalty
        self._episode_counts: dict[str, int] = {}
        self._visited_states: set = set()   # persists across episodes by design
        self._last_action: int | None = None

    def reset_episode(self):
        self._episode_counts = {}
        self._last_action = None

    def compute(self, action_id: int, events: list[str], obs) -> tuple[float, list[str]]:
        reward = 0.0
        fired: list[str] = []
        for ev in events:
            w = self.weights.get(ev)
            if w is None:
                continue
            n_prev = self._episode_counts.get(ev, 0)
            reward += w * (self.repeat_decay ** n_prev)
            self._episode_counts[ev] = n_prev + 1
            fired.append(ev)

        key = self._fingerprint(obs)
        if key not in self._visited_states:
            self._visited_states.add(key)
            reward += self.novelty_bonus

        if self._last_action == action_id:
            reward += self.redundancy_penalty
        self._last_action = action_id
        return reward, fired

    @staticmethod
    def _fingerprint(obs) -> tuple:
        """Coarse state discretisation for novelty tracking (spec §7)."""
        return (
            int(obs[0] * 10),   # spare decile
            int(obs[1] * 10),   # used decile
            int(obs[4] * 20),   # WAF bucket
            int(obs[14] * 10),  # ECC strength decile
            int(obs[22]),       # CSTS flag
            int(obs[6] * 20),   # read latency bucket
            int(obs[24] * 4),   # power state
            int(obs[25]),       # throttle flag
        )
