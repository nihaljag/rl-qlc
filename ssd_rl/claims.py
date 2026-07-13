"""Field-return (RMA) claims data -> field-impact-weighted reward weights.

This is integration point #1 from IMPLEMENTATION_PLAN.md §3: the taxonomy's
base reward magnitudes are rescaled so the agent hunts hardest for the failure
classes that actually generate warranty cost in the field.

Expected CSV schema (one row per claim; see data/example_claims.csv):

    claim_id, date, drive_model, firmware_rev, failure_code, symptom, severity, qty

  severity: 1 (annoyance) .. 5 (data loss / brick)
  qty:      units affected by the claim (>=1)

`FAILURE_CODE_MAP` translates your RMA coding system onto the internal
taxonomy — extend it when the real export format is known.
"""

from __future__ import annotations

import csv
from collections import defaultdict

from .rewards import BASE_REWARD_WEIGHTS

# RMA failure code -> internal taxonomy type. Extend for the real coding system.
FAILURE_CODE_MAP = {
    "FW_HANG":           "CSTS_ASSERT",
    "DRIVE_DROP":        "CSTS_ASSERT",
    "NOT_DETECTED":      "CSTS_ASSERT",
    "SILENT_CORRUPTION": "SILENT_DATA_MISMATCH",
    "FILE_CORRUPT":      "SILENT_DATA_MISMATCH",
    "DATA_LOSS":         "UECC_CORRUPTION",
    "READ_FAILURE":      "UECC_CORRUPTION",
    "IO_TIMEOUT":        "IO_TIMEOUT",
    "SYSTEM_FREEZE":     "IO_TIMEOUT",
    "SMART_WARNING":     "SMART_CRITICAL_WARNING",
    "SLEEP_WAKE_FAIL":   "PS_TRANSITION_FAILURE",
    "RESUME_CORRUPT":    "PS_TRANSITION_FAILURE",
    "SLOW_PERF":         "LATENCY_SLA_BREACH",
    "STUTTER":           "LATENCY_SLA_BREACH",
    "OVERHEAT":          "THERMAL_THROTTLE_SLA",
    "EARLY_WEAROUT":     "WEAR_IMBALANCE",
    "READ_ERRORS":       "READ_RETRY_SATURATION",
}


def load_claims(path: str) -> list[dict]:
    """Load RMA claim records from CSV. Unknown failure codes are kept but flagged."""
    claims = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v.strip() if isinstance(v, str) else v)
                   for k, v in row.items()}
            row["severity"] = int(row.get("severity", 3) or 3)
            row["qty"] = int(row.get("qty", 1) or 1)
            row["taxonomy_type"] = FAILURE_CODE_MAP.get(row.get("failure_code", ""), None)
            claims.append(row)
    unmapped = sorted({c["failure_code"] for c in claims if c["taxonomy_type"] is None})
    if unmapped:
        print(f"[claims] WARNING: unmapped failure codes (extend FAILURE_CODE_MAP): {unmapped}")
    return claims


def field_impact_scores(claims: list[dict]) -> dict[str, float]:
    """Per taxonomy type: impact = sum(qty * severity), normalised to [0, 1]."""
    raw = defaultdict(float)
    for c in claims:
        if c["taxonomy_type"]:
            raw[c["taxonomy_type"]] += c["qty"] * c["severity"]
    if not raw:
        return {}
    peak = max(raw.values())
    return {k: v / peak for k, v in raw.items()}


def derive_reward_weights(claims: list[dict],
                          base_weights: dict[str, float] | None = None,
                          floor: float = 0.5, ceil: float = 2.0) -> dict[str, float]:
    """Rescale base reward weights by field impact.

    weight = base * (floor + (ceil - floor) * impact_norm)

    A failure type dominating warranty cost gets up to `ceil`x its base weight;
    a type never seen in the field drops to `floor`x — de-emphasised, never
    zeroed (absence from RMA data may just mean existing tests already catch it).
    """
    base = dict(base_weights or BASE_REWARD_WEIGHTS)
    impact = field_impact_scores(claims)
    return {ftype: w * (floor + (ceil - floor) * impact.get(ftype, 0.0))
            for ftype, w in base.items()}
