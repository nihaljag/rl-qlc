"""Claims-data reward weighting tests."""

import os

import pytest

from ssd_rl.claims import derive_reward_weights, field_impact_scores, load_claims
from ssd_rl.rewards import BASE_REWARD_WEIGHTS

CSV = os.path.join(os.path.dirname(__file__), "..", "data", "example_claims.csv")


def test_load_example_claims():
    claims = load_claims(CSV)
    assert len(claims) == 17
    assert all(c["taxonomy_type"] is not None for c in claims)


def test_impact_scores_normalised():
    scores = field_impact_scores(load_claims(CSV))
    assert scores and max(scores.values()) == pytest.approx(1.0)
    assert all(0.0 < v <= 1.0 for v in scores.values())


def test_weights_reorder_by_field_impact():
    weights = derive_reward_weights(load_claims(CSV))
    # CSTS_ASSERT dominates the example RMA data -> gets the full 2x ceiling
    assert weights["CSTS_ASSERT"] == pytest.approx(BASE_REWARD_WEIGHTS["CSTS_ASSERT"] * 2.0)
    # Types absent from field data drop to the 0.5x floor, never zero
    assert weights["PROGRAM_DISTURB"] == pytest.approx(BASE_REWARD_WEIGHTS["PROGRAM_DISTURB"] * 0.5)
    assert all(v > 0 for v in weights.values())
    # High field-impact of latency complaints lifts a LOW-severity lab failure
    assert weights["LATENCY_SLA_BREACH"] > BASE_REWARD_WEIGHTS["LATENCY_SLA_BREACH"]
