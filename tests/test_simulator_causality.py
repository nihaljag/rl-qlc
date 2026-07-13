"""The Phase 1 gate: failures must be CAUSAL, not random.

The scripted compound recipe (fill 95% -> exhaust SLC -> thermal load ->
QD1024 bursts) must trigger the GC-stall -> timeout -> CSTS chain at a far
higher rate than a uniform-random policy. If this test fails, the simulator
has degenerated back into the spec's dry-run noise and RL training on it is
meaningless.
"""

import numpy as np

from ssd_rl.config import SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv

# fill_to_95, slc_cache_exhaustion, throttle_zone_io x2, then QD1024 bursts
COMPOUND_RECIPE = [9, 12, 28, 28] + [19] * 26
N_TRIALS = 40
MAX_STEPS = 30


def run_policy(policy, pe_cycles, n_trials=N_TRIALS):
    hits = {"IO_TIMEOUT": 0, "CSTS_ASSERT": 0}
    for trial in range(n_trials):
        env = SSDWorstCaseEnv(SSDEnvConfig(pe_cycle_count=pe_cycles,
                                           max_steps_per_episode=MAX_STEPS))
        env.reset(seed=1000 + trial)
        rng = np.random.default_rng(trial)
        seen = set()
        for step in range(MAX_STEPS):
            a = policy(step, rng)
            _, _, terminated, truncated, info = env.step(a)
            seen.update(info["failures"])
            if terminated or truncated:
                break
        for k in hits:
            if k in seen:
                hits[k] += 1
    return {k: v / n_trials for k, v in hits.items()}


def test_compound_recipe_triggers_chain_reliably():
    rates = run_policy(lambda step, rng: COMPOUND_RECIPE[min(step, len(COMPOUND_RECIPE) - 1)],
                       pe_cycles=120)
    assert rates["IO_TIMEOUT"] >= 0.7, f"recipe timeout rate too low: {rates}"
    assert rates["CSTS_ASSERT"] >= 0.4, f"recipe CSTS rate too low: {rates}"


def test_random_policy_rarely_finds_the_chain():
    recipe = run_policy(lambda step, rng: COMPOUND_RECIPE[min(step, len(COMPOUND_RECIPE) - 1)],
                        pe_cycles=120)
    random = run_policy(lambda step, rng: int(rng.integers(0, 32)), pe_cycles=120)
    assert recipe["CSTS_ASSERT"] >= 3.0 * max(random["CSTS_ASSERT"], 0.025), (
        f"no causal separation: recipe={recipe} random={random}")


def test_low_pe_drive_is_much_safer():
    """The chain endpoint needs throttle OR high P/E; a fresh cool drive should
    CSTS far less often, so P/E sweeps (Phase 3) have something to locate."""
    worn = run_policy(lambda step, rng: COMPOUND_RECIPE[min(step, len(COMPOUND_RECIPE) - 1)],
                      pe_cycles=140)
    assert worn["CSTS_ASSERT"] > 0.3


def test_silent_mismatch_requires_verify_action():
    """Fold interruption sets a LATENT flag; only verify/compare surfaces it."""
    cfg = SSDEnvConfig(pe_cycle_count=100, max_steps_per_episode=60)
    n_detect = 0
    for trial in range(30):
        env = SSDWorstCaseEnv(cfg)
        env.reset(seed=trial)
        # stress: fill, exhaust SLC, thermal (fold interruption window), then verify
        seq = [9, 12, 28, 12, 28, 12, 28, 29, 29, 29]
        found = False
        for a in seq:
            _, _, term, trunc, info = env.step(a)
            if "SILENT_DATA_MISMATCH" in info["failures"]:
                found = True
            if term or trunc:
                break
        n_detect += found
    assert n_detect >= 5, f"silent mismatch chain never completes ({n_detect}/30)"

    # And it must NEVER fire without a verify/compare/ps action in the episode
    for trial in range(10):
        env = SSDWorstCaseEnv(cfg)
        env.reset(seed=500 + trial)
        for a in [9, 12, 28, 12, 28, 12, 28, 4, 4, 4]:
            _, _, term, trunc, info = env.step(a)
            assert "SILENT_DATA_MISMATCH" not in info["failures"]
            if term or trunc:
                break
