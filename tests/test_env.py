"""Environment contract tests: spaces, bounds, determinism, termination."""

import numpy as np
import pytest

from ssd_rl.config import SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv


def make_env(pe=0, max_steps=100):
    return SSDWorstCaseEnv(SSDEnvConfig(pe_cycle_count=pe, max_steps_per_episode=max_steps))


def test_spaces():
    env = make_env()
    assert env.observation_space.shape == (28,)
    assert env.action_space.n == 32


def test_obs_bounds_random_rollout():
    env = make_env(pe=100)
    obs, _ = env.reset(seed=7)
    assert obs.shape == (28,) and obs.dtype == np.float32
    for _ in range(300):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0), f"obs out of bounds: {obs}"
        assert np.isfinite(reward)
        if terminated or truncated:
            obs, _ = env.reset()


def test_all_dims_can_be_nonzero():
    """Every observation dim must be populated by *some* reachable state."""
    env = make_env(pe=120)
    seen = np.zeros(28)
    obs, _ = env.reset(seed=3)
    for _ in range(600):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        seen = np.maximum(seen, obs)
        if terminated or truncated:
            obs, _ = env.reset()
    # dim 13 (integrity flag) and 16 (UECC) are rare events; allow them to stay 0
    always_expected = [i for i in range(28) if i not in (13, 16)]
    dead = [i for i in always_expected if seen[i] == 0.0]
    assert not dead, f"observation dims never non-zero in 600 random steps: {dead}"


def test_seeded_determinism():
    def rollout():
        env = make_env(pe=100)
        obs, _ = env.reset(seed=42)
        trace = [obs.copy()]
        rng = np.random.default_rng(1)
        for _ in range(50):
            a = int(rng.integers(0, 32))
            obs, r, term, trunc, _ = env.step(a)
            trace.append(obs.copy())
            if term or trunc:
                break
        return np.stack(trace)

    t1, t2 = rollout(), rollout()
    assert t1.shape == t2.shape
    np.testing.assert_allclose(t1, t2)


def test_truncation_at_max_steps():
    env = make_env(pe=0, max_steps=10)
    env.reset(seed=0)
    for i in range(10):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated:
            pytest.skip("episode terminated early on failure — acceptable")
    assert truncated


def test_repeat_failure_reward_decays():
    from ssd_rl.rewards import RewardComputer
    rc = RewardComputer(novelty_bonus=0.0, redundancy_penalty=0.0)
    obs = np.zeros(28, dtype=np.float32)
    r1, _ = rc.compute(0, ["IO_TIMEOUT"], obs)
    r2, _ = rc.compute(1, ["IO_TIMEOUT"], obs)
    assert r1 == pytest.approx(80.0)
    assert r2 == pytest.approx(80.0 * 0.3)


def test_novelty_persists_across_episodes():
    from ssd_rl.rewards import RewardComputer
    rc = RewardComputer(novelty_bonus=5.0, redundancy_penalty=0.0)
    obs = np.zeros(28, dtype=np.float32)
    r1, _ = rc.compute(0, [], obs)
    rc.reset_episode()  # spec v3.0 bug: this used to clear the novelty set
    r2, _ = rc.compute(0, [], obs)
    assert r1 == pytest.approx(5.0)
    assert r2 == pytest.approx(0.0)
