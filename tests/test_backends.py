"""Backend seam tests: simulator parity, event detection, hardware safety."""

import platform

import numpy as np
import pytest

from ssd_rl.backends.base import TelemetrySnapshot
from ssd_rl.backends.event_detect import detect_events
from ssd_rl.backends.simulator_backend import SimulatorBackend
from ssd_rl.config import SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv


def test_default_env_uses_simulator_backend():
    env = SSDWorstCaseEnv()
    assert isinstance(env.backend, SimulatorBackend)


def test_explicit_simulator_backend_matches_default():
    """Passing a SimulatorBackend explicitly is identical to the default path."""
    def rollout(env):
        obs, _ = env.reset(seed=11)
        rng = np.random.default_rng(2)
        trace = [obs.copy()]
        for _ in range(40):
            obs, r, term, trunc, _ = env.step(int(rng.integers(0, 32)))
            trace.append(obs.copy())
            if term or trunc:
                break
        return np.stack(trace)

    a = rollout(SSDWorstCaseEnv(SSDEnvConfig(pe_cycle_count=100)))
    b = rollout(SSDWorstCaseEnv(SSDEnvConfig(pe_cycle_count=100),
                                backend=SimulatorBackend()))
    np.testing.assert_allclose(a, b)


def test_detect_events_csts_edge():
    prev = TelemetrySnapshot(csts=False)
    cur = TelemetrySnapshot(csts=True)
    ev = detect_events(prev, cur, {"iodepth": 1024}, {}, disturb_delta=0,
                       abort_delta=0, sla_read_us=1e4, pe_rated=150)
    assert "CSTS_ASSERT" in ev


def test_detect_events_no_double_fire_on_standing_condition():
    """A still-set CSTS must NOT re-fire once already asserted (edge, not level)."""
    prev = TelemetrySnapshot(csts=True)
    cur = TelemetrySnapshot(csts=True)
    ev = detect_events(prev, cur, {"iodepth": 4}, {}, disturb_delta=0,
                       abort_delta=0, sla_read_us=1e4, pe_rated=150)
    assert "CSTS_ASSERT" not in ev


def test_detect_events_silent_mismatch_from_fio():
    prev = TelemetrySnapshot()
    cur = TelemetrySnapshot()
    ev = detect_events(prev, cur, {"iodepth": 1}, {"silent_mismatch": True},
                       disturb_delta=0, abort_delta=0, sla_read_us=1e4, pe_rated=150)
    assert "SILENT_DATA_MISMATCH" in ev


def test_hardware_backend_refuses_without_consent_or_off_linux():
    from ssd_rl.backends.hardware_backend import HardwareBackend
    from ssd_rl.hw.safety import SafetyError
    with pytest.raises(SafetyError):
        HardwareBackend("/dev/nvme0n1", "/dev/nvme0", allow_destructive=False)
    if platform.system() != "Linux":
        with pytest.raises(SafetyError):
            HardwareBackend("/dev/nvme0n1", "/dev/nvme0", allow_destructive=True)
