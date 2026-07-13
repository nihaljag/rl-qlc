"""Gymnasium environment: Box(28) observations / Discrete(32) actions.

The observation layout follows spec §5 exactly. Telemetry comes from a
pluggable `Backend` (simulator or real hardware) — the env, reward function,
policy network, and failure logger never know which. Swap the backend to move
a trained policy from simulation onto a real QLC NVMe drive.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .actions import ACTIONS
from .backends.base import Backend, TelemetrySnapshot
from .backends.simulator_backend import SimulatorBackend
from .config import SSDEnvConfig, SimParams
from .failure_logger import FailureLogger
from .rewards import RewardComputer


class SSDWorstCaseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Optional[SSDEnvConfig] = None,
                 sim_params: Optional[SimParams] = None,
                 reward_weights: Optional[dict] = None,
                 failure_logger: Optional[FailureLogger] = None,
                 backend: Optional[Backend] = None):
        super().__init__()
        self.cfg = config or SSDEnvConfig()
        # Default backend is the causal simulator; hardware runs pass a HardwareBackend.
        self.backend = backend or SimulatorBackend(sim_params or SimParams())
        self.rewarder = RewardComputer(
            weights=reward_weights,
            repeat_decay=self.cfg.repeat_failure_decay,
            novelty_bonus=self.cfg.novelty_bonus,
            redundancy_penalty=self.cfg.redundancy_penalty,
        )
        self.failure_logger = failure_logger or FailureLogger()

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(28,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))

        self._episode = 0
        self._step = 0
        self._current_action = 0
        self._action_counts: Counter = Counter()
        self._prev_obs = np.zeros(28, dtype=np.float32)
        self._last_snapshot = TelemetrySnapshot()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._episode += 1
        self._step = 0
        self._current_action = 0
        self._action_counts = Counter()
        self.rewarder.reset_episode()
        snap = self.backend.reset(pe_cycles=self.cfg.pe_cycle_count, rng=self.np_random)
        self._last_snapshot = snap
        obs = self._assemble_obs(snap, fio=None, disturb_delta=0.0, integrity_failed=False)
        self._prev_obs = obs.copy()
        return obs, {"episode": self._episode, "pe_cycles": snap.pe_cycles}

    def step(self, action):
        action = int(action)
        self._step += 1
        self._action_counts[action] += 1
        self._current_action = action
        action_def = ACTIONS[action]

        outcome = self.backend.step(action_def)
        snap = outcome.snapshot
        self._last_snapshot = snap
        obs = self._assemble_obs(snap, outcome.fio, outcome.disturb_delta,
                                 outcome.integrity_failed)
        reward, failures = self.rewarder.compute(action, outcome.events, obs)

        for f in failures:
            self.failure_logger.log(
                episode=self._episode, step=self._step, action=action_def["desc"],
                failure_type=f, obs=obs, reward=reward, pe_cycles=snap.pe_cycles,
            )

        terminated = (
            (snap.csts and self.cfg.csts_terminates_episode)
            or (snap.uecc and self.cfg.uecc_terminates_episode)
        )
        truncated = self._step >= self.cfg.max_steps_per_episode

        info = {
            "step": self._step,
            "action": action_def["desc"],
            "action_id": action,
            "failures": failures,
            "reward": reward,
            "percent_used": snap.percent_used,
            "lat_read_p99_us": outcome.fio.get("lat_read_p99_us", snap.lat_read_p99_us),
            "csts_cfs": float(snap.csts),
            "uecc": float(snap.uecc),
            "ecc_strength": snap.ecc_used,
            "waf": snap.waf,
            "temp_c": snap.temp_c,
            "gc_backlog": snap.gc_backlog,
            "raw": outcome.raw,
        }
        self._prev_obs = obs.copy()
        return obs, reward, terminated, truncated, info

    # ── observation assembly (spec §5 layout) — one code path for all backends ─

    def _assemble_obs(self, s: TelemetrySnapshot, fio: Optional[dict],
                      disturb_delta: float, integrity_failed: bool) -> np.ndarray:
        fio = fio or {}
        obs = np.zeros(28, dtype=np.float32)
        obs[0] = np.clip(s.spare_pct / 100.0, 0, 1)
        obs[1] = np.clip(s.percent_used / 100.0, 0, 1)
        obs[2] = np.clip(s.gb_written / 1000.0, 0, 1)
        obs[3] = np.clip(s.media_errors / 100.0, 0, 1)
        obs[4] = np.clip(s.waf / 10.0, 0, 1)
        obs[5] = np.clip(s.gc_backlog, 0, 1)
        obs[6] = np.clip(fio.get("lat_read_p99_us", s.lat_read_p99_us) / 1e5, 0, 1)
        obs[7] = np.clip(fio.get("lat_write_p99_us", 0.0) / 1e5, 0, 1)
        obs[8] = np.clip(fio.get("iops_read", 0.0) / 1e6, 0, 1)
        obs[9] = np.clip(fio.get("iops_write", 0.0) / 1e6, 0, 1)
        obs[10] = np.clip(fio.get("throughput_read_mbs", 0.0) / 7000.0, 0, 1)
        obs[11] = np.clip(fio.get("throughput_write_mbs", 0.0) / 3000.0, 0, 1)
        obs[12] = np.clip(s.temp_c / 100.0, 0, 1)
        obs[13] = float(integrity_failed)
        obs[14] = np.clip(s.ecc_used, 0, 1)
        obs[15] = np.clip(s.read_retry / 8.0, 0, 1)
        obs[16] = float(s.uecc)
        obs[17] = np.clip(disturb_delta * 5.0, 0, 1)
        obs[18] = np.clip(s.slc_free_pct / 100.0, 0, 1)
        obs[19] = float(s.program_disturb > 0.5)
        obs[20] = np.clip(s.timeout_count / 100.0, 0, 1)
        obs[21] = np.clip(s.critical_warning / 63.0, 0, 1)
        obs[22] = float(s.csts)
        obs[23] = np.clip(s.mismatch_count / 100.0, 0, 1)
        obs[24] = s.power_state / 4.0
        obs[25] = float(s.throttled)
        obs[26] = np.clip(math.log2(ACTIONS[self._current_action]["iodepth"] + 1) / 10.0, 0, 1)
        obs[27] = self._cmd_diversity()
        return obs

    def _cmd_diversity(self) -> float:
        """Shannon entropy of the action mix this episode, normalised by log(N)."""
        total = sum(self._action_counts.values())
        if total == 0:
            return 0.0
        h = -sum((c / total) * math.log(c / total) for c in self._action_counts.values())
        return float(np.clip(h / math.log(len(ACTIONS)), 0, 1))

    def render(self):
        o = self._prev_obs
        print(f"  [Obs] spare={o[0]:.2f} ecc={o[14]:.2f} csts={o[22]:.0f} "
              f"slc_free={o[18]:.2f} gc={o[5]:.2f} temp={o[12]*100:.0f}C "
              f"lat_rd={o[6]*1e5:.0f}us")

    def close(self):
        self.backend.close()
        self.failure_logger.summary()
