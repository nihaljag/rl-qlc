"""Configuration dataclasses for the environment and the causal simulator."""

from dataclasses import dataclass


@dataclass
class SimParams:
    """Physics-informed constants for the causal QLC SSD simulator.

    Defaults are plausible for a 512 GB consumer QLC drive with a 32 GB SLC
    cache. They are calibration targets, not measurements — Phase 3 hardware
    runs are expected to refit them.
    """

    capacity_gb: float = 512.0
    slc_cache_gb: float = 32.0
    pe_rated: float = 150.0            # rated P/E endurance for QLC

    ambient_c: float = 35.0
    wctemp_c: float = 70.0             # thermal throttle threshold
    critical_temp_c: float = 78.0      # SMART bit1 threshold
    heat_per_load: float = 16.0        # °C added per unit load per 30 s
    thermal_action_heat: float = 9.0   # extra °C for thermal_stress actions
    cooling_coeff: float = 0.28        # Newton cooling toward ambient per 30 s

    slc_consume_rate: float = 42.0     # SLC free-% consumed per unit write load per 30 s
    slc_fold_rate: float = 24.0        # SLC free-% recovered per 30 s when idle
    throttle_fold_penalty: float = 0.3 # fold rate multiplier while throttled

    gc_growth: float = 0.32            # backlog growth per unit GC inflow
    gc_drain: float = 0.22             # backlog drain per step at idle
    gc_stall_threshold: float = 0.85

    read_disturb_rate: float = 0.055   # disturb per unit read load per pass
    write_refresh_rate: float = 0.05   # disturb decay per unit write load
    program_disturb_hit: float = 0.40  # disturb added by adjacent-page pattern

    # Failure probabilities (per step, when preconditions are met)
    p_timeout_on_stall: float = 0.55
    p_timeout_marginal: float = 0.05
    p_timeout_base: float = 0.002
    p_csts_compound: float = 0.45      # timeout + stall + QD>=512 + (throttle | high P/E)
    p_csts_timeout_only: float = 0.03
    p_uecc_saturated: float = 0.6      # ECC >= uecc threshold and reads occurring
    p_fold_interrupt: float = 0.6      # throttle while fold active and cache pressure high
    p_ps_fail_during_fold: float = 0.35

    ecc_uecc_threshold: float = 0.97
    sla_read_latency_us: float = 10_000.0


@dataclass
class SSDEnvConfig:
    """Environment configuration (spec §8, hardware-only fields removed for Phase 1)."""

    pe_cycle_count: int = 0            # P/E cycle checkpoint the episode starts from
    max_steps_per_episode: int = 100   # 75–100 for LSTM chain learning
    sla_read_latency_ms: float = 10.0
    sla_write_latency_ms: float = 20.0
    uecc_terminates_episode: bool = True
    csts_terminates_episode: bool = True
    repeat_failure_decay: float = 0.3  # reward multiplier per repeat of same type in episode
    novelty_bonus: float = 5.0
    redundancy_penalty: float = -1.0
