"""Backend interface and the normalized telemetry snapshot both backends emit.

`TelemetrySnapshot` is the single contract between "where the numbers come
from" and "how they become a 28-dim observation." The env's obs-assembly reads
ONLY this struct (plus the fio dict and two scalars), so simulator and hardware
share one obs code path. If you add an observation dimension, add its source
field here and populate it in BOTH backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class TelemetrySnapshot:
    """Normalized drive state at one step. Units are physical, not normalized —
    the env applies spec §5 normalization. Fields map 1:1 onto obs dims."""

    spare_pct: float = 100.0          # obs[0]  avail spare %
    percent_used: float = 0.0         # obs[1]  endurance % used
    gb_written: float = 0.0           # obs[2]  host GB written (cumulative)
    media_errors: int = 0             # obs[3]  SMART media/ECC errors
    waf: float = 1.0                  # obs[4]  write amplification factor
    gc_backlog: float = 0.0           # obs[5]  GC pressure 0..1
    temp_c: float = 35.0              # obs[12] composite temperature °C
    ecc_used: float = 0.0             # obs[14] LDPC correction budget used 0..1
    read_retry: float = 0.0           # obs[15] avg read retries 0..8
    uecc: bool = False                # obs[16] uncorrectable error flag
    slc_free_pct: float = 100.0       # obs[18] SLC cache free %
    program_disturb: float = 0.0      # obs[19] program-disturb magnitude 0..1
    timeout_count: int = 0            # obs[20] session NVMe timeout count
    critical_warning: int = 0         # obs[21] SMART critical warning byte 0..63
    csts: bool = False                # obs[22] CSTS.CFS controller fatal status
    mismatch_count: int = 0           # obs[23] session silent-mismatch count
    power_state: int = 0              # obs[24] current/deepest NVMe power state 0..4
    throttled: bool = False           # obs[25] thermal throttle active
    # bookkeeping used by info / bug reports (not an obs dim)
    lat_read_p99_us: float = 0.0
    pe_cycles: float = 0.0            # estimated program/erase cycles consumed


@dataclass
class StepOutcome:
    """What a backend returns from one action execution."""

    snapshot: TelemetrySnapshot
    fio: dict = field(default_factory=dict)   # lat/iops/throughput → obs[6..11]
    events: list = field(default_factory=list)  # taxonomy event names (edge-triggered)
    disturb_delta: float = 0.0                # → obs[17]
    integrity_failed: bool = False            # → obs[13]
    raw: dict = field(default_factory=dict)   # backend-specific extras for bug reports


class Backend(ABC):
    """A source of drive telemetry the env can step."""

    @abstractmethod
    def reset(self, pe_cycles: float, rng) -> TelemetrySnapshot:
        """Bring the drive/model to a known episode-start state; return snapshot."""

    @abstractmethod
    def step(self, action_def: dict) -> StepOutcome:
        """Execute one action; return the resulting outcome."""

    def close(self) -> None:  # optional
        pass
