"""Interchangeable telemetry backends behind the same 28-dim observation seam.

`SimulatorBackend` drives the causal model (Phase 1, any OS, no hardware).
`HardwareBackend` drives a real QLC NVMe drive on Linux (Phase 3+).

Both return a `TelemetrySnapshot` + `StepOutcome`, so the Gymnasium env, the
reward function, the policy network, and the failure logger are identical
regardless of which one is attached. This is what makes a sim-trained policy
runnable on hardware without retraining the network architecture.
"""

from .base import Backend, StepOutcome, TelemetrySnapshot
from .simulator_backend import SimulatorBackend

__all__ = ["Backend", "StepOutcome", "TelemetrySnapshot", "SimulatorBackend"]
