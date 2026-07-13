"""SMART telemetry via `nvme smart-log ... -o json`.

`parse_smart` is pure (dict -> dict) and unit-tested with captured fixtures.
`SmartReader.read` shells out on the Linux host.
"""

from __future__ import annotations

import json

from . import shell


def parse_smart(data: dict) -> dict:
    """Normalize an `nvme smart-log -o json` payload to physical units.

    nvme-cli reports temperature in Kelvin, data units in 512000-byte blocks,
    critical_warning as an 8-bit field. Field names are stable across recent
    nvme-cli; a few vintages use `temperature_sensor_1` etc.
    """
    def g(*keys, default=0):
        for k in keys:
            if k in data and data[k] is not None:
                return data[k]
        return default

    temp_k = g("temperature", default=0)
    # Some versions report composite temp under a sensor key; keep Kelvin->C.
    temp_c = (temp_k - 273) if temp_k > 200 else temp_k
    du_written = int(g("data_units_written", default=0))
    du_read = int(g("data_units_read", default=0))
    return {
        "avail_spare": int(g("avail_spare", default=100)),
        "spare_thresh": int(g("spare_thresh", default=10)),
        "percent_used": int(g("percent_used", default=0)),
        "data_units_written": du_written,
        "data_units_read": du_read,
        "gb_written": du_written * 512_000 / 1e9,
        "media_errors": int(g("media_errors", "num_media_errors", default=0)),
        "num_err_log_entries": int(g("num_err_log_entries", default=0)),
        "temperature_c": float(temp_c),
        "critical_warning": int(g("critical_warning", default=0)),
        "warning_temp_time": int(g("warning_temp_time", default=0)),
        "critical_comp_time": int(g("critical_comp_time", default=0)),
        # Vendor-specific NAND write counter, if the drive exposes it in SMART:
        "nand_bytes_written": float(g("nand_bytes_written",
                                      "physical_media_units_written", default=0)),
    }


class SmartReader:
    def __init__(self, device_ctrl: str):
        self.device_ctrl = device_ctrl

    def read(self) -> dict:
        r = shell.run(["nvme", "smart-log", self.device_ctrl, "-o", "json"], timeout=10)
        if not r.ok:
            return {}
        try:
            return parse_smart(json.loads(r.stdout))
        except (json.JSONDecodeError, KeyError):
            return {}
