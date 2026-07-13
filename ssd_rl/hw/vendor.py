"""Vendor QLC telemetry (obs dims 14-19): ECC budget, read retries, UECC flag,
read-disturb counter, SLC occupancy, program-disturb flag.

These are NOT standard SMART fields. Each vendor exposes them in a proprietary
log page at proprietary byte offsets. This module reads a raw binary log page
and unpacks named fields per a `VendorConfig` the firmware team fills in.

Until real offsets are configured, `available=False` and the HardwareBackend
falls back to SMART-derived *proxies* (clearly flagged) so training/analysis
knows dims 14-19 are estimated, not measured. Do not trust proxy values for
retention-cliff localization — that campaign needs real vendor telemetry.

Configure by writing a JSON file (see data/vendor_config.example.json) and
passing --vendor-config to the hardware runner.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field

from . import shell


@dataclass
class VendorField:
    offset: int                 # byte offset into the log page
    fmt: str                    # struct format, e.g. "<H" (LE uint16), "<I", "B"
    scale: float = 1.0          # multiply raw by this
    kind: str = "value"         # "value" | "flag"


@dataclass
class VendorConfig:
    """Maps the six QLC signals onto a vendor log page. Fill from firmware spec."""

    log_id: int = 0xCA          # e.g. Samsung 0xCA, Micron 0xD0, Kioxia 0xFB
    log_len: int = 512
    fields: dict = field(default_factory=dict)  # name -> VendorField
    available: bool = False     # True only once offsets are confirmed real

    @classmethod
    def from_file(cls, path: str) -> "VendorConfig":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        fields = {name: VendorField(**spec) for name, spec in raw.get("fields", {}).items()}
        return cls(
            log_id=int(str(raw.get("log_id", "0xCA")), 0),
            log_len=int(raw.get("log_len", 512)),
            fields=fields,
            available=bool(raw.get("available", False)) and bool(fields),
        )


# The six signals the backend needs. Names are the contract with the backend.
REQUIRED_SIGNALS = (
    "ecc_strength_pct",     # 0..100  -> ecc_used
    "read_retry_count",     # 0..8    -> read_retry
    "uecc_flag",            # 0/1     -> uecc
    "read_disturb_raw",     # counter -> disturb delta (backend deltas it)
    "slc_occupancy_pct",    # 0..100  -> slc_free_pct = 100 - occupancy? see note
    "program_disturb_flag", # 0/1     -> program_disturb
)


def unpack_log_page(raw: bytes, cfg: VendorConfig) -> dict:
    """Unpack named vendor fields from a raw log-page byte buffer."""
    out = {}
    for name, fld in cfg.fields.items():
        size = struct.calcsize(fld.fmt)
        if fld.offset + size > len(raw):
            continue
        (val,) = struct.unpack(fld.fmt, raw[fld.offset:fld.offset + size])
        out[name] = bool(val) if fld.kind == "flag" else val * fld.scale
    return out


class VendorReader:
    def __init__(self, device_ctrl: str, cfg: VendorConfig | None = None):
        self.device_ctrl = device_ctrl
        self.cfg = cfg or VendorConfig()

    @property
    def available(self) -> bool:
        return self.cfg.available

    def read_raw(self) -> bytes:
        """Fetch the vendor log page as raw bytes (`nvme get-log -b`)."""
        r = shell.run([
            "nvme", "get-log", self.device_ctrl,
            f"--log-id={hex(self.cfg.log_id)}", f"--log-len={self.cfg.log_len}", "-b",
        ], timeout=10)
        if not r.ok:
            return b""
        # -b writes binary to stdout; subprocess text mode may mangle it, so the
        # real reader should use binary capture. See HardwareBackend note.
        return r.stdout.encode("latin-1", errors="ignore")

    def read(self) -> dict:
        """Return the six QLC signals, or {} if vendor telemetry is unavailable."""
        if not self.cfg.available:
            return {}
        raw = self.read_raw()
        if not raw:
            return {}
        return unpack_log_page(raw, self.cfg)
