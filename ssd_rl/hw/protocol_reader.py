"""NVMe protocol state: CSTS.CFS, error log, power state, abort count, reset.

All standard nvme-cli — no vendor IOCTL. Parse functions are pure and tested.

Robustness fixes vs spec §14:
  * CSTS is read as an integer register and bit-masked (CFS = bit 1), not
    scraped from `-H` human text (which drifts across nvme-cli versions).
  * Power state is parsed from the get-feature result integer (bits 0-4).
"""

from __future__ import annotations

import json
import re

from . import shell

CSTS_RDY = 0x1
CSTS_CFS = 0x2   # Controller Fatal Status — firmware assert
CSTS_SHST_MASK = 0xC

# NVMe generic command status codes that mean the command was aborted.
_ABORT_STATUS_CODES = {0x07, 0x08}  # Command Abort Requested / Aborted due to SQ deletion


def parse_csts(register_value: int) -> dict:
    return {
        "csts_raw": register_value,
        "rdy": bool(register_value & CSTS_RDY),
        "cfs": bool(register_value & CSTS_CFS),
        "shutdown_status": (register_value & CSTS_SHST_MASK) >> 2,
    }


def extract_csts_register(show_regs_json_or_text: str) -> int:
    """Pull the CSTS 32-bit value from `nvme show-regs` output (json or text)."""
    s = show_regs_json_or_text.strip()
    # Preferred: JSON output (`-o json`) -> {"csts": <int or hexstr>, ...}
    try:
        d = json.loads(s)
        if "csts" in d:
            v = d["csts"]
            return int(v, 16) if isinstance(v, str) else int(v)
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    # Fallback: human/normal output, e.g. "csts    : 0x1" or "CSTS  0x00000001"
    m = re.search(r"csts[^0-9a-fx]*((?:0x)?[0-9a-fA-F]+)", s, re.IGNORECASE)
    if m:
        tok = m.group(1)
        return int(tok, 16) if tok.lower().startswith("0x") else int(tok, 16)
    return 0


def parse_error_log(data) -> dict:
    """Count abort entries in `nvme error-log -o json`.

    Timeouts are NOT reliably in the device error log — they are host/driver
    events. This counts device-reported aborts only; host timeouts come from
    fio and dmesg.
    """
    entries = []
    if isinstance(data, dict):
        entries = data.get("errors", data.get("error_log", []))
    elif isinstance(data, list):
        entries = data
    aborts = 0
    for e in entries:
        sf = int(e.get("status_field", 0))
        # status_field low byte is the status code (bits 0-7); mask phase bit.
        code = (sf >> 1) & 0xFF if sf > 0xFF else sf & 0xFF
        if (code & 0xFF) in _ABORT_STATUS_CODES:
            aborts += 1
    return {"abort_count": aborts, "num_entries": len(entries)}


def parse_power_state(get_feature_output: str) -> int:
    """Parse current power state from `nvme get-feature -f 0x02` output.

    Line looks like: 'get-feature:0x2 (Power Management), Current value:0x00000000'
    PS is bits 0-4 of the result.
    """
    m = re.search(r"current value\s*[:=]\s*(0x[0-9a-fA-F]+|\d+)", get_feature_output, re.IGNORECASE)
    if not m:
        return 0
    tok = m.group(1)
    val = int(tok, 16) if tok.lower().startswith("0x") else int(tok)
    return val & 0x1F


class ProtocolReader:
    def __init__(self, device_ctrl: str):
        self.device_ctrl = device_ctrl

    def read_csts(self) -> dict:
        # Try JSON first, then normal output.
        r = shell.run(["nvme", "show-regs", self.device_ctrl, "-o", "json"], timeout=5)
        if not r.ok or not r.stdout.strip():
            r = shell.run(["nvme", "show-regs", self.device_ctrl], timeout=5)
        if r.timed_out:
            # A hung controller is itself a strong fatal-status signal.
            return {"csts_raw": CSTS_CFS, "cfs": True, "rdy": False,
                    "shutdown_status": 0, "unreachable": True}
        return parse_csts(extract_csts_register(r.stdout))

    def read_abort_count(self) -> int:
        r = shell.run(["nvme", "error-log", self.device_ctrl, "-o", "json"], timeout=5)
        if not r.ok:
            return 0
        try:
            return parse_error_log(json.loads(r.stdout))["abort_count"]
        except json.JSONDecodeError:
            return 0

    def read_power_state(self) -> int:
        r = shell.run(["nvme", "get-feature", self.device_ctrl, "-f", "0x02", "-H"], timeout=5)
        return parse_power_state(r.stdout) if r.ok else 0

    def set_power_state(self, ps: int) -> bool:
        r = shell.run(["nvme", "set-feature", self.device_ctrl, "-f", "0x02",
                       "-v", str(ps)], timeout=10)
        return r.ok

    def reset_controller(self) -> bool:
        """Recover a fatal-status controller. Returns True if CSTS.CFS clears."""
        shell.run(["nvme", "reset", self.device_ctrl], timeout=30)
        shell.run(["nvme", "ns-rescan", self.device_ctrl], timeout=30)
        return not self.read_csts().get("cfs", False)
