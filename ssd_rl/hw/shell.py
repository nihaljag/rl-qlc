"""Thin subprocess helper with a hard watchdog.

A firmware assert makes the drive unresponsive and any nvme/fio command can
hang forever. Every shell-out here has a timeout; a timeout is a signal, not a
crash — callers inspect `CmdResult.timed_out`.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def run(cmd: list[str], timeout: float = 15.0) -> CmdResult:
    """Run a command, capturing output. Never raises on non-zero/timeout."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return CmdResult(p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired as e:
        return CmdResult(124, e.stdout or "", (e.stderr or "") + "\n[timeout]", timed_out=True)
    except FileNotFoundError as e:
        return CmdResult(127, "", f"[not found] {e}")


def have(tool: str) -> bool:
    """True if `tool` is on PATH (e.g. 'nvme', 'fio')."""
    return shutil.which(tool) is not None
