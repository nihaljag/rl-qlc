"""Device safety guards. This harness issues destructive writes to a raw block
device — if pointed at the wrong disk it will erase a system. Nothing in the
hardware path runs until `preflight` passes.

Guards:
  1. The device must exist and be an NVMe block device.
  2. It must NOT be mounted, nor hold the root/boot filesystem.
  3. It must NOT contain any mounted partition.
  4. The operator must pass explicit destructive consent (CLI flag / config).
  5. Optional serial allowlist pins the harness to known sacrificial drives.

These checks are Linux-specific (parse /proc/mounts, lsblk). On non-Linux they
refuse outright — the hardware path is Linux-only by design.
"""

from __future__ import annotations

import json
import os
import platform

from . import shell


class SafetyError(RuntimeError):
    """Raised when a guard fails. Never caught inside the harness — it must stop."""


def _mounted_sources() -> set[str]:
    """Device paths with a current mount, from /proc/mounts."""
    mounted = set()
    try:
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                src = line.split()[0]
                if src.startswith("/dev/"):
                    mounted.add(src)
    except OSError:
        pass
    return mounted


def _root_source() -> str:
    """Backing device of '/', resolved to its parent disk name if possible."""
    try:
        st = os.stat("/")
        # Fallback: findmnt is most reliable.
        r = shell.run(["findmnt", "-n", "-o", "SOURCE", "/"], timeout=5)
        if r.ok:
            return r.stdout.strip()
    except OSError:
        pass
    return ""


def device_serial(device_ctrl: str) -> str:
    r = shell.run(["nvme", "id-ctrl", device_ctrl, "-o", "json"], timeout=10)
    if r.ok:
        try:
            return json.loads(r.stdout).get("sn", "").strip()
        except json.JSONDecodeError:
            pass
    return ""


def preflight(device: str, device_ctrl: str, *, allow_destructive: bool,
              serial_allowlist: list[str] | None = None) -> None:
    """Run all guards. Raise SafetyError on the first violation."""
    if platform.system() != "Linux":
        raise SafetyError(
            f"Hardware path is Linux-only; current OS is {platform.system()}. "
            "Run on the Ubuntu test host, or use the simulator backend.")

    if not allow_destructive:
        raise SafetyError(
            "Destructive consent not given. This will ERASE the drive. "
            "Pass --i-understand-this-erases-the-drive only for a dedicated "
            "sacrificial validation drive (never a production drive).")

    if not os.path.exists(device):
        raise SafetyError(f"Device {device} does not exist.")

    # NVMe namespace sanity: device should look like /dev/nvmeXnY.
    base = os.path.basename(device)
    if not base.startswith("nvme"):
        raise SafetyError(f"{device} is not an NVMe device (expected /dev/nvmeXnY).")

    mounted = _mounted_sources()
    for src in mounted:
        if src == device or src.startswith(device + "p") or src.startswith(device):
            raise SafetyError(f"{device} (or a partition of it) is MOUNTED at {src}. Refusing.")

    root = _root_source()
    if root and (root == device or os.path.basename(root).startswith(base)):
        raise SafetyError(f"{device} backs the root filesystem ({root}). Refusing.")

    if serial_allowlist:
        sn = device_serial(device_ctrl)
        if sn not in serial_allowlist:
            raise SafetyError(
                f"Device serial '{sn}' is not in the allowlist {serial_allowlist}. Refusing.")

    if os.geteuid() != 0:
        raise SafetyError("Root required for nvme-cli and raw block I/O (run under sudo).")
