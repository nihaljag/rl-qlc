"""Structured firmware bug report generation for engineering handoff (Phase 4).

On a captured failure, snapshot everything a firmware engineer needs to
reproduce and root-cause: the exact action sequence, the observation at
failure, full SMART, the NVMe error log, CSTS, the vendor log page, and the
kernel ring buffer tail. Writes both JSON (machine) and Markdown (human).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from . import shell


def collect_device_state(device_ctrl: str) -> dict:
    """Capture raw device diagnostics at the moment of failure."""
    def cap(cmd, timeout=10):
        r = shell.run(cmd, timeout=timeout)
        return r.stdout.strip() if r.ok else f"[error: rc={r.returncode} {r.stderr.strip()[:120]}]"

    return {
        "smart_log": cap(["nvme", "smart-log", device_ctrl, "-o", "json"]),
        "error_log": cap(["nvme", "error-log", device_ctrl, "-o", "json"]),
        "show_regs": cap(["nvme", "show-regs", device_ctrl, "-o", "json"]),
        "id_ctrl": cap(["nvme", "id-ctrl", device_ctrl, "-o", "json"]),
        "dmesg_tail": cap(["dmesg", "--ctime", "--level=err,warn"], timeout=8),
    }


def build_report(*, failure_type: str, device_ctrl: str, action_sequence: list[dict],
                 obs_at_failure: list[float], pe_cycles: float,
                 extra: dict | None = None) -> dict:
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "failure_type": failure_type,
        "device_ctrl": device_ctrl,
        "pe_cycles_est": pe_cycles,
        "reproduction": {
            "action_sequence": action_sequence,  # exact ids+descs to replay
            "replay_hint": "python replay.py --device <dev> --trajectory <this.json> "
                           "--i-understand-this-erases-the-drive",
        },
        "obs_at_failure": obs_at_failure,
        "device_state": collect_device_state(device_ctrl),
        "extra": extra or {},
    }


def write_report(report: dict, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = f"bug_{report['failure_type']}_{ts}"
    json_path = os.path.join(out_dir, stem + ".json")
    md_path = os.path.join(out_dir, stem + ".md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_render_md(report))
    return json_path, md_path


def _render_md(r: dict) -> str:
    seq = "\n".join(f"  {i:>3}. [{a.get('id')}] {a.get('desc')}"
                    for i, a in enumerate(r["reproduction"]["action_sequence"]))
    return f"""# Firmware Bug Report — {r['failure_type']}

- **Generated:** {r['generated_utc']}
- **Device:** {r['device_ctrl']}
- **Estimated P/E cycles:** {r['pe_cycles_est']:.1f}

## Reproduction — action sequence
{seq}

Replay deterministically:
```
{r['reproduction']['replay_hint']}
```

## Observation at failure (28-dim, normalized)
```
{r['obs_at_failure']}
```

## Device state at failure
### CSTS / registers
```
{r['device_state']['show_regs']}
```
### SMART log
```
{r['device_state']['smart_log']}
```
### NVMe error log
```
{r['device_state']['error_log']}
```
### Kernel ring buffer (errors/warnings)
```
{r['device_state']['dmesg_tail']}
```
"""
