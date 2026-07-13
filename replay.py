"""Deterministic failure replay (Phase 4).

Re-runs an exact action sequence on a real drive to reproduce a captured
failure for firmware root-cause analysis. Input is either:
  * a bug-report JSON (uses reproduction.action_sequence), or
  * a failure_trajectories.json (uses the recorded action order), or
  * a plain JSON list of action ids.

  !!  ERASES THE TARGET DRIVE. Sacrificial validation drive only.

    python replay.py --device /dev/nvme0n1 --device-ctrl /dev/nvme0 \
        --trajectory runs/hw_.../bug_CSTS_ASSERT_....json \
        --i-understand-this-erases-the-drive
"""

import argparse
import json

from ssd_rl.actions import ACTIONS
from ssd_rl.backends.hardware_backend import HardwareBackend
from ssd_rl.config import SimParams, SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv
from ssd_rl.failure_logger import FailureLogger
from ssd_rl.hw.vendor import VendorConfig


def load_action_ids(path: str) -> list[int]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "reproduction" in data:      # bug report
        return [a["id"] for a in data["reproduction"]["action_sequence"]]
    if isinstance(data, list) and data and isinstance(data[0], dict) and "action" in data[0]:
        # failure_trajectories.json — map recorded desc back to ids
        by_desc = {a["desc"]: a["id"] for a in ACTIONS}
        return [by_desc[e["action"]] for e in data if e["action"] in by_desc]
    if isinstance(data, list):                                  # plain id list
        return [int(x) for x in data]
    raise ValueError(f"Unrecognized trajectory format in {path}")


def main(args):
    ids = load_action_ids(args.trajectory)
    print(f"[replay] {len(ids)} actions from {args.trajectory}")

    vendor_cfg = VendorConfig.from_file(args.vendor_config) if args.vendor_config else VendorConfig()
    backend = HardwareBackend(
        device=args.device, device_ctrl=args.device_ctrl,
        allow_destructive=args.i_understand_this_erases_the_drive,
        vendor_config=vendor_cfg, sim_params=SimParams(pe_rated=args.pe_rated),
    )
    logger = FailureLogger(verbose=True)
    env = SSDWorstCaseEnv(config=SSDEnvConfig(max_steps_per_episode=len(ids) + 1),
                          backend=backend, failure_logger=logger)

    obs, _ = env.reset()
    reproduced = set()
    for i, a in enumerate(ids):
        obs, reward, terminated, truncated, info = env.step(a)
        if info["failures"]:
            reproduced.update(info["failures"])
            print(f"  step {i:>3} {info['action']:<24} -> {info['failures']}")
        if terminated:
            print(f"[replay] terminated at step {i} (fatal failure reproduced).")
            break
    env.close()
    print(f"[replay] reproduced failures: {sorted(reproduced) or 'none'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    p.add_argument("--device-ctrl", required=True)
    p.add_argument("--trajectory", required=True, help="bug report / trajectory / id-list JSON")
    p.add_argument("--pe-rated", type=float, default=150.0)
    p.add_argument("--vendor-config", default=None)
    p.add_argument("--i-understand-this-erases-the-drive", dest="i_understand_this_erases_the_drive",
                   action="store_true")
    main(p.parse_args())
