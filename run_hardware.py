"""Hardware entry point (Phase 3+) — run discovery on a REAL QLC NVMe drive.

  !!  THIS ERASES THE TARGET DRIVE. Use a dedicated sacrificial validation
  !!  drive only. Requires Linux, root, nvme-cli, fio.

Modes:
  discover   Drive the drive with a policy (a sim-trained model, or random) until
             a failure/termination or the endurance budget is spent, logging
             failures and emitting bug reports on critical events.
  replay     Re-run an exact action sequence from a trajectory file (see replay.py).

Typical bring-up sequence:
  1. python run_hardware.py smoke   --device /dev/nvme0n1 --device-ctrl /dev/nvme0
  2. python run_hardware.py discover --device /dev/nvme0n1 --device-ctrl /dev/nvme0 \
         --model runs/<sim_run>/best/best_model --budget-pe 5 \
         --i-understand-this-erases-the-drive

Start with `smoke` (a handful of low-stress steps) to confirm telemetry flows
before committing endurance.
"""

import argparse
import os
from datetime import datetime

from ssd_rl.actions import ACTIONS
from ssd_rl.backends.hardware_backend import HardwareBackend
from ssd_rl.config import SimParams, SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv
from ssd_rl.failure_logger import FailureLogger
from ssd_rl.hw import bug_report
from ssd_rl.hw.endurance import EnduranceTracker
from ssd_rl.hw.vendor import VendorConfig
from ssd_rl.rewards import FAILURE_SEVERITY


def build_hw_env(args, logger):
    vendor_cfg = VendorConfig.from_file(args.vendor_config) if args.vendor_config else VendorConfig()
    params = SimParams(capacity_gb=args.capacity_gb, pe_rated=args.pe_rated)
    endurance = EnduranceTracker(capacity_gb=args.capacity_gb, budget_pe_cycles=args.budget_pe)
    backend = HardwareBackend(
        device=args.device, device_ctrl=args.device_ctrl,
        allow_destructive=args.i_understand_this_erases_the_drive,
        serial_allowlist=args.serial_allowlist.split(",") if args.serial_allowlist else None,
        vendor_config=vendor_cfg, sim_params=params,
        ioengine=args.ioengine, endurance=endurance,
    )
    cfg = SSDEnvConfig(max_steps_per_episode=args.max_steps)
    env = SSDWorstCaseEnv(config=cfg, backend=backend, failure_logger=logger)
    return env, backend, endurance


def make_policy(args):
    if args.model:
        from stable_baselines3 import PPO
        model = PPO.load(args.model)
        return lambda obs: int(model.predict(obs, deterministic=args.deterministic)[0])
    import numpy as np
    rng = np.random.default_rng(args.seed)
    if args.mode == "smoke":
        low_stress = [0, 1, 3, 4, 17, 24, 29]  # gentle actions to confirm telemetry
        return lambda obs: low_stress[int(rng.integers(0, len(low_stress)))]
    return lambda obs: int(rng.integers(0, len(ACTIONS)))


def run(args):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.outdir, f"hw_{run_id}")
    os.makedirs(out_dir, exist_ok=True)
    logger = FailureLogger(verbose=True)

    env, backend, endurance = build_hw_env(args, logger)
    policy = make_policy(args)

    max_steps = 12 if args.mode == "smoke" else args.max_steps
    obs, info = env.reset()
    action_trace: list[dict] = []
    print(f"[hw] mode={args.mode} device={args.device} budget={args.budget_pe} P/E")
    try:
        for step in range(max_steps):
            a = policy(obs)
            obs, reward, terminated, truncated, info = env.step(a)
            action_trace.append({"id": a, "desc": ACTIONS[a]["desc"]})
            print(f"  step {step:>3} act={info['action']:<24} r={reward:7.1f} "
                  f"csts={info['csts_cfs']:.0f} temp={info['temp_c']:.0f}C "
                  f"{backend.endurance.status() if endurance else ''}")

            for f in info["failures"]:
                if FAILURE_SEVERITY.get(f) == "CRITICAL":
                    rep = bug_report.build_report(
                        failure_type=f, device_ctrl=args.device_ctrl,
                        action_sequence=action_trace, obs_at_failure=[float(x) for x in obs],
                        pe_cycles=info["percent_used"] / 100.0 * args.pe_rated)
                    jp, mp = bug_report.write_report(rep, out_dir)
                    print(f"  [BUG REPORT] {f} -> {mp}")

            if endurance and endurance.exhausted:
                print(f"[hw] endurance budget spent ({endurance.status()}). Stopping.")
                break
            if terminated:
                print(f"[hw] episode TERMINATED (fatal failure) at step {step}. Stopping.")
                break
            if truncated:
                break
    finally:
        logger.save_trajectories(os.path.join(out_dir, "failure_trajectories.json"))
        env.close()
    print(f"[hw] done. Artifacts in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "discover"], help="smoke = gentle telemetry check")
    p.add_argument("--device", required=True, help="NVMe block device, e.g. /dev/nvme0n1")
    p.add_argument("--device-ctrl", required=True, help="NVMe controller, e.g. /dev/nvme0")
    p.add_argument("--model", default=None, help="Sim-trained PPO model to guide discovery")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--budget-pe", type=float, default=2.0, help="P/E cycles allowed this run")
    p.add_argument("--pe-rated", type=float, default=150.0)
    p.add_argument("--capacity-gb", type=float, default=512.0)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--ioengine", default="io_uring")
    p.add_argument("--vendor-config", default=None, help="Vendor log-page map JSON")
    p.add_argument("--serial-allowlist", default=None, help="Comma-separated allowed serials")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="./runs")
    p.add_argument("--i-understand-this-erases-the-drive", dest="i_understand_this_erases_the_drive",
                   action="store_true", help="Required destructive consent")
    run(p.parse_args())
