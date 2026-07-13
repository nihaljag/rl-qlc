"""fio workload execution for all 32 actions.

`build_fio_cmd` and `parse_fio` are pure and unit-tested. `FioRunner.run`
shells out with a watchdog.

Correctness fixes vs spec §15:
  * Default ioengine is io_uring (Ubuntu 26 kernel); libaio caps effective
    queue depth and QD=1024 needs io_uring or a tuned aio-max-nr. Override via
    FioRunner(ioengine=...).
  * Verify actions do NOT run time_based random overwrites of md5-verified data
    (the spec's approach flags spurious mismatches when in-flight writes overlap
    verified LBAs). Instead: a bounded, fixed-offset write pass followed by a
    read-verify pass over the SAME region with a fixed seed. A real mismatch
    here (verify fail, job error == 0) is a genuine silent corruption.
  * Every run has a watchdog = runtime + margin; a timeout is recorded, not
    raised, so the backend can poll CSTS and recover.
"""

from __future__ import annotations

import json

from . import shell

DEFAULT_IOENGINE = "io_uring"
WATCHDOG_MARGIN_S = 60


def build_fio_cmd(action: dict, device: str, ioengine: str = DEFAULT_IOENGINE,
                  verify_region_offset: str = "0%", verify_region_size: str | None = None) -> list[str]:
    """Assemble an fio argv for a normal (non-special) action."""
    cmd = [
        "fio",
        f"--filename={device}",
        f"--name={action['desc']}",
        f"--rw={action['rw']}",
        f"--bs={action['bs']}",
        f"--iodepth={action['iodepth']}",
        f"--runtime={action['runtime']}",
        f"--ioengine={ioengine}",
        "--direct=1",
        "--time_based=1",
        "--group_reporting",
        "--output-format=json",
        "--norandommap" if action.get("iodepth", 1) >= 256 else "--randrepeat=1",
    ]
    if action.get("rwmixread") is not None:
        cmd.append(f"--rwmixread={action['rwmixread']}")
    if action.get("trim_pct"):
        cmd.append(f"--trim_percentage={action['trim_pct']}")
    if action.get("fsync"):
        cmd.append("--fsync=1")
    if action.get("fill_pct"):
        # bounded pre-fill region; the campaign preconditioner does full fills.
        cmd += ["--time_based=0", f"--size={action['fill_pct']}%"]
    return cmd


def build_verify_cmd(device: str, ioengine: str, region_offset: str = "0%",
                     region_size: str = "4G", bs: str = "4k") -> list[str]:
    """Write-then-verify over a bounded, non-overlapping region (no time_based).

    A verify failure with job error == 0 is a genuine silent data mismatch.
    """
    return [
        "fio",
        f"--filename={device}",
        "--name=verify_region",
        "--rw=write",
        f"--bs={bs}",
        "--iodepth=16",
        f"--ioengine={ioengine}",
        "--direct=1",
        f"--offset={region_offset}",
        f"--size={region_size}",
        "--verify=crc32c",
        "--do_verify=1",
        "--verify_fatal=0",
        "--verify_dump=1",
        "--randrepeat=1",
        "--group_reporting",
        "--output-format=json",
    ]


def parse_fio(raw: str) -> dict:
    """Parse fio JSON output into the stats the env's obs assembly needs."""
    data = json.loads(raw)
    job = data["jobs"][0]
    rd, wr = job.get("read", {}), job.get("write", {})
    error = int(job.get("error", 0))
    vstat = job.get("verify_stat", {}) or {}
    # fio reports verify failures in job['error'] and/or a verify section; use both.
    verify_fail = int(vstat.get("fail", 0)) > 0 or "verify" in str(job.get("error_str", "")).lower()

    def p99_us(sec):
        clat = sec.get("clat_ns", {})
        pct = clat.get("percentile", {})
        return float(pct.get("99.000000", clat.get("max", 0))) / 1000.0

    return {
        "lat_read_p99_us": p99_us(rd),
        "lat_write_p99_us": p99_us(wr),
        "iops_read": float(rd.get("iops", 0.0)),
        "iops_write": float(wr.get("iops", 0.0)),
        "throughput_read_mbs": float(rd.get("bw_bytes", 0.0)) / 1e6,
        "throughput_write_mbs": float(wr.get("bw_bytes", 0.0)) / 1e6,
        "integrity_failed": error != 0,
        # silent mismatch = data wrong but the command "succeeded"
        "silent_mismatch": verify_fail and error == 0,
        "error": error,
    }


class FioRunner:
    def __init__(self, device: str, ioengine: str = DEFAULT_IOENGINE):
        self.device = device
        self.ioengine = ioengine

    def run(self, action: dict) -> dict:
        """Execute an action. Returns fio stats + a 'timeout' flag on watchdog trip."""
        if action.get("verify") or action.get("compare"):
            cmd = build_verify_cmd(self.device, self.ioengine)
        else:
            cmd = build_fio_cmd(action, self.device, self.ioengine)

        watchdog = float(action.get("runtime", 10)) + WATCHDOG_MARGIN_S
        r = shell.run(cmd, timeout=watchdog)
        if r.timed_out:
            # fio hung — almost always a stalled/asserting controller.
            return {"timeout": True, "integrity_failed": False,
                    "lat_read_p99_us": 1e6, "lat_write_p99_us": 1e6,
                    "iops_read": 0.0, "iops_write": 0.0,
                    "throughput_read_mbs": 0.0, "throughput_write_mbs": 0.0}
        if not r.ok:
            return {"fio_error": r.stderr.strip()[:200], "integrity_failed": False}
        try:
            return parse_fio(r.stdout)
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            return {"parse_error": str(e), "integrity_failed": False}

    def run_ps_cycle(self, action: dict, protocol_reader) -> dict:
        """Cycle NVMe power states around a bounded write+verify."""
        seq = action.get("ps_cycle", [0, 3, 0])
        protocol_reader.set_power_state(int(seq[1]))
        # settle in the low-power state, then resume and verify integrity
        stats = {}
        protocol_reader.set_power_state(int(seq[-1]))
        verify = dict(action, verify="crc32c", compare=False, ps_cycle=None)
        stats = self.run(verify)
        stats["power_state"] = int(max(seq))
        return stats
