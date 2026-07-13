"""Pure-function tests for the hardware layer — run anywhere, no drive needed.

These validate the parsing/command-building logic that can't be exercised
without Linux+NVMe. Feed captured tool output, assert the normalized result.
"""

import struct

import pytest

from ssd_rl.hw import fio_runner, protocol_reader, smart_reader
from ssd_rl.hw.endurance import EnduranceTracker
from ssd_rl.hw.vendor import VendorConfig, VendorField, unpack_log_page


# ── SMART ────────────────────────────────────────────────────────────────────

def test_parse_smart_kelvin_and_units():
    raw = {
        "avail_spare": 78, "spare_thresh": 10, "percent_used": 42,
        "data_units_written": 2_000_000, "data_units_read": 1_000_000,
        "media_errors": 3, "temperature": 320, "critical_warning": 4,
        "warning_temp_time": 12,
    }
    s = smart_reader.parse_smart(raw)
    assert s["temperature_c"] == pytest.approx(47.0)      # 320K - 273
    assert s["gb_written"] == pytest.approx(2_000_000 * 512_000 / 1e9)
    assert s["percent_used"] == 42
    assert s["critical_warning"] == 4


def test_parse_smart_handles_missing_fields():
    s = smart_reader.parse_smart({})
    assert s["avail_spare"] == 100 and s["percent_used"] == 0


# ── CSTS / registers ─────────────────────────────────────────────────────────

def test_csts_cfs_bit():
    assert protocol_reader.parse_csts(0x2)["cfs"] is True
    assert protocol_reader.parse_csts(0x1)["cfs"] is False   # RDY only
    assert protocol_reader.parse_csts(0x3)["rdy"] is True


def test_extract_csts_from_json_and_text():
    assert protocol_reader.extract_csts_register('{"csts": 3}') == 3
    assert protocol_reader.extract_csts_register('{"csts": "0x2"}') == 2
    assert protocol_reader.extract_csts_register("csts    : 0x1") == 1


def test_parse_power_state():
    out = "get-feature:0x2 (Power Management), Current value:0x00000003"
    assert protocol_reader.parse_power_state(out) == 3


def test_parse_error_log_counts_aborts():
    data = {"errors": [
        {"status_field": 0x07}, {"status_field": 0x04}, {"status_field": 0x07},
    ]}
    assert protocol_reader.parse_error_log(data)["abort_count"] >= 1


# ── fio ──────────────────────────────────────────────────────────────────────

def test_build_fio_cmd_high_qd_uses_norandommap():
    action = {"desc": "qd1024", "rw": "write", "bs": "4k", "iodepth": 1024, "runtime": 30}
    cmd = fio_runner.build_fio_cmd(action, "/dev/nvme0n1")
    assert "--iodepth=1024" in cmd
    assert "--ioengine=io_uring" in cmd
    assert "--norandommap" in cmd


def test_build_verify_cmd_is_bounded_and_not_time_based():
    cmd = fio_runner.build_verify_cmd("/dev/nvme0n1", "io_uring")
    assert "--verify=crc32c" in cmd
    assert not any(c.startswith("--time_based") for c in cmd)  # avoids false mismatches
    assert any(c.startswith("--size=") for c in cmd)


def test_parse_fio_silent_mismatch():
    raw = """
    {"jobs": [{"error": 0, "verify_stat": {"fail": 2},
      "read": {"iops": 100, "clat_ns": {"percentile": {"99.000000": 5000}}},
      "write": {"iops": 0, "clat_ns": {"percentile": {"99.000000": 0}}}}]}
    """
    stats = fio_runner.parse_fio(raw)
    assert stats["silent_mismatch"] is True       # verify failed, no job error
    assert stats["integrity_failed"] is False
    assert stats["lat_read_p99_us"] == pytest.approx(5.0)   # 5000 ns -> 5 us


def test_parse_fio_error_is_integrity_failure():
    raw = '{"jobs": [{"error": 22, "read": {}, "write": {}}]}'
    stats = fio_runner.parse_fio(raw)
    assert stats["integrity_failed"] is True
    assert stats["silent_mismatch"] is False


# ── vendor log page ──────────────────────────────────────────────────────────

def test_unpack_vendor_log_page():
    buf = bytearray(64)
    struct.pack_into("<H", buf, 16, 9500)   # ecc_strength raw (scale 0.01 -> 95.0)
    struct.pack_into("B", buf, 32, 1)       # uecc flag
    cfg = VendorConfig(fields={
        "ecc_strength_pct": VendorField(offset=16, fmt="<H", scale=0.01),
        "uecc_flag": VendorField(offset=32, fmt="B", kind="flag"),
    })
    out = unpack_log_page(bytes(buf), cfg)
    assert out["ecc_strength_pct"] == pytest.approx(95.0)
    assert out["uecc_flag"] is True


def test_vendor_config_unavailable_by_default():
    assert VendorConfig().available is False   # forces proxy mode until configured


# ── endurance tracker ────────────────────────────────────────────────────────

def test_endurance_budget_exhaustion():
    t = EnduranceTracker(capacity_gb=500.0, budget_pe_cycles=1.0)
    t.update(0.0)              # baseline
    t.update(250.0, waf=1.0)   # 250 GB written of a 500 GB drive = 0.5 P/E
    assert not t.exhausted
    t.update(600.0, waf=1.0)   # 600 GB -> 1.2 P/E > budget
    assert t.exhausted
