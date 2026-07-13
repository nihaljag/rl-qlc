"""32 discrete stress actions (spec §6, unchanged).

Category A: NAND stress (17) | B: NVMe protocol stress (10)
Category C: consumer product stress (3) | D: compound cross-domain (2)
"""

ACTIONS = [
    # ── Category A: NAND Stress (17 actions) ─────────────────────────────────
    {"id":  0, "cat": "A", "desc": "seq_write_4k_qd1",       "rw": "write",     "bs": "4k",   "iodepth": 1,    "runtime": 10},
    {"id":  1, "cat": "A", "desc": "seq_write_128k_qd32",    "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 10},
    {"id":  2, "cat": "A", "desc": "seq_write_1m_qd64",      "rw": "write",     "bs": "1m",   "iodepth": 64,   "runtime": 10},
    {"id":  3, "cat": "A", "desc": "rand_write_4k_qd1",      "rw": "randwrite", "bs": "4k",   "iodepth": 1,    "runtime": 10},
    {"id":  4, "cat": "A", "desc": "rand_write_4k_qd32",     "rw": "randwrite", "bs": "4k",   "iodepth": 32,   "runtime": 10},
    {"id":  5, "cat": "A", "desc": "rand_write_4k_qd128",    "rw": "randwrite", "bs": "4k",   "iodepth": 128,  "runtime": 10},
    {"id":  6, "cat": "A", "desc": "rand_read_4k_qd256",     "rw": "randread",  "bs": "4k",   "iodepth": 256,  "runtime": 10},
    {"id":  7, "cat": "A", "desc": "fill_to_50pct",          "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 30, "fill_pct": 50},
    {"id":  8, "cat": "A", "desc": "fill_to_80pct",          "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 30, "fill_pct": 80},
    {"id":  9, "cat": "A", "desc": "fill_to_95pct",          "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 60, "fill_pct": 95},
    {"id": 10, "cat": "A", "desc": "sustained_read_sweep",   "rw": "read",      "bs": "128k", "iodepth": 32,   "runtime": 30, "passes": 3},
    {"id": 11, "cat": "A", "desc": "cold_hot_interleave",    "rw": "randwrite", "bs": "4k",   "iodepth": 16,   "runtime": 20, "cold_hot": True},
    {"id": 12, "cat": "A", "desc": "slc_cache_exhaustion",   "rw": "write",     "bs": "128k", "iodepth": 32,   "runtime": 60, "exhaust_slc": True},
    {"id": 13, "cat": "A", "desc": "thermal_soak_read",      "rw": "randread",  "bs": "4k",   "iodepth": 32,   "runtime": 30, "thermal": True},
    {"id": 14, "cat": "A", "desc": "low_pe_retention_stress","rw": "randread",  "bs": "4k",   "iodepth": 1,    "runtime": 30, "idle_soak_hrs": 48},
    {"id": 15, "cat": "A", "desc": "program_disturb_pattern","rw": "write",     "bs": "4k",   "iodepth": 1,    "runtime": 20, "adjacent_page": True},
    {"id": 16, "cat": "A", "desc": "trim_and_write",         "rw": "randwrite", "bs": "4k",   "iodepth": 32,   "runtime": 15, "trim_pct": 30},

    # ── Category B: NVMe Protocol Stress (10 actions) ────────────────────────
    {"id": 17, "cat": "B", "desc": "qd1_baseline",           "rw": "randread",  "bs": "4k",   "iodepth": 1,    "runtime": 10},
    {"id": 18, "cat": "B", "desc": "qd256_burst",            "rw": "randwrite", "bs": "4k",   "iodepth": 256,  "runtime": 30},
    {"id": 19, "cat": "B", "desc": "qd1024_burst",           "rw": "write",     "bs": "4k",   "iodepth": 1024, "runtime": 30},
    {"id": 20, "cat": "B", "desc": "chunk_512b_sustained",   "rw": "randwrite", "bs": "512",  "iodepth": 32,   "runtime": 20},
    {"id": 21, "cat": "B", "desc": "chunk_512k_sustained",   "rw": "write",     "bs": "512k", "iodepth": 4,    "runtime": 20},
    {"id": 22, "cat": "B", "desc": "mixed_cmd_wr_rd_trim",   "rw": "randrw",    "bs": "4k",   "iodepth": 32,   "runtime": 20, "trim_pct": 20, "rwmixread": 30},
    {"id": 23, "cat": "B", "desc": "flush_wr_rd_interleave", "rw": "randwrite", "bs": "4k",   "iodepth": 4,    "runtime": 20, "fsync": True},
    {"id": 24, "cat": "B", "desc": "nvme_compare_sweep",     "rw": "read",      "bs": "4k",   "iodepth": 1,    "runtime": 30, "compare": True},
    {"id": 25, "cat": "B", "desc": "rw_ratio_sweep",         "rw": "randrw",    "bs": "4k",   "iodepth": 32,   "runtime": 30, "rwmix_sweep": True},
    {"id": 26, "cat": "B", "desc": "ps0_ps3_ps0_cycle",      "rw": "randwrite", "bs": "4k",   "iodepth": 8,    "runtime": 20, "ps_cycle": [0, 3, 0]},

    # ── Category C: Consumer Product Stress (3 actions) ──────────────────────
    {"id": 27, "cat": "C", "desc": "ps4_deep_sleep_resume",  "rw": "randwrite", "bs": "4k",   "iodepth": 4,    "runtime": 20, "ps_cycle": [0, 4, 0]},
    {"id": 28, "cat": "C", "desc": "throttle_zone_io",       "rw": "randwrite", "bs": "4k",   "iodepth": 32,   "runtime": 30, "thermal_stress": True},
    {"id": 29, "cat": "C", "desc": "integrity_verify_full",  "rw": "randwrite", "bs": "4k",   "iodepth": 1,    "runtime": 30, "verify": "md5"},

    # ── Category D: Compound Cross-Domain Stress (2 actions) ─────────────────
    {"id": 30, "cat": "D", "desc": "compound_nand_qd1024",   "rw": "write",     "bs": "4k",   "iodepth": 1024, "runtime": 60, "fill_pct": 95, "compound": True},
    {"id": 31, "cat": "D", "desc": "compound_thermal_qd_pe", "rw": "randrw",    "bs": "4k",   "iodepth": 256,  "runtime": 60, "thermal_stress": True, "compound": True, "rwmixread": 30},
]

assert len(ACTIONS) == 32
assert all(a["id"] == i for i, a in enumerate(ACTIONS))
