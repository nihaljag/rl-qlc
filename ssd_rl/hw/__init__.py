"""Real-hardware telemetry and I/O for Linux + NVMe (Phase 3+).

Every module here is import-safe on any OS: the pure parse/build functions
(``parse_smart``, ``parse_show_regs``, ``build_fio_cmd`` ...) have no
subprocess or platform dependency and are unit-tested on Windows/CI. Only the
``*Reader.read()`` / ``FioRunner.run()`` methods actually shell out, and they
are only called on the Linux test host.
"""
