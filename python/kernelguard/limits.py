"""Python mirror of include/kernelguard/limits.hpp (ADR-0005 P1/P3).

Kept as pure Python so CPU-only tooling can import it without the C++
extension. ``tests/python/test_cpu_unit.py`` asserts parity with
``_kernelguard_cpp`` whenever the extension is available.
"""

# The single user-facing knob: device cycles before the in-kernel watchdog fires.
DEFAULT_CYCLE_BUDGET: int = 200_000_000

# Sanity caps (fail-closed ceilings, not tuned): PTX Admission Gate.
ADMISSION_MAX_SOURCE_BYTES: int = 1_500_000
ADMISSION_MAX_VIRTUAL_REGS: int = 16_384
ADMISSION_MAX_REWRITTEN_BYTES: int = 8_000_000
