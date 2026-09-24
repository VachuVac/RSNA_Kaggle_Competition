"""Initialise NVML at interpreter start, before anything in the process calls `cuInit`.

With all four A5000s visible through Docker Desktop's WSL2 GPU-PV (driver 573.24), the first
`cuInit` in a process segfaults unless NVML was initialised earlier in that process; with NVML
first it succeeds every time. Measured 2026-09-24, see `docs/environment.md`. Installed into the
image's site-packages and loaded for every Python process by `wsl_nvml_first.pth`, so torchrun
workers and notebooks are covered too. Does nothing where there is no NVIDIA driver.
"""

import ctypes

try:
    _nvml = ctypes.CDLL("libnvidia-ml.so.1")
except OSError:
    pass
else:
    if _nvml.nvmlInit_v2() == 0:
        _nvml.nvmlShutdown()
