"""gpu-kernel-practice 的共用工具。

    from bench import benchmark          # 正確性 + 效能 + roofline
    from bench import build_cuda         # 用 load_inline 編 .cu
    from bench import load_local         # 載入同目錄的 triton.py / cuda.py
"""

from .cuda_build import build_cuda, cuda_available
from .harness import (
    CheckResult,
    Measurement,
    Report,
    Roofline,
    benchmark,
    check_allclose,
    default_tol,
    time_fn,
)
from .loader import load_local

__all__ = [
    "benchmark",
    "check_allclose",
    "time_fn",
    "default_tol",
    "CheckResult",
    "Measurement",
    "Report",
    "Roofline",
    "build_cuda",
    "cuda_available",
    "load_local",
]
