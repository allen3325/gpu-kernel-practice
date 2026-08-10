"""01-vector-add / cuda.cu 的 Python 包裝。

把 cuda.cu 丟給 load_inline 編譯，回傳可以直接呼叫的函式。
第一次會花 20~60 秒編譯，之後 ninja 會判斷沒改就直接沿用。

在 notebook 裡的用法：

    from bench.loader import load_local
    cuda_impl = load_local("cuda.py", caller_file="kernels/01-vector-add/x")  # 或直接 import
    add = cuda_impl.get_impls()["cuda naive"]

改完 cuda.cu 之後要在同一個 notebook kernel 裡看到新版本：
build_cuda 會把原始碼的 hash 放進 module 名字，所以只要重新呼叫
`load(fresh=False)` 就會編出一個新的 module，不會被 Python 的 import cache 騙。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402

from bench.cuda_build import build_cuda  # noqa: E402

SOURCE = _HERE / "cuda.cu"

# pybind 的綁定由 load_inline 依這份宣告自動產生（編譯這段的是 g++ 不是 nvcc）。
# 這幾行必須跟 cuda.cu 裡的定義**逐字相符**，否則會 link 不到。
CPP_DECLS = """
torch::Tensor vector_add_naive(torch::Tensor a, torch::Tensor b, int64_t block);
torch::Tensor vector_add_vec4(torch::Tensor a, torch::Tensor b, int64_t block);
torch::Tensor vector_add_vec4_gridstride(torch::Tensor a, torch::Tensor b,
                                         int64_t block, int64_t waves);
"""
FUNCTIONS = ["vector_add_naive", "vector_add_vec4", "vector_add_vec4_gridstride"]

_module = None


def load(verbose: bool = False, fresh: bool = False, extra_cuda_cflags=None):
    """編譯（或取用已編譯的）extension。"""
    global _module
    if _module is None or fresh or extra_cuda_cflags is not None:
        _module = build_cuda(
            "vector_add_cuda",
            SOURCE,
            cpp_source=CPP_DECLS,
            functions=FUNCTIONS,
            verbose=verbose,
            fresh=fresh,
            extra_cuda_cflags=extra_cuda_cflags,
        )
    return _module


def vector_add_naive(x: torch.Tensor, y: torch.Tensor, block: int = 256) -> torch.Tensor:
    return load().vector_add_naive(x, y, block)


def vector_add_vec4(x: torch.Tensor, y: torch.Tensor, block: int = 256) -> torch.Tensor:
    return load().vector_add_vec4(x, y, block)


def vector_add_vec4_gridstride(
    x: torch.Tensor, y: torch.Tensor, block: int = 256, waves: int = 4
) -> torch.Tensor:
    return load().vector_add_vec4_gridstride(x, y, block, waves)


def get_impls() -> dict:
    """給 bench.py 用的候選清單。順序就是優化的順序。"""
    return {
        "cuda naive bs=256": lambda x, y: vector_add_naive(x, y, 256),
        "cuda naive bs=512": lambda x, y: vector_add_naive(x, y, 512),
        "cuda vec4 bs=256": lambda x, y: vector_add_vec4(x, y, 256),
        "cuda vec4+gridstride": lambda x, y: vector_add_vec4_gridstride(x, y, 256, 4),
    }


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("這台機器沒有 CUDA 裝置，無法編譯／執行 CUDA extension。")
    print(f"編譯 {SOURCE} ...")
    load(verbose=os.environ.get("GPUKP_VERBOSE") == "1")
    n = (1 << 24) + 3          # 故意不是 4 的倍數，順便測 float4 版本的尾巴處理
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    ref = x + y
    for name, fn in get_impls().items():
        torch.testing.assert_close(fn(x, y), ref)
        print(f"  {name:<24} ✓")
    print("完整的效能對照請跑：python kernels/01-vector-add/bench.py")
