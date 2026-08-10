"""01-vector-add / Triton 版本。

    out[i] = x[i] + y[i]

整題只有一個重點：**這是純 memory bound**。每個元素讀 8 bytes（x、y 各 4）、
寫 4 bytes，中間只做 1 次加法 → arithmetic intensity = 1/12 FLOP/byte。
在任何一張現代 GPU 上這都遠低於屋脊點，所以：

    你唯一能改善的東西是「記憶體流量」和「有沒有把頻寬餵滿」，
    跟你怎麼寫那個加法完全無關。

這也是為什麼最佳解跟 `torch.add` 幾乎一樣快——PyTorch 的 elementwise kernel
本來就已經打到頻寬上限了。這題的目的不是贏過 PyTorch，是**看懂為什麼贏不了**。
"""

from __future__ import annotations

import os
import sys

# ── 樣板碼：這個檔案叫 triton.py，直接用 `python triton.py` 跑的時候，
#    sys.path[0] 會是本目錄，`import triton` 會 import 到自己。先把本目錄拿掉，
#    再把 repo 根目錄加進去（這樣 `from bench import ...` 才找得到）。
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
# ── 樣板碼結束

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# v1: 教科書寫法
# ---------------------------------------------------------------------------
@triton.jit
def vector_add_kernel(
    x_ptr,               # *fp32，指向 x 第 0 個元素
    y_ptr,
    out_ptr,
    n_elements,          # int32，總元素數
    BLOCK_SIZE: tl.constexpr,   # constexpr = 編譯期常數，會被特化成一份專屬的 kernel
):
    # Triton 的思考單位是「一整個 block 的元素」，不是「一個 thread 的元素」。
    # 這裡的 pid 是第幾個 program（≈ CUDA 的 blockIdx.x）。
    pid = tl.program_id(axis=0)

    # offsets 是一個長度 BLOCK_SIZE 的向量。Triton 會自己決定要用幾個 thread、
    # 每個 thread 拿幾個元素——那是 num_warps 跟編譯器的事，不是你的事。
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # n_elements 通常不是 BLOCK_SIZE 的整數倍，最後一個 block 會超出界線。
    # mask 讓超界的 lane 不讀不寫。忘記 mask = 讀到別人的記憶體 = 隨機的錯誤答案。
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor, *, block_size: int = 1024, num_warps: int = 4):
    assert x.is_cuda and y.is_cuda, "輸入要在 GPU 上"
    assert x.shape == y.shape, "shape 要一樣"
    assert x.is_contiguous() and y.is_contiguous(), "這版只處理 contiguous tensor"

    out = torch.empty_like(x)
    n_elements = out.numel()

    # grid 可以是 tuple，也可以是拿 meta-parameter 的 lambda。
    # cdiv = ceil division：寧可多開一個 block，也不能少算元素（多的靠 mask 擋掉）。
    grid = (triton.cdiv(n_elements, block_size),)

    vector_add_kernel[grid](
        x, y, out, n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 變體工廠：給 bench.py 做「一次只改一個變因」的掃描用
# ---------------------------------------------------------------------------
def make_variant(block_size: int, num_warps: int = 4):
    """回傳一個固定住 (BLOCK_SIZE, num_warps) 的 callable。

    這兩個旋鈕分別在調什麼：
      * BLOCK_SIZE  : 一個 program 負責幾個元素 → 影響總共要開幾個 block、
                      以及每個 thread 要處理幾個元素（thread coarsening）。
      * num_warps   : 一個 program 用幾個 warp 去消化那 BLOCK_SIZE 個元素 →
                      BLOCK_SIZE / (num_warps * 32) 就是每個 thread 拿幾個元素。
                      每個 thread 拿 4 個 fp32 時，編譯器才有機會發出 128-bit
                      的向量載入指令（等同 CUDA 版的 float4）。
    """

    def fn(x, y):
        return vector_add(x, y, block_size=block_size, num_warps=num_warps)

    fn.__name__ = f"triton_bs{block_size}_w{num_warps}"
    return fn


# 建議的掃描組合：每一列只跟上一列差一個參數
VARIANTS: dict[str, tuple[int, int]] = {
    "triton bs=1024 w=4": (1024, 4),
    "triton bs=4096 w=4": (4096, 4),     # 只改 BLOCK_SIZE：每 thread 從 8 個元素變 32 個
    "triton bs=4096 w=8": (4096, 8),     # 只改 num_warps：每 thread 回到 16 個元素
    "triton bs=8192 w=8": (8192, 8),
}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("這台機器沒有 CUDA 裝置，Triton kernel 跑不起來。")
    n = 1 << 24
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = vector_add(x, y)
    torch.testing.assert_close(out, x + y)
    print(f"OK  n={n:,}  max abs err = {(out - (x + y)).abs().max().item():.3e}")
    print("完整的效能對照請跑：python kernels/01-vector-add/bench.py")
