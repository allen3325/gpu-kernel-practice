"""01-vector-add 的對照跑分。

    python kernels/01-vector-add/bench.py                 # 預設 n = 2^24
    python kernels/01-vector-add/bench.py --n 26          # n = 2^26
    python kernels/01-vector-add/bench.py --sweep         # 掃過多個 n，看頻寬何時飽和
    python kernels/01-vector-add/bench.py --md            # 額外輸出可貼進 README 的 markdown
    python kernels/01-vector-add/bench.py --no-cuda       # 只跑 Triton（還沒編 CUDA 時）

沒有 GPU 的話這支會直接告訴你，不會給你一堆沒意義的數字。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402

from bench import benchmark  # noqa: E402
from bench.loader import load_local  # noqa: E402

DTYPE = torch.float32


def make_gen(n: int, dtype: torch.dtype = DTYPE):
    def gen():
        torch.manual_seed(0)
        x = torch.randn(n, device="cuda", dtype=dtype)
        y = torch.randn(n, device="cuda", dtype=dtype)
        return (x, y)

    return gen


def reference(x, y):
    """PyTorch 參考答案。這一題的 reference 本身就已經是接近最佳的實作了。"""
    return x + y


# 這一題的成本模型：每個元素讀 x、讀 y、寫 out，共 3 次 4-byte 存取，中間 1 次加法。
# 這兩個 lambda 就是 GB/s 跟 arithmetic intensity 的分子，填錯的話後面所有百分比都是假的。
def bytes_moved(ins, out):
    return 3 * ins[0].numel() * ins[0].element_size()


def flops(ins, out):
    return ins[0].numel()


def collect_impls(use_triton: bool, use_cuda: bool) -> dict:
    impls: dict = {}

    if use_triton:
        try:
            triton_impl = load_local("triton.py", caller_file=__file__)
            for label, (bs, warps) in triton_impl.VARIANTS.items():
                impls[label] = triton_impl.make_variant(bs, warps)
        except Exception as exc:
            print(f"[跳過 Triton] {type(exc).__name__}: {exc}")

    if use_cuda:
        try:
            cuda_impl = load_local("cuda.py", caller_file=__file__)
            print("編譯 cuda.cu（第一次會花點時間，之後有 cache）...")
            cuda_impl.load()
            impls.update(cuda_impl.get_impls())
        except Exception as exc:
            print(f"[跳過 CUDA] {type(exc).__name__}: {exc}")

    return impls


def run(n: int, impls: dict, iters: int, warmup: int) -> object:
    return benchmark(
        impls,
        reference=reference,
        gen_inputs=make_gen(n),
        name=f"01-vector-add  n=2^{n.bit_length() - 1} ({n:,})",
        bytes_moved=bytes_moved,
        flops=flops,
        warmup=warmup,
        iters=iters,
        tensor_core=False,   # 純 CUDA core，roofline 的算力上限要用 fp32 那條
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="元素數的 log2（預設 24 = 16.7M）")
    ap.add_argument("--sweep", action="store_true", help="掃 2^20 ~ 2^27，看頻寬何時飽和")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--md", action="store_true", help="額外印出 markdown 表格")
    ap.add_argument("--no-cuda", action="store_true", help="不編譯 cuda.cu")
    ap.add_argument("--no-triton", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print(
            "沒有可用的 CUDA 裝置。\n"
            "這一題的重點是記憶體頻寬，在 CPU 上跑沒有意義，所以這裡直接停下來。\n"
            "想確認 harness 本身還活著的話跑：python -m bench.selftest"
        )
        return 1

    impls = collect_impls(use_triton=not args.no_triton, use_cuda=not args.no_cuda)
    if not impls:
        print("一個候選實作都沒有，只剩 PyTorch 參考答案可跑。")

    sizes = [1 << k for k in range(20, 28)] if args.sweep else [1 << args.n]
    reports = [run(n, impls, args.iters, args.warmup) for n in sizes]

    if args.md:
        print("\n" + "=" * 60)
        print("以下可以直接貼進 kernels/01-vector-add/README.md：\n")
        for rep in reports:
            print(rep.to_markdown())
            print()

    return 0 if all(rep.all_correct for rep in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
