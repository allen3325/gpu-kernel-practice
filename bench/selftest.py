"""harness 自己的煙霧測試：`python -m bench.selftest`

沒有 GPU 也能跑（時間數字沒意義，但邏輯、格式、失敗訊息都會走一遍）。
每次改 harness.py 之後跑一下，確認：
  * 正確的實作被判為 pass
  * 錯誤的實作被判為 FAIL，而且有印出前幾個不符的 index 與數值
  * 例外不會讓整批量測掛掉
"""

from __future__ import annotations

import os
import sys

import torch

from .harness import benchmark, check_allclose

N = 1 << 16


def _gen():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return (torch.randn(N, device=dev), torch.randn(N, device=dev))


def _reference(x, y):
    return x + y


def _good(x, y):
    return torch.add(x, y)


def _subtly_wrong(x, y):
    """只有 3 個元素算錯——這正是最難抓、最需要 harness 幫忙的那種 bug。"""
    out = x + y
    out[7] += 0.5
    out[1234] = 0.0
    out[N - 1] = float("nan")
    return out


def _wrong_shape(x, y):
    return (x + y)[:-1]


def _explodes(x, y):
    raise RuntimeError("故意炸掉，測試 harness 不會被單一實作拖垮")


def main() -> int:
    print("\n### 1) 全部正確的情況 ─ 應該三個都 ✓")
    ok = benchmark(
        {
            "same-op": _good,
            "also-fine": lambda x, y: torch.add(x, y),
            # 值一樣但 dtype 不同：應該 pass，但要印出提醒
            "dtype-differs": lambda x, y: (x + y).double(),
        },
        reference=_reference,
        gen_inputs=_gen,
        name="selftest / happy path",
        bytes_moved=lambda ins, out: 3 * ins[0].numel() * ins[0].element_size(),
        flops=lambda ins, out: ins[0].numel(),
        warmup=3,
        iters=15,
    )

    print("### 2) 錯誤的情況 ─ 應該印出不符的 index、數值、NaN 提醒，以及例外")
    bad = benchmark(
        {"subtly-wrong": _subtly_wrong, "wrong-shape": _wrong_shape, "explodes": _explodes},
        reference=_reference,
        gen_inputs=_gen,
        name="selftest / failure reporting",
        bytes_moved=lambda ins, out: 3 * ins[0].numel() * ins[0].element_size(),
        warmup=3,
        iters=15,
    )

    print("### 3) roofline 欄位（用環境變數假裝有一張 1555 GB/s + 19.5 TFLOP/s 的卡）")
    os.environ["GPUKP_PEAK_BW_GBS"] = "1555"
    os.environ["GPUKP_PEAK_TFLOPS"] = "19.5"
    try:
        roof = benchmark(
            {"same-op": _good},
            reference=_reference,
            gen_inputs=_gen,
            name="selftest / roofline formatting",
            bytes_moved=lambda ins, out: 3 * ins[0].numel() * ins[0].element_size(),
            flops=lambda ins, out: ins[0].numel(),
            warmup=3,
            iters=15,
        )
    finally:
        os.environ.pop("GPUKP_PEAK_BW_GBS", None)
        os.environ.pop("GPUKP_PEAK_TFLOPS", None)

    print("### 4) to_markdown() 的輸出（可以直接貼進 README）")
    print(ok.to_markdown())
    print()

    problems: list[str] = []
    if not ok.all_correct:
        problems.append("happy path 竟然有實作被判定為錯")
    if bad.get("subtly-wrong") is None or bad.get("subtly-wrong").correct is not False:
        problems.append("subtly-wrong 沒有被抓出來")
    if not bad.get("subtly-wrong").check.samples:
        problems.append("沒有列出不符的樣本")
    if bad.get("wrong-shape").correct is not False:
        problems.append("shape 不合沒有被擋下")
    if bad.get("explodes").error is None:
        problems.append("例外沒有被記錄")
    if ok.get("same-op").gbps is None:
        problems.append("沒有算出 GB/s")
    if ok.arithmetic_intensity is None:
        problems.append("沒有算出 arithmetic intensity")
    if roof.get("same-op").pct_peak_bw is None:
        problems.append("有 roofline 上限時卻沒算出 % of peak BW")
    if roof.bound != "memory":
        problems.append(f"AI=1/12 應該被判為 memory bound，卻判成 {roof.bound}")

    if problems:
        print("harness selftest 失敗：")
        for p in problems:
            print("  -", p)
        return 1
    print("harness selftest 通過 ✓（若在 CPU 上跑，時間欄位不具參考價值）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
