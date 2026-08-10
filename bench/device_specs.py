"""GPU 規格表（roofline 的理論上限來源）。

用途：`harness.py` 需要「理論頻寬」才能算出「你達到理論值的百分之幾」。

重要提醒：
  * 這裡的數字是各家官方 spec sheet 上的**理論峰值**，不是你跑得到的值。
    實務上 memory-bound kernel 能到 75~90% 就已經很好了（HBM 的 refresh、
    ECC、access pattern 都會吃掉一些），所以看到 80% 不要以為還有一倍空間。
  * FLOP 峰值一律是 **dense（無 2:4 sparsity）** 的數字。NVIDIA 行銷素材常常
    印的是 sparsity 後的兩倍值，對照時要小心。
  * 若你的卡不在表上，harness 會自動退回「實測 copy 頻寬」當上限，
    並在輸出標成 (measured)。這其實是更誠實的天花板。
  * 想覆寫：設環境變數
        GPUKP_PEAK_BW_GBS=1555 GPUKP_PEAK_TFLOPS=19.5 python kernels/01-vector-add/bench.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceSpec:
    """單張卡的理論峰值。頻寬單位 GB/s（10^9 bytes/s），算力單位 TFLOP/s。"""

    key: str
    hbm_gbs: float
    fp32_tflops: float | None = None      # 一般 CUDA core FMA（非 tensor core）
    tf32_tflops: float | None = None      # tensor core，dense
    fp16_tflops: float | None = None      # tensor core，fp32 accumulate，dense

    def peak_tflops_for(self, dtype: torch.dtype, tensor_core: bool = False) -> float | None:
        """挑一個跟這個 kernel 的指令混合最接近的算力上限。

        elementwise / reduction / softmax 這類都是走 CUDA core，用 fp32_tflops；
        只有 matmul、attention 走 tensor core 時才該用 tf32/fp16 的數字。
        """
        if tensor_core:
            if dtype in (torch.float16, torch.bfloat16):
                return self.fp16_tflops or self.fp32_tflops
            return self.tf32_tflops or self.fp32_tflops
        return self.fp32_tflops


# 比對方式：對 torch.cuda.get_device_name() 做「不分大小寫的子字串比對」，
# 長的 key 先比（"a100-sxm4-80gb" 要贏過 "a100"）。
_SPECS: tuple[DeviceSpec, ...] = (
    # ---- Hopper / Blackwell ----
    DeviceSpec("h200", 4800, 67, 495, 990),
    DeviceSpec("h100 nvl", 3900, 60, 417, 835),
    DeviceSpec("h100 pcie", 2000, 51, 378, 756),
    DeviceSpec("h100", 3350, 67, 495, 990),          # SXM5
    DeviceSpec("b200", 8000, None, None, 2250),      # 概略值，請自行核對
    # ---- Ampere data center ----
    DeviceSpec("a100-sxm4-80gb", 2039, 19.5, 156, 312),
    DeviceSpec("a100-pcie-80gb", 1935, 19.5, 156, 312),
    DeviceSpec("a100-sxm4-40gb", 1555, 19.5, 156, 312),
    DeviceSpec("a100", 1555, 19.5, 156, 312),
    DeviceSpec("a10g", 600, 31.2, 62.5, 125),
    DeviceSpec("a30", 933, 10.3, 82, 165),
    DeviceSpec("a40", 696, 37.4, 74.8, 150),
    # ---- Ada ----
    DeviceSpec("l40s", 864, 91.6, 183, 362),
    DeviceSpec("l4", 300, 30.3, 60, 121),
    DeviceSpec("rtx 6000 ada", 960, 91.1, 182, 364),
    DeviceSpec("4090", 1008, 82.6, 82.6, 165),
    DeviceSpec("4080", 717, 48.7, 48.7, 97),
    # ---- Blackwell consumer ----
    DeviceSpec("5090", 1792, 104.8, 104.8, 209),
    # ---- Turing / Volta / 舊卡 ----
    DeviceSpec("v100-sxm2-32gb", 900, 15.7, None, 125),
    DeviceSpec("v100", 900, 15.7, None, 125),
    DeviceSpec("t4", 320, 8.1, None, 65),
    DeviceSpec("3090", 936, 35.6, 35.6, 71),
    DeviceSpec("a6000", 768, 38.7, 77.4, 155),
)


def lookup_spec(device_name: str) -> DeviceSpec | None:
    """用 torch.cuda.get_device_name() 的字串找規格；找不到回傳 None。"""
    name = device_name.lower()
    for spec in sorted(_SPECS, key=lambda s: -len(s.key)):
        if spec.key in name:
            return spec
    return None


def env_override() -> tuple[float | None, float | None]:
    """讀 GPUKP_PEAK_BW_GBS / GPUKP_PEAK_TFLOPS 兩個環境變數。"""

    def _get(key: str) -> float | None:
        raw = os.environ.get(key)
        if raw is None or raw.strip() == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    return _get("GPUKP_PEAK_BW_GBS"), _get("GPUKP_PEAK_TFLOPS")
