"""bench/harness.py — 這個 repo 的心臟。

一個 kernel 練習題只有兩件事要證明：
  1. 它算得對（跟 PyTorch 對答案）
  2. 它算得快，而且「快」要有分母（達到硬體理論上限的幾 %）

這支檔案就是把這兩件事變成一行呼叫：

    from bench.harness import benchmark

    def gen():
        x = torch.randn(N, device="cuda")
        y = torch.randn(N, device="cuda")
        return (x, y)                       # tuple -> 位置參數

    benchmark(
        {"triton": my_triton_add, "cuda-vec4": my_cuda_add},   # 候選實作
        reference=lambda x, y: x + y,                          # PyTorch 參考答案
        gen_inputs=gen,                                        # 輸入產生器
        name="01-vector-add",
        bytes_moved=lambda ins, out: 3 * ins[0].numel() * 4,   # 讀 x 讀 y 寫 out
        flops=lambda ins, out: ins[0].numel(),                 # 每個元素一次加法
    )

輸出會包含：正確性、中位耗時、achieved bandwidth、arithmetic intensity、
以及「佔理論頻寬的百分之幾」。

三個設計上的固執（改之前請先想清楚）：
  * **一律有對照組。** reference 是必填參數，不是選填。沒有 PyTorch 對照的
    數字在這個 repo 裡不算數。
  * **一律取中位數，不取最小值。** 最小值是你運氣最好的那一次，中位數才是
    你 kernel 的實際表現。同時印 p10~p90 讓你看出雜訊有多大。
  * **預設每次計時前沖掉 L2。** 不然重複跑小 tensor 時資料全在 L2 裡，
    你會量到一個永遠達不到的假頻寬（有時候「超過」HBM 理論值就是這樣來的）。
    要看 L2 命中的效果就自己傳 flush_l2=False，那是一個獨立的實驗。
"""

from __future__ import annotations

import functools
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch

from .device_specs import DeviceSpec, env_override, lookup_spec

__all__ = [
    "benchmark",
    "check_allclose",
    "time_fn",
    "CheckResult",
    "Measurement",
    "Report",
    "Roofline",
    "default_tol",
]

# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

_GB = 1e9  # 一律用 10^9，跟廠商 spec sheet 的 GB/s 同一套單位


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("GPUKP_COLOR") == "0":
        return False
    return sys.stdout.isatty()


class _C:
    """極簡的顏色控制碼，只用在 PASS / FAIL。"""

    def __init__(self, enabled: bool):
        self.g = "\033[32m" if enabled else ""
        self.r = "\033[31m" if enabled else ""
        self.y = "\033[33m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.b = "\033[1m" if enabled else ""
        self.x = "\033[0m" if enabled else ""


def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_tensors(item)


def _as_call(inputs: Any) -> tuple[tuple, dict]:
    """把 gen_inputs() 的回傳值正規化成 (args, kwargs)。

    tuple / list -> 位置參數；dict -> 關鍵字參數；其他 -> 單一位置參數。
    """
    if isinstance(inputs, tuple):
        return inputs, {}
    if isinstance(inputs, list):
        return tuple(inputs), {}
    if isinstance(inputs, dict):
        return (), dict(inputs)
    return (inputs,), {}


def _infer_device(inputs: Any) -> torch.device:
    for t in _iter_tensors(inputs):
        return t.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def default_tol(dtype: torch.dtype) -> tuple[float, float]:
    """依 dtype 給合理的 (rtol, atol)。

    fp16/bf16 的尾數就那麼多位，用 fp32 的容忍度去比一定失敗；反過來
    對 fp32 用寬鬆容忍度則會放過真正的 bug。所以預設值跟著 dtype 走。
    """
    if dtype in (torch.float64,):
        return 1e-10, 1e-12
    if dtype in (torch.float16,):
        return 1e-3, 1e-3
    if dtype in (torch.bfloat16,):
        return 1.6e-2, 1e-2
    if dtype in (torch.float32,):
        return 1e-5, 1e-5
    return 0.0, 0.0  # 整數型別要求完全相等


def _fmt_num(x: float | None, digits: int = 2, unit: str = "") -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:,.{digits}f}{unit}"


def _fmt_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


# ---------------------------------------------------------------------------
# 正確性檢查
# ---------------------------------------------------------------------------


@dataclass
class Mismatch:
    slot: str            # 多輸出時用來標第幾個 tensor
    index: tuple[int, ...]
    got: float
    want: float
    abs_err: float
    rel_err: float


@dataclass
class CheckResult:
    passed: bool
    n_total: int = 0
    n_mismatch: int = 0
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    max_abs_at: tuple[int, ...] | None = None
    n_nan: int = 0
    n_inf: int = 0
    samples: list[Mismatch] = field(default_factory=list)
    fatal: str | None = None      # shape 不合這種「連比都不用比」的錯
    note: str | None = None       # 不影響判定、但你應該知道的事（例如 dtype 不同）

    @property
    def mismatch_ratio(self) -> float:
        return self.n_mismatch / self.n_total if self.n_total else 0.0

    def format(self, rtol: float, atol: float, indent: str = "    ") -> str:
        if self.passed:
            return ""
        lines: list[str] = []
        if self.fatal:
            lines.append(f"{indent}{self.fatal}")
            return "\n".join(lines)
        lines.append(
            f"{indent}不符 {self.n_mismatch:,} / {self.n_total:,} 個元素 "
            f"({100 * self.mismatch_ratio:.4f}%)，rtol={rtol:g} atol={atol:g}"
        )
        lines.append(
            f"{indent}max abs err = {self.max_abs_err:.6g}"
            + (f" @ index {self.max_abs_at}" if self.max_abs_at is not None else "")
            + f"    max rel err = {self.max_rel_err:.6g}"
        )
        if self.n_nan or self.n_inf:
            lines.append(
                f"{indent}你的輸出裡有 NaN x{self.n_nan:,}、Inf x{self.n_inf:,}"
                "（通常是 mask 沒寫好或讀到未初始化的記憶體）"
            )
        if self.samples:
            lines.append(f"{indent}前 {len(self.samples)} 個不符的位置：")
            head = f"{indent}  {'index':>22}  {'candidate':>14}  {'reference':>14}  {'abs err':>11}  {'rel err':>11}"
            lines.append(head)
            for m in self.samples:
                idx = str(m.index) if not m.slot else f"{m.slot}{m.index}"
                lines.append(
                    f"{indent}  {idx:>22}  {m.got:>14.6g}  {m.want:>14.6g}"
                    f"  {m.abs_err:>11.3e}  {m.rel_err:>11.3e}"
                )
        return "\n".join(lines)


def _first_k_true(mask_flat: torch.Tensor, k: int) -> list[int]:
    """分塊掃描找出前 k 個 True 的位置。

    直接 nonzero() 在「幾乎全錯」的情況下會一次配置好幾百 MB，
    所以這裡分塊做，只要湊滿 k 個就停。
    """
    out: list[int] = []
    n = mask_flat.numel()
    chunk = 1 << 22
    for start in range(0, n, chunk):
        sub = mask_flat[start : start + chunk]
        if not bool(sub.any()):
            continue
        idx = torch.nonzero(sub, as_tuple=False).flatten()
        out.extend(start + int(i) for i in idx[: k - len(out)].tolist())
        if len(out) >= k:
            break
    return out


def _unravel(flat: int, shape: Sequence[int]) -> tuple[int, ...]:
    idx: list[int] = []
    for dim in reversed(shape):
        dim = max(int(dim), 1)
        idx.append(flat % dim)
        flat //= dim
    return tuple(reversed(idx))


def _check_pair(
    got: torch.Tensor,
    want: torch.Tensor,
    rtol: float,
    atol: float,
    max_samples: int,
    slot: str,
    acc: CheckResult,
) -> None:
    if got.shape != want.shape:
        acc.passed = False
        acc.fatal = f"shape 不合：candidate {tuple(got.shape)} vs reference {tuple(want.shape)}"
        return
    if got.device != want.device:
        got = got.to(want.device)
    if got.dtype != want.dtype:
        # 只提醒不擋：fp16 輸入、fp32 輸出是常見且合法的做法。
        # 但它也可能是「你忘了轉回去」，所以一定要講出來。
        acc.note = (acc.note or "") + (
            f"dtype 不同：candidate {got.dtype} vs reference {want.dtype}，"
            "已先轉成 reference 的 dtype 再比。"
        )
        got = got.to(want.dtype)

    # 一律升到 fp32 再比，避免 fp16 減法本身又引入誤差
    g = got.detach().float().flatten()
    w = want.detach().float().flatten()
    acc.n_total += g.numel()

    bad_mask = ~torch.isclose(g, w, rtol=rtol, atol=atol, equal_nan=True)
    n_bad = int(bad_mask.sum().item())
    if n_bad == 0:
        return

    acc.passed = False
    acc.n_mismatch += n_bad
    acc.n_nan += int(torch.isnan(g).sum().item())
    acc.n_inf += int(torch.isinf(g).sum().item())

    abs_err = (g - w).abs()
    abs_err = torch.nan_to_num(abs_err, nan=float("inf"), posinf=float("inf"))
    rel_err = abs_err / w.abs().clamp_min(1e-30)

    finite = torch.isfinite(abs_err)
    if bool(finite.any()):
        m_abs = float(abs_err[finite].max().item())
        at = int(torch.argmax(torch.where(finite, abs_err, torch.zeros_like(abs_err))).item())
    else:
        m_abs, at = float("inf"), 0
    if m_abs > acc.max_abs_err:
        acc.max_abs_err = m_abs
        acc.max_abs_at = _unravel(at, tuple(want.shape))
    finite_rel = torch.isfinite(rel_err)
    if bool(finite_rel.any()):
        acc.max_rel_err = max(acc.max_rel_err, float(rel_err[finite_rel].max().item()))

    room = max_samples - len(acc.samples)
    if room > 0:
        for flat in _first_k_true(bad_mask, room):
            acc.samples.append(
                Mismatch(
                    slot=slot,
                    index=_unravel(flat, tuple(want.shape)),
                    got=float(g[flat].item()),
                    want=float(w[flat].item()),
                    abs_err=float(abs_err[flat].item()),
                    rel_err=float(rel_err[flat].item()),
                )
            )


def check_allclose(
    got: Any,
    want: Any,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    max_samples: int = 5,
) -> CheckResult:
    """比對輸出。支援單一 tensor，或 tuple/list of tensors。"""
    ref_dtype = next((t.dtype for t in _iter_tensors(want)), torch.float32)
    if rtol is None or atol is None:
        d_rtol, d_atol = default_tol(ref_dtype)
        rtol = d_rtol if rtol is None else rtol
        atol = d_atol if atol is None else atol

    acc = CheckResult(passed=True)

    if isinstance(want, torch.Tensor):
        if not isinstance(got, torch.Tensor):
            acc.passed = False
            acc.fatal = f"reference 回傳 tensor，但 candidate 回傳 {type(got).__name__}"
            return acc
        _check_pair(got, want, rtol, atol, max_samples, "", acc)
        return acc

    if isinstance(want, (tuple, list)):
        if not isinstance(got, (tuple, list)) or len(got) != len(want):
            acc.passed = False
            n_got = len(got) if isinstance(got, (tuple, list)) else "非序列"
            acc.fatal = f"輸出數量不合：candidate {n_got} vs reference {len(want)}"
            return acc
        for i, (g, w) in enumerate(zip(got, want)):
            _check_pair(g, w, rtol, atol, max_samples, f"out[{i}]", acc)
        return acc

    acc.passed = False
    acc.fatal = f"不支援的 reference 輸出型別：{type(want).__name__}"
    return acc


# ---------------------------------------------------------------------------
# 計時
# ---------------------------------------------------------------------------


def _l2_flush_buffer(device: torch.device) -> torch.Tensor | None:
    if device.type != "cuda":
        return None
    props = torch.cuda.get_device_properties(device)
    l2 = getattr(props, "L2_cache_size", None) or getattr(props, "l2CacheSize", None) or (40 << 20)
    nbytes = min(max(int(l2) * 2, 32 << 20), 256 << 20)
    return torch.empty(nbytes // 4, dtype=torch.int32, device=device)


def time_fn(
    fn: Callable[[], Any],
    *,
    device: torch.device,
    warmup: int = 25,
    iters: int = 100,
    flush_l2: bool = True,
) -> list[float]:
    """跑 fn() 很多次，回傳每一次的耗時（毫秒）。

    CUDA 路徑用 cuda event 量測（不是 wall clock），每一輪一對 event，
    最後只同步一次，所以量到的是 GPU 上的實際 kernel 時間，
    不含 Python 端的 launch overhead 排隊效應。
    """
    if device.type == "cuda":
        flush = _l2_flush_buffer(device) if flush_l2 else None
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            if flush is not None:
                flush.zero_()          # 這一發在 event 之前，不會被計進去
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize(device)
        return [s.elapsed_time(e) for s, e in zip(starts, ends)]

    # CPU 路徑：數字沒有參考價值，只是讓 harness 本身能在沒有 GPU 的機器上跑
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


# ---------------------------------------------------------------------------
# Roofline
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=8)
def measure_copy_bandwidth(device_index: int, nbytes: int = 256 << 20) -> float:
    """實測「大塊 copy」能到多少 GB/s，當作務實的頻寬天花板。

    這是 device-to-device 的 memcpy：讀 nbytes + 寫 nbytes。
    任何 elementwise kernel 都不該比這個快，比這個慢多少就是你的改善空間。
    """
    device = torch.device("cuda", device_index)
    free = torch.cuda.mem_get_info(device)[0]
    nbytes = min(nbytes, int(free * 0.25))
    nbytes = max(nbytes, 8 << 20) // 4 * 4
    src = torch.empty(nbytes // 4, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    times = time_fn(lambda: dst.copy_(src), device=device, warmup=5, iters=30, flush_l2=True)
    median_s = statistics.median(times) / 1e3
    del src, dst
    return (2 * nbytes) / median_s / _GB


@dataclass
class Roofline:
    peak_bw_gbs: float | None
    peak_bw_source: str                    # "spec" | "measured" | "env"
    peak_tflops: float | None = None
    peak_tflops_source: str | None = None
    measured_copy_gbs: float | None = None

    @property
    def ridge_point(self) -> float | None:
        """屋脊點（FLOP/byte）。AI 低於這個值就是 memory bound，高於就是 compute bound。"""
        if not self.peak_bw_gbs or not self.peak_tflops:
            return None
        return (self.peak_tflops * 1e12) / (self.peak_bw_gbs * _GB)

    def attainable_tflops(self, ai: float | None) -> float | None:
        """給定 arithmetic intensity，roofline 允許的最高算力。"""
        if ai is None or not self.peak_bw_gbs:
            return None
        mem_bound = ai * self.peak_bw_gbs * _GB / 1e12
        if self.peak_tflops is None:
            return mem_bound
        return min(self.peak_tflops, mem_bound)


def build_roofline(device: torch.device, dtype: torch.dtype, tensor_core: bool, measure: bool) -> Roofline:
    env_bw, env_tflops = env_override()

    if device.type != "cuda":
        # 非 CUDA 裝置沒有規格表可查；但如果使用者自己給了上限就照用
        # （在 CPU 上驗證 harness 輸出格式時會走到這條）。
        if env_bw is None:
            return Roofline(peak_bw_gbs=None, peak_bw_source="unknown")
        return Roofline(
            peak_bw_gbs=env_bw,
            peak_bw_source="env",
            peak_tflops=env_tflops,
            peak_tflops_source="env" if env_tflops else None,
        )

    name = torch.cuda.get_device_name(device)
    spec: DeviceSpec | None = lookup_spec(name)

    measured = None
    if measure:
        try:
            measured = measure_copy_bandwidth(device.index or 0)
        except Exception:  # OOM 或其他狀況都不該讓 benchmark 掛掉
            measured = None

    if env_bw is not None:
        bw, src = env_bw, "env"
    elif spec is not None:
        bw, src = spec.hbm_gbs, "spec"
    else:
        bw, src = measured, "measured"

    if env_tflops is not None:
        tf, tf_src = env_tflops, "env"
    elif spec is not None:
        tf, tf_src = spec.peak_tflops_for(dtype, tensor_core), "spec"
    else:
        tf, tf_src = None, None

    return Roofline(
        peak_bw_gbs=bw,
        peak_bw_source=src,
        peak_tflops=tf,
        peak_tflops_source=tf_src,
        measured_copy_gbs=measured,
    )


# ---------------------------------------------------------------------------
# 結果容器
# ---------------------------------------------------------------------------


@dataclass
class Measurement:
    name: str
    is_reference: bool = False
    median_ms: float | None = None
    mean_ms: float | None = None
    std_ms: float | None = None
    p10_ms: float | None = None
    p90_ms: float | None = None
    min_ms: float | None = None
    gbps: float | None = None
    tflops: float | None = None
    pct_peak_bw: float | None = None
    pct_roofline: float | None = None
    speedup: float | None = None           # 相對 reference，>1 = 比較快
    check: CheckResult | None = None
    error: str | None = None

    @property
    def correct(self) -> bool | None:
        if self.error is not None:
            return False
        return None if self.check is None else self.check.passed


@dataclass
class Report:
    name: str
    device_name: str
    dtype: str
    shape_note: str
    roofline: Roofline
    measurements: list[Measurement]
    bytes_moved: int | None = None
    flops: int | None = None
    arithmetic_intensity: float | None = None
    iters: int = 0
    warmup: int = 0
    flush_l2: bool = True
    rtol: float = 0.0
    atol: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    # -- 查詢 -------------------------------------------------------------
    @property
    def all_correct(self) -> bool:
        return all(m.correct is not False for m in self.measurements)

    def get(self, name: str) -> Measurement | None:
        return next((m for m in self.measurements if m.name == name), None)

    @property
    def bound(self) -> str:
        ridge = self.roofline.ridge_point
        if ridge is None or self.arithmetic_intensity is None:
            return "unknown"
        return "memory" if self.arithmetic_intensity < ridge else "compute"

    def assert_all_correct(self) -> "Report":
        bad = [m.name for m in self.measurements if m.correct is False]
        if bad:
            raise AssertionError(f"正確性檢查失敗：{', '.join(bad)}")
        return self

    # -- 輸出 -------------------------------------------------------------
    def render(self, color: bool | None = None) -> str:
        c = _C(_supports_color() if color is None else color)
        width = 104
        rule = "─" * width

        head = f" {self.name}  ·  {self.shape_note}  ·  {self.dtype}  ·  {self.device_name}"
        lines = ["", "═" * width, c.b + head + c.x, "═" * width]

        cols = (
            f" {'impl':<20} {'median ms':>10} {'p10→p90 ms':>17} {'GB/s':>9} "
            f"{'%peak':>7} {'TFLOP/s':>9} {'%roof':>7} {'vs ref':>8}  check"
        )
        lines.append(c.dim + cols + c.x)
        lines.append(rule)

        for m in self.measurements:
            if m.error is not None:
                lines.append(f" {m.name:<20} {c.r}執行時發生例外：{m.error}{c.x}")
                continue
            spread = (
                f"{m.p10_ms:.3f}→{m.p90_ms:.3f}"
                if m.p10_ms is not None and m.p90_ms is not None
                else ""
            )
            if m.correct is None:
                mark = f"{c.dim}—（參考）{c.x}" if m.is_reference else f"{c.dim}—{c.x}"
            elif m.correct:
                mark = f"{c.g}✓ pass{c.x}"
            else:
                mark = f"{c.r}✗ FAIL{c.x}"
            label = m.name + ("  (ref)" if m.is_reference else "")
            lines.append(
                f" {label:<20} {_fmt_num(m.median_ms, 3):>10} {spread:>17} "
                f"{_fmt_num(m.gbps, 1):>9} {_fmt_pct(m.pct_peak_bw):>7} "
                f"{_fmt_num(m.tflops, 2):>9} {_fmt_pct(m.pct_roofline):>7} "
                f"{(_fmt_num(m.speedup, 2) + 'x') if m.speedup else '—':>8}  {mark}"
            )

        lines.append(rule)

        # roofline / 工作量說明
        r = self.roofline
        if self.bytes_moved is not None:
            lines.append(
                f" 資料搬運量   : {self.bytes_moved / 1e6:,.2f} MB"
                + (f"    浮點運算量 : {self.flops / 1e9:,.3f} GFLOP" if self.flops else "")
            )
        if self.arithmetic_intensity is not None:
            ridge = r.ridge_point
            tail = ""
            if ridge is not None:
                tail = (
                    f"（屋脊點 {ridge:.1f}）→ "
                    + ("memory bound：能省的只有記憶體流量" if self.bound == "memory"
                       else "compute bound：能省的只有指令數")
                )
            lines.append(
                f" Arithmetic intensity : {self.arithmetic_intensity:.4g} FLOP/byte{' ' + tail if tail else ''}"
            )
        if r.peak_bw_gbs:
            src = {"spec": "官方規格", "measured": "實測 copy", "env": "環境變數覆寫"}[r.peak_bw_source]
            peak_line = f" Roofline 上限: {r.peak_bw_gbs:,.0f} GB/s ({src})"
            if r.peak_tflops:
                peak_line += f" / {r.peak_tflops:,.1f} TFLOP/s"
            if r.measured_copy_gbs and r.peak_bw_source != "measured":
                pct = r.measured_copy_gbs / r.peak_bw_gbs
                peak_line += f"    實測大塊 copy = {r.measured_copy_gbs:,.0f} GB/s ({100 * pct:.0f}% of 規格)"
            lines.append(peak_line)
        else:
            lines.append(
                f" {c.y}Roofline 上限: 不明（非 CUDA 裝置或無法量測），只有相對數字可看{c.x}"
            )
        lines.append(
            f" 量測設定     : warmup={self.warmup} iters={self.iters} "
            f"取中位數 · L2 flush={'on' if self.flush_l2 else 'off'} · "
            f"rtol={self.rtol:g} atol={self.atol:g}"
        )

        # 提醒（不影響通過與否，但你該知道）
        for m in self.measurements:
            if m.check is not None and m.check.note:
                lines.append(f" {c.y}[提醒] {m.name}: {m.check.note}{c.x}")

        # 失敗細節
        for m in self.measurements:
            if m.check is not None and not m.check.passed:
                lines.append("")
                lines.append(f" {c.r}✗ {m.name} 與 PyTorch 參考答案不符{c.x}")
                lines.append(m.check.format(self.rtol, self.atol, indent="   "))
        lines.append("")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """輸出可以直接貼進該題 README 「優化紀錄」表格的 markdown。"""
        rows = [
            f"<!-- {self.name} · {self.shape_note} · {self.dtype} · {self.device_name} -->",
            "",
            "| 版本 | 中位耗時 (ms) | GB/s | % of peak BW | TFLOP/s | vs PyTorch | 正確 |",
            "|---|---:|---:|---:|---:|---:|:--:|",
        ]
        for m in self.measurements:
            if m.error is not None:
                rows.append(f"| {m.name} | 例外：{m.error} | | | | | ✗ |")
                continue
            ok = {True: "✓", False: "✗", None: "—"}[m.correct]
            label = m.name + (" *(PyTorch 參考)*" if m.is_reference else "")
            rows.append(
                f"| {label} | {_fmt_num(m.median_ms, 3)} | {_fmt_num(m.gbps, 1)} | "
                f"{_fmt_pct(m.pct_peak_bw)} | {_fmt_num(m.tflops, 2)} | "
                f"{(_fmt_num(m.speedup, 2) + 'x') if m.speedup else '—'} | {ok} |"
            )
        ai = "n/a" if self.arithmetic_intensity is None else f"{self.arithmetic_intensity:.4g}"
        rows += [
            "",
            f"AI = {ai} FLOP/byte（{self.bound} bound）· "
            f"peak = {_fmt_num(self.roofline.peak_bw_gbs, 0)} GB/s"
            f"（{self.roofline.peak_bw_source}）· warmup={self.warmup} iters={self.iters}",
        ]
        return "\n".join(rows)

    def print(self, color: bool | None = None) -> "Report":
        print(self.render(color=color))
        return self


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

CostFn = Callable[[tuple, Any], int | float]


def _resolve_cost(cost: int | float | CostFn | None, args: tuple, out: Any) -> float | None:
    if cost is None:
        return None
    if callable(cost):
        return float(cost(args, out))
    return float(cost)


def _infer_bytes(args: tuple, kwargs: dict, out: Any) -> int:
    """猜資料搬運量：所有不重複的輸入 tensor + 輸出 tensor 的位元組數。

    這是「每個 byte 只讀/寫一次」的樂觀假設。tiling、重複讀取、
    atomics 都不會被算進去，所以真正要看數字時請自己傳 bytes_moved。
    """
    seen: set[tuple[int, int]] = set()
    total = 0
    for t in list(_iter_tensors((args, kwargs))) + list(_iter_tensors(out)):
        key = (t.data_ptr(), t.numel())
        if key in seen:
            continue
        seen.add(key)
        total += t.numel() * t.element_size()
    return total


def _shape_note(args: tuple, kwargs: dict) -> str:
    shapes = [tuple(t.shape) for t in _iter_tensors((args, kwargs))]
    if not shapes:
        return "no tensor input"
    if len(shapes) <= 3:
        return " ".join(str(s).replace(" ", "") for s in shapes)
    return f"{str(shapes[0]).replace(' ', '')} x{len(shapes)} inputs"


def benchmark(
    candidates: Callable | Mapping[str, Callable] | Sequence[tuple[str, Callable]],
    reference: Callable,
    gen_inputs: Callable[[], Any],
    *,
    name: str = "benchmark",
    ref_name: str = "torch",
    bytes_moved: int | float | CostFn | None = None,
    flops: int | float | CostFn | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    max_samples: int = 5,
    warmup: int = 25,
    iters: int = 100,
    flush_l2: bool = True,
    tensor_core: bool = False,
    measure_peak: bool = True,
    check: bool = True,
    verbose: bool = True,
    color: bool | None = None,
) -> Report:
    """對照 PyTorch 參考實作，檢查正確性並量測效能。

    參數
    ----
    candidates : 一個 callable，或 {名稱: callable}，或 [(名稱, callable), ...]
        你的候選實作。每個都會拿到 gen_inputs() 產生的同一批輸入。
    reference : callable
        PyTorch 參考實作。必填——這個 repo 不接受沒有對照組的數字。
    gen_inputs : callable
        回傳一組輸入。tuple/list -> 位置參數，dict -> 關鍵字參數，
        單一物件 -> 單一位置參數。**每次 benchmark() 只會呼叫一次**，
        所有候選實作跟計時迴圈都吃同一份輸入（不然就不是公平比較）。
        建議在裡面 torch.manual_seed，讓每次跑的結果可以互相對照。
    bytes_moved, flops : int 或 callable(args, out) -> number
        這個 kernel「理論上最少」要搬多少 byte、要做多少次浮點運算。
        bytes_moved 省略時會用輸入+輸出的大小猜，flops 省略時就不算 AI。
        算 bandwidth 的分子是它，所以填錯數字會騙到自己。
    tensor_core : bool
        這個 kernel 走 tensor core 嗎？只影響 roofline 用哪一條算力上限。
        elementwise/reduction 一律 False，matmul/attention 才設 True。
    flush_l2 : bool
        每次計時前把 L2 沖掉。關掉的話小 tensor 會量到假的高頻寬。
    """
    if isinstance(candidates, Mapping):
        cand_list = list(candidates.items())
    elif callable(candidates):
        cand_list = [(getattr(candidates, "__name__", "candidate"), candidates)]
    else:
        cand_list = list(candidates)

    sample = gen_inputs()
    args, kwargs = _as_call(sample)
    device = _infer_device(sample)
    dtypes = [t.dtype for t in _iter_tensors(sample)]
    dtype = dtypes[0] if dtypes else torch.float32

    if rtol is None or atol is None:
        d_rtol, d_atol = default_tol(dtype)
        rtol = d_rtol if rtol is None else rtol
        atol = d_atol if atol is None else atol

    ref_out = reference(*args, **kwargs)

    n_bytes = _resolve_cost(bytes_moved, args, ref_out)
    if n_bytes is None:
        n_bytes = float(_infer_bytes(args, kwargs, ref_out))
    n_flops = _resolve_cost(flops, args, ref_out)
    ai = (n_flops / n_bytes) if (n_flops is not None and n_bytes) else None

    roofline = build_roofline(device, dtype, tensor_core, measure_peak and device.type == "cuda")
    attainable = roofline.attainable_tflops(ai)

    def _measure(label: str, fn: Callable, is_ref: bool) -> Measurement:
        m = Measurement(name=label, is_reference=is_ref)
        try:
            out = fn(*args, **kwargs)
            if check and not is_ref:
                m.check = check_allclose(
                    out, ref_out, rtol=rtol, atol=atol, max_samples=max_samples
                )
            times = time_fn(
                lambda: fn(*args, **kwargs),
                device=device,
                warmup=warmup,
                iters=iters,
                flush_l2=flush_l2,
            )
        except Exception as exc:  # 一個實作壞掉不該讓其他實作也量不到
            m.error = f"{type(exc).__name__}: {exc}"
            return m

        times.sort()
        m.median_ms = statistics.median(times)
        m.mean_ms = statistics.fmean(times)
        m.std_ms = statistics.pstdev(times) if len(times) > 1 else 0.0
        m.min_ms = times[0]
        m.p10_ms = times[max(0, int(0.10 * (len(times) - 1)))]
        m.p90_ms = times[min(len(times) - 1, int(0.90 * (len(times) - 1)))]

        secs = m.median_ms / 1e3
        if secs > 0:
            if n_bytes:
                m.gbps = n_bytes / secs / _GB
                if roofline.peak_bw_gbs:
                    m.pct_peak_bw = m.gbps / roofline.peak_bw_gbs
            if n_flops:
                m.tflops = n_flops / secs / 1e12
                if attainable:
                    m.pct_roofline = m.tflops / attainable
            if m.pct_roofline is None:
                m.pct_roofline = m.pct_peak_bw   # 沒給 flops 時，roofline 就等於頻寬那條線
        return m

    measurements = [_measure(ref_name, reference, True)]
    for label, fn in cand_list:
        measurements.append(_measure(label, fn, False))

    ref_median = measurements[0].median_ms
    for m in measurements:
        if ref_median and m.median_ms:
            m.speedup = ref_median / m.median_ms

    report = Report(
        name=name,
        device_name=(
            torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU（{device}）"
        ),
        dtype=str(dtype).replace("torch.", ""),
        shape_note=_shape_note(args, kwargs),
        roofline=roofline,
        measurements=measurements,
        bytes_moved=int(n_bytes) if n_bytes else None,
        flops=int(n_flops) if n_flops else None,
        arithmetic_intensity=ai,
        iters=iters,
        warmup=warmup,
        flush_l2=flush_l2,
        rtol=rtol,
        atol=atol,
    )
    if verbose:
        report.print(color=color)
        if device.type != "cuda":
            print(
                " [警告] 這是在 CPU 上跑的。harness 邏輯會動，但時間與頻寬數字沒有意義。\n"
            )
    return report
