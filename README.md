# gpu-kernel-practice

一本 GPU kernel 練習簿。九題，從 vector add 到簡化版 paged attention。

**終點**：能讀懂並修改 vLLM / SGLang 的 attention kernel，並自己刻出一個
簡化版 paged attention。

**規則**：每一題都要有 PyTorch 對照組，而且同時驗證**正確性**與**效能**。
沒有對照組的數字不算數。

---

## 這個 repo 的核心：`bench/harness.py`

一行呼叫，同時做完四件事：

```python
from bench import benchmark

benchmark(
    {"triton": my_triton_kernel, "cuda": my_cuda_kernel},   # 候選實作
    reference=lambda x, y: x + y,                           # PyTorch 參考答案（必填）
    gen_inputs=lambda: (torch.randn(N, device="cuda"),
                        torch.randn(N, device="cuda")),     # 輸入產生器
    name="01-vector-add",
    bytes_moved=lambda ins, out: 3 * ins[0].numel() * 4,
    flops=lambda ins, out: ins[0].numel(),
)
```

1. **正確性**：`allclose`，失敗時印出前幾個不符的 index、你的值、正確值、絕對/相對誤差
2. **計時**：warmup → CUDA event 逐次計時 → 取中位數（附 p10~p90 看雜訊）
3. **頻寬與強度**：achieved GB/s、arithmetic intensity（FLOP/byte）
4. **Roofline**：對照該張卡的理論上限，直接告訴你「**達到理論頻寬的百分之幾**」

輸出長這樣（欄位與版面是真的，數字要在你的 GPU 上跑才有）：

```
════════════════════════════════════════════════════════════════════════════════════════
 01-vector-add  n=2^24 (16,777,216)  ·  (16777216,) (16777216,)  ·  float32  ·  <你的 GPU>
════════════════════════════════════════════════════════════════════════════════════════
 impl                  median ms        p10→p90 ms      GB/s   %peak   TFLOP/s   %roof   vs ref  check
────────────────────────────────────────────────────────────────────────────────────────
 torch  (ref)              ....       ....→....         ....   ...%      ....    ...%    1.00x  —（參考）
 triton bs=1024 w=4        ....       ....→....         ....   ...%      ....    ...%    ....x  ✓ pass
 cuda vec4 bs=256          ....       ....→....         ....   ...%      ....    ...%    ....x  ✓ pass
────────────────────────────────────────────────────────────────────────────────────────
 資料搬運量   : 201.33 MB    浮點運算量 : 0.017 GFLOP
 Arithmetic intensity : 0.08333 FLOP/byte （屋脊點 12.5）→ memory bound：能省的只有記憶體流量
 Roofline 上限: 1,555 GB/s (官方規格) / 19.5 TFLOP/s    實測大塊 copy = .... GB/s (..% of 規格)
 量測設定     : warmup=25 iters=100 取中位數 · L2 flush=on · rtol=1e-05 atol=1e-05
```

正確性失敗時：

```
 ✗ subtly-wrong 與 PyTorch 參考答案不符
   不符 3 / 65,536 個元素 (0.0046%)，rtol=1e-05 atol=1e-05
   max abs err = 0.882646 @ index (1234,)    max rel err = 1
   你的輸出裡有 NaN x1、Inf x0（通常是 mask 沒寫好或讀到未初始化的記憶體）
   前 3 個不符的位置：
                      index       candidate       reference      abs err      rel err
                       (7,)        -3.36799        -3.86799    5.000e-01    1.293e-01
                    (1234,)               0       -0.882646    8.826e-01    1.000e+00
                   (65535,)             nan        -2.08992          inf          inf
```

`report.to_markdown()` 會吐出可以直接貼進該題 README「優化紀錄」表格的 markdown。

### harness 的幾個刻意設計

| 決定 | 理由 |
|---|---|
| `reference` 是**必填**參數 | 沒有對照組的數字不算數，從 API 層級擋掉 |
| 取**中位數**不取最小值 | 最小值是運氣最好的一次；同時印 p10~p90 讓你看見雜訊 |
| 預設**每次計時前沖掉 L2** | 否則小 tensor 會量到假的高頻寬（有時甚至「超過」HBM 理論值） |
| 用 **CUDA event** 而非 wall clock | 量到的是 GPU 上的 kernel 時間，不含 Python 端排隊效應 |
| 一個實作丟例外**不會**中斷整批 | 你會同時比較 5~6 個版本，不該因為一個壞掉就全部重跑 |
| 理論峰值查不到時退回**實測 copy 頻寬** | 標成 `(measured)`，這其實是更誠實的天花板 |
| `rtol/atol` 預設**跟著 dtype 走** | fp16 用 fp32 的容忍度必然失敗，反之會放過真 bug |

## 題目

| # | 題目 | 核心概念 | 狀態 |
|---|---|---|---|
| 01 | [vector-add](kernels/01-vector-add/) | 索引、邊界、向量化載入、memory bound 的體感 | 程式完成，待在 GPU 上量測 |
| 02 | [fused-elementwise](kernels/02-fused-elementwise/) | kernel fusion 省的是流量不是計算 | 骨架 |
| 03 | [reduction](kernels/03-reduction/) | warp shuffle、control divergence | 骨架 |
| 04 | [softmax](kernels/04-softmax/) | 數值穩定、online softmax | 骨架 |
| 05 | [layernorm](kernels/05-layernorm/) | Welford、fp16 輸入 fp32 累加 | 骨架 |
| 06 | [naive-matmul](kernels/06-naive-matmul/) | 2D 索引、coalescing、資料重複讀取倍率 | 骨架 |
| 07 | [tiled-matmul](kernels/07-tiled-matmul/) | shared memory tiling、register tiling、bank conflict | 骨架 |
| 08 | [flash-attention-forward](kernels/08-flash-attention-forward/) | 不 materialize S、running (m, l, O) | 骨架 |
| 09 | [paged-attention-simplified](kernels/09-paged-attention-simplified/) | block table 間接定址、decode 的 memory bound 體質 | 骨架 |

依賴鏈：`03 → 04 → 08`（reduction → online softmax → flash attention）、
`06 → 07 → 08`（tiling）、`04 + 08 → 09`。

## 筆記

* [notes/cpp-for-kernel-reading.md](notes/cpp-for-kernel-reading.md) —
  只整理讀 kernel 需要的 C++ 子集：指標與 memory layout、struct、基本 template、
  `__restrict__`、CUDA 修飾字。對照表 + 真實 kernel 片段，不是 C++ 教學。

## 環境

```bash
pip install torch          # Triton 會跟著一起裝
# CUDA C++ 版另外需要：跟 torch 相容的 nvcc、以及 ninja（pip install ninja）
```

`.cu` 一律用 `torch.utils.cpp_extension.load_inline` 編譯，**不用 CMake**，
所以可以在 notebook 裡改一行、重跑一個 cell、立刻拿到新 kernel。

```bash
python -m bench.selftest                    # 檢查 harness 本身（沒 GPU 也能跑）
python kernels/01-vector-add/bench.py --md  # 跑第一題並輸出可貼回 README 的表格
```

慣例與工作流程見 [CLAUDE.md](CLAUDE.md)。
