# 03 · reduction

```
out = sum(x)          # 先做整個 tensor 的 sum，再做 row-wise sum
```

第一題「thread 之間必須溝通」的 kernel。前兩題每個 thread 各做各的，
從這題開始你要處理**同步**。

---

## 這題在練什麼（核心概念）

* **Tree reduction**：`O(N)` 的工作量、`O(log N)` 的深度。
* **Control divergence**：同一個 warp 裡的 32 個 thread 共用一個 program counter。
  `if (tid % 2 == 0)` 這種寫法會讓半個 warp 空轉，而且是**每一輪都空轉**。
  把它改成 `if (tid < s)` —— 一模一樣的工作量，但活著的 thread 集中在前面的 warp。
  這是整個 repo 裡「換個寫法就快一倍」最明顯的一次，務必親手量。
* **Warp shuffle**（`__shfl_down_sync`）：warp 內的 32 個 thread 可以直接交換暫存器，
  不必經過 shared memory，也不必 `__syncthreads()`。
  最後 5 輪（32 → 1）用 shuffle 做完是標準寫法。
  → Triton 對應的是 `tl.sum` 自動生成的東西，值得對照著讀 PTX。
* **Shared memory bank conflict**：32 個 bank，stride 是 32 的存取會全撞在一起。
* **兩段式 vs. 單段式**：block 之間怎麼合併？`atomicAdd` 一發搞定，
  還是先寫成 `[num_blocks]` 的中間結果再跑第二個 kernel？兩種都寫，量給自己看。
* **浮點加法不符合結合律**：不同的 reduce 順序會給出不同的答案。
  這題會第一次遇到 harness 的 `allclose` 因為「都對但順序不同」而失敗——
  這時該調的是 `rtol`，不是你的 kernel。**但要先確認真的是這個原因。**

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 10** Reduction（整章）；**Ch. 4** Compute architecture and scheduling（warp / divergence 的機制） |
| GPU MODE | **Lecture 9** Reductions；**Lecture 8** CUDA Performance Checklist |
| 經典投影片 | Mark Harris, *Optimizing Parallel Reduction in CUDA*（7 個版本一路優化，這題基本上是它的重寫） |

## 做完應該能回答的問題

> **`if (tid % 2 == 0)` 和 `if (tid < s)` 做的工作量完全一樣，
> 為什麼後者快將近一倍？請用「warp 內共用 program counter」來解釋，
> 並說明在什麼情況下前者其實不會比較慢。**

---

## Baseline（PyTorch）

```python
def reference(x):
    return x.sum()          # 以及 x.sum(dim=-1)
```

注意 `x.sum()` 內部會用 fp32 累加；你的 kernel 如果用 fp16 累加，
在 N 大的時候會**正確地**跟 reference 對不上——那是精度問題，不是 bug。

## 優化紀錄

環境：`（填）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GB/s | % of peak BW | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | PyTorch `x.sum()` | —（對照組） | | | | 1.00x | |
| 1 | CUDA naive（`tid % 2`） | 教科書最爛版 | | | | | |
| 2 | CUDA 連續 thread（`tid < s`） | 只改索引方式 | | | | | |
| 3 | CUDA + warp shuffle | 只改最後 32 個元素的合併方式 | | | | | |
| 4 | CUDA + 每 thread 多筆 | 只改一個 thread 負責幾個元素 | | | | | |
| 5 | Triton `tl.sum` | | | | | | |

## 狀態

- [ ] PyTorch baseline
- [ ] Triton 版
- [ ] CUDA C++ 版（至少要有 naive → 連續 thread → shuffle 三個版本的數字）
- [ ] 用 `ncu` 確認 divergence 那一版真的有 branch efficiency 的差別
- [ ] 能回答上面那個問題
