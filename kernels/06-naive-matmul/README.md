# 06 · naive matmul

```
C[m, n] = sum_k A[m, k] * B[k, n]
```

**這一題的目的是「做得很慢」，而且要能解釋為什麼慢。** 07 才是要做快的。

---

## 這題在練什麼（核心概念）

* **第一次 compute bound 的候選題**：`2*M*N*K` FLOP 對上
  `(M*K + K*N + M*N) * 4` bytes。方陣時 AI ≈ `N/6`，`N = 4096` 就遠在屋脊點右邊。
  **理論上**它是 compute bound——但你的 naive 版會量出 3% 不到的算力利用率。
  這個落差就是 07 要補的。
* **為什麼 naive 版離上限這麼遠**：每個 thread 算一個 `C[m,n]`，
  就要把 A 的一整列和 B 的一整行讀進來。整體上每個元素被重複讀了 `N` 次，
  **實際流量是理論下限的 N 倍**。harness 的 `bytes_moved` 這時要小心：
  填「理論下限」看到的是 3% 的算力利用率，填「實際讀取量」看到的是接近滿載的頻寬——
  兩個數字都對，講的是不同的事。建議兩個都算，寫在下面表格裡。
* **記憶體存取模式**：`A[m, k]` 沿 k 走是連續的，`B[k, n]` 沿 k 走是跳 `N` 個元素的。
  同一個 warp 裡相鄰的 thread 存取的位址差多少，決定了要發幾次記憶體交易。
  → 把 thread 的 `(m, n)` 對應方式對調一下再量一次，這是本題最有價值的實驗。
* 2D grid / 2D block 的索引。

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 3** Multidimensional grids and data（3.3 節就是 naive matmul）；**Ch. 6.1** memory coalescing |
| GPU MODE | **Lecture 2** Recap Ch. 1–3 of the PMPP book；**Lecture 3** Getting started with CUDA for Python Programmers |
| 參考文章 | Simon Boehm, *How to Optimize a CUDA Matmul Kernel*（kernel 1 & 2） |

## 做完應該能回答的問題

> **`C[m,n]` 的 `(m, n)` 分別對應到 `threadIdx.x` 還是 `threadIdx.y`，
> 會造成幾倍的效能差距？請用「一個 warp 的 32 個 thread 同時讀哪些位址」來解釋，
> 而不是背「要 coalesced」。**

---

## Baseline（PyTorch）

```python
def reference(a, b):
    return a @ b
```

先做好心理準備：`torch.matmul` 走的是 cuBLAS / CUTLASS + tensor core，
naive 版慢個 50~100 倍是正常的。**這個倍數本身就是這題的產出。**

（`benchmark(..., tensor_core=True)` 才會用 tensor core 那條算力上限來算 `%roof`；
naive 版沒用到 tensor core，要看 CUDA core 的上限就設 `False`。兩條線都看一次。）

## 優化紀錄

環境：`（填）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GFLOP/s | % of peak（fp32 core） | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `a @ b` | —（對照組，cuBLAS） | | | | 1.00x | |
| 1 | CUDA naive（m→x） | 教科書寫法 | | | | | |
| 2 | CUDA naive（m→y） | 只改 thread 對應方式 | | | | | |
| 3 | Triton naive | | | | | | |

另外記錄：理論最少流量 `______ bytes` vs. 實際 DRAM 讀取量 `______ bytes`（用 `ncu` 的 `dram__bytes.sum` 量）。

## 狀態

- [ ] PyTorch baseline
- [ ] Triton 版
- [ ] CUDA C++ 版（兩種 thread 對應方式都要）
- [ ] 算出 naive 版的「資料重複讀取倍率」
- [ ] 能回答上面那個問題
