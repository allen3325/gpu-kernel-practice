# 02 · fused elementwise

建議題目：GEGLU / SwiGLU 的 elementwise 部分，或最單純的

```
out = x * sigmoid(x) * w + b          # SiLU + affine
```

PyTorch 寫成一行會產生 4~5 個 kernel，每個 kernel 都把整個 tensor 讀進來、寫回去。
這一題就是把它們併成一個。

---

## 這題在練什麼（核心概念）

* **Kernel fusion 為什麼有效**：融合省下來的不是計算，是**中間結果的來回搬運**。
  N 個 elementwise op 分開做要 `2N` 次全量存取，融合後只要 2 次。
  這是 memory bound 世界裡唯一真正的免費午餐。
* **手算 `bytes_moved`**：這題開始，harness 的 `bytes_moved` 不再顯而易見。
  要學會回答「這個 kernel **理論上最少**要碰多少 byte」——那才是分母的正確值。
* **`torch.compile` 是最強的對照組**：inductor 的 fusion 就是在做這件事。
  你的手寫 kernel 打不打得贏它，是很有資訊量的一個數字。
* Broadcast、非 contiguous 的 stride 處理（`w` 只有 `[D]`、`x` 是 `[B, T, D]`）。

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 2**（同 01）；**Ch. 6.1** memory coalescing |
| GPU MODE | **Lecture 8** CUDA Performance Checklist（裡面直接談 fusion 與記憶體流量）；**Lecture 1** 的 profiling 手法 |
| 其他 | `torch.compile` 產生的 Triton 程式碼（`TORCH_LOGS=output_code`）——直接讀 inductor 幫你寫的 kernel |

## 做完應該能回答的問題

> **同樣一段 `y = a * b + c`，為什麼在 PyTorch 裡拆成兩行寫會比較慢？
> 慢多少？請不要用「多一次 kernel launch」回答——用 bytes 回答。**

---

## Baseline（PyTorch）

```python
def reference(x, w, b):
    return torch.nn.functional.silu(x) * w + b
```

第二個對照組：`torch.compile(reference)`。

## 優化紀錄

環境：`（填）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GB/s | % of peak BW | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | PyTorch eager | —（對照組） | | | | 1.00x | |
| 1 | `torch.compile` | —（第二個對照組） | | | | | |
| 2 | Triton 融合版 | | | | | | |
| 3 | Triton + 向量化 | | | | | | |
| 4 | CUDA C++ 版 | | | | | | |

## 狀態

- [ ] PyTorch baseline（含 `torch.compile` 對照）
- [ ] 手算出 `bytes_moved` 的理論下限，寫在這裡：`______ bytes`
- [ ] Triton 版
- [ ] CUDA C++ 版
- [ ] 能回答上面那個問題
