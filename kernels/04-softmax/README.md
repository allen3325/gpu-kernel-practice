# 04 · softmax

```
out[i, j] = exp(x[i, j] - max(x[i, :])) / sum_k exp(x[i, k] - max(x[i, :]))
```

Flash attention 的一半難度都在這裡。**這題做不好，08 就不用開始。**

---

## 這題在練什麼（核心概念）

* **數值穩定性不是可選項**：`exp(x)` 在 `x > 88` 時 fp32 就溢位了。
  減掉 row max 是必須的，而這一減就讓 softmax 從「一次掃描」變成「三次掃描」：
  找 max → 算 exp 與 sum → 除。
* **從 3-pass 到 2-pass 到 1-pass**：
  * 3-pass：最直觀，讀三次 x。
  * 2-pass（**online softmax**，Milakov & Gimelshein 2018）：
    一邊掃一邊維護 `(running_max, running_sum)`，遇到更大的 max 就把
    舊的 sum 乘上 `exp(old_max - new_max)` 修正。**這個修正項就是 flash attention 的心臟。**
  * 1-pass：row 塞得進 shared memory / 暫存器時，讀一次就做完。
* **一個 block 負責一個 row 的 mapping**，以及 row 太長（`D > 一個 block 放得下`）時怎麼辦。
* **這題還是 memory bound**：每個元素做幾次 `expf` 都好，`bytes_moved` 才是分母。
  理論下限是「讀一次 x、寫一次 out」= `2 * N * 4` bytes。
  你的 3-pass 版本會是它的兩倍，這就是 online softmax 值多少的量化答案。

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 10** Reduction（max 和 sum 都是 reduction）；**Ch. 5** 的 shared memory |
| GPU MODE | **Lecture 12** Flash Attention（前半段就是在講 online softmax）；**Lecture 14** Practitioners Guide to Triton |
| 論文 | Milakov & Gimelshein, *Online normalizer calculation for softmax*（2018，只有 3 頁，一定要讀） |
| Triton 官方 tutorial | `02-fused-softmax.py` |

## 做完應該能回答的問題

> **online softmax 在遇到新的 max 時，要把已經累積的 sum 乘上 `exp(old_max - new_max)`。
> 請寫出這個修正項的推導，並說明為什麼有了它就可以「不必先看完整個 row 就開始累加」。
> 接著：flash attention 除了修正 sum 之外，還要修正什麼？**

（最後那個追問的答案是「累積的 output 向量 O」——答得出來就可以直接跳去 08。）

---

## Baseline（PyTorch）

```python
def reference(x):
    return torch.softmax(x, dim=-1)
```

## 優化紀錄

環境：`（填）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GB/s | % of peak BW | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `torch.softmax` | —（對照組） | | | | 1.00x | |
| 1 | Triton 3-pass | 直觀版 | | | | | |
| 2 | Triton 1-pass（整 row 進暫存器） | 只改掃描次數 | | | | | |
| 3 | Triton online 2-pass（長 row） | 只改成不需整 row 放得下 | | | | | |
| 4 | CUDA C++ 版 | | | | | | |

不同 `D`（256 / 1024 / 4096 / 16384）分開記錄——這題的結論會隨 row 長度翻轉。

## 狀態

- [ ] PyTorch baseline
- [ ] 手推一次 online softmax 的修正項（寫在這個 README 裡）
- [ ] Triton 版
- [ ] CUDA C++ 版
- [ ] 能回答上面那個問題
