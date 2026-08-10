# 07 · tiled matmul

跟 06 同一個式子，但用 shared memory 把資料留住。
**這題是整個 repo 的分水嶺**：06 之前你在學怎麼把頻寬餵滿，
從這裡開始你在學怎麼**不去用**頻寬。

---

## 這題在練什麼（核心概念）

* **Shared memory tiling**：把 A、B 的一個 `TILE x TILE` 方塊搬進 shared memory，
  block 內所有 thread 共用。資料重複讀取倍率從 `N` 降到 `N / TILE`。
  這就是 flash attention 的同一個招式，只是換個對象。
* **`__syncthreads()` 放哪裡**：載入後要同步、用完要再同步一次才能覆寫。
  少一個就是 race condition，而且**通常不會每次都錯**——
  這是 harness 存在的意義：偶發的錯誤要靠反覆對答案抓。
* **Register tiling / thread coarsening**：一個 thread 算 `4x4` 或 `8x8` 個輸出，
  把 shared memory 的資料再往暫存器搬一層。這比 shared memory tiling 本身
  帶來的加速還多——因為 shared memory 的頻寬也是會被打滿的。
* **Bank conflict**：shared memory 有 32 個 bank。`tile[threadIdx.y][threadIdx.x]`
  常常是安全的，`tile[threadIdx.x][threadIdx.y]` 就 32-way conflict 了。
  修法：padding（`__shared__ float tile[TILE][TILE + 1]`）或換 layout。
* **屋脊點的實感**：這是第一題你會看到 `%roof` 從個位數爬到 50%+ 的題目。
  也是第一題該用 `tensor_core=True` 去對照真正上限的題目
  （雖然沒有 tensor core 的版本追不到，但你要知道差距在哪）。
* **Occupancy 不是越高越好**：register tiling 會吃掉大量暫存器，
  occupancy 掉下來但速度變快——這個反直覺的結果一定要親手量到一次。

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 5** Memory architecture and data locality（tiled matmul 是整章的主線）；**Ch. 6** Performance considerations（thread coarsening、bank conflict） |
| GPU MODE | **Lecture 5** Going further with CUDA for Python programmers；**Lecture 15** CUTLASS（想知道 production 版長怎樣） |
| 參考文章 | Simon Boehm, *How to Optimize a CUDA Matmul Kernel*（kernel 3 到 10，這篇本身就是一份完整的優化紀錄） |
| Triton 官方 tutorial | `03-matrix-multiplication.py` |

## 做完應該能回答的問題

> **把 `TILE` 從 16 改成 32，shared memory 用量變 4 倍、每個 SM 能同時跑的 block 數
> 大概砍半，但整體變快了。請用「資料重複讀取倍率」和「occupancy」兩個量
> 同時解釋這件事，並說明 `TILE` 繼續加大到 64 時會發生什麼。**

---

## Baseline（PyTorch）

```python
def reference(a, b):
    return a @ b
```

## 優化紀錄

環境：`（填）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GFLOP/s | % of peak | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `a @ b` | —（對照組） | | | | 1.00x | |
| 1 | 06 的 naive 版 | —（起點） | | | | | |
| 2 | CUDA tiled TILE=16 | 只加 shared memory | | | | | |
| 3 | CUDA tiled TILE=32 | 只改 TILE 大小 | | | | | |
| 4 | + register tiling 4x4 | 只改一個 thread 算幾個輸出 | | | | | |
| 5 | + bank conflict padding | 只加一個 `+1` | | | | | |
| 6 | Triton `tl.dot` | | | | | | |

每一列都記下 `ncu` 的 `sm__throughput` 和 `dram__throughput`，看瓶頸何時從記憶體換到計算。

## 狀態

- [ ] PyTorch baseline
- [ ] Triton 版
- [ ] CUDA C++ 版（tiled → register tiling 至少兩層）
- [ ] 量到一次「occupancy 下降但變快」
- [ ] 能回答上面那個問題
