# 01 · vector add

```
out[i] = x[i] + y[i]      i = 0 .. N-1
```

這一題同時是 **harness 的驗證案例**：如果 `bench.py` 的輸出讀起來很順、
數字說得通，那 harness 就可以拿去做後面八題。

---

## 這題在練什麼（核心概念）

1. **記憶體流量才是成本。** 每個元素讀 8 bytes、寫 4 bytes、算 1 個 FLOP。
   Arithmetic intensity = `1 / 12 ≈ 0.083 FLOP/byte`。
   任何一張現代 GPU 的屋脊點都在 10 以上（A100 fp32 是 `19.5e12 / 1.555e12 ≈ 12.5`），
   所以這題**永遠是 memory bound**，離屋脊點差兩個數量級。
   → 你能做的只有「少搬資料」和「把頻寬餵滿」，優化算術完全沒用。
2. **grid / block / thread 的索引怎麼算**，以及 `n` 不是 block 大小整數倍時的邊界處理。
3. **向量化載入（float4 / 128-bit）**：同樣的資料量，用更少的 load 指令搬完。
4. **理論上限是多少、你離它多遠。** 這題的正確心態是：
   *「達到 HBM 理論頻寬的 80% 左右」就是滿分*，
   而不是「比 `torch.add` 快」——`torch.add` 本來就已經在那個位置了。

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 2** Heterogeneous data parallel computing（整章就是這題）；**Ch. 6** 的 memory coalescing 一節 |
| GPU MODE | **Lecture 1** How to profile CUDA kernels in PyTorch；**Lecture 3** Getting started with CUDA for Python Programmers |
| Triton 官方 tutorial | `01-vector-add.py` |

## 做完應該能回答的問題

> **這個 kernel 已經打到 HBM 理論頻寬的 85% 了。如果我把加法換成
> `out[i] = x[i] * y[i] + z[i]`（多讀一個 tensor、多一次乘法），
> 執行時間會變成幾倍？為什麼跟「多的那一次乘法」無關？**

（能不看程式就答出「約 4/3 倍，因為流量從 12 bytes/元素 變成 16 bytes/元素，
而 FLOP 從 1 變 2 完全不重要」，這題就過了。）

---

## 檔案

| 檔案 | 內容 |
|---|---|
| `triton.py` | Triton kernel + `VARIANTS`（不同 `BLOCK_SIZE` / `num_warps`） |
| `cuda.cu` | 三個 CUDA kernel：naive / float4 / float4+grid-stride |
| `cuda.py` | 函式宣告 + 用 `load_inline` 編譯 `cuda.cu`（pybind 綁定由它產生） |
| `bench.py` | 把上面全部拿去跟 `x + y` 對照 |

```bash
python kernels/01-vector-add/bench.py            # 預設 n = 2^24
python kernels/01-vector-add/bench.py --sweep    # 掃 2^20 ~ 2^27，看頻寬何時飽和
python kernels/01-vector-add/bench.py --md       # 印出可以貼回下面表格的 markdown
```

---

## Baseline（PyTorch）

```python
out = x + y      # torch 的 elementwise kernel 本身就是向量化 + grid-stride 的
```

這一題的 reference 難得地已經接近最佳解。把它當成「地板」不如當成「天花板」：
**你的目標是追平它，追平就代表你也打到頻寬上限了。**

## 優化紀錄

> ⚠️ 下面的表格還沒有數字——這個 repo 建立時手邊沒有 GPU，
> 我不會編造 benchmark 數字。請在你的卡上跑 `bench.py --md`，把輸出貼進來。
> 沒有對照組的數字不算數，同樣地，沒跑過的數字也不算數。

環境：`（填 GPU 型號 / driver / torch 版本 / n）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GB/s | % of peak BW | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | PyTorch `x + y` | — （對照組） | | | | 1.00x | |
| 1 | Triton bs=1024 w=4 | 教科書寫法 | | | | | |
| 2 | Triton bs=4096 w=4 | 只改 `BLOCK_SIZE` | | | | | |
| 3 | Triton bs=4096 w=8 | 只改 `num_warps` | | | | | |
| 4 | CUDA naive bs=256 | 一 thread 一元素 | | | | | |
| 5 | CUDA naive bs=512 | 只改 block 大小 | | | | | |
| 6 | CUDA vec4 bs=256 | 只改「一次搬 4 個 float」 | | | | | |
| 7 | CUDA vec4 + grid-stride | 只改 block 數量的決定方式 | | | | | |

### 每一列預期會看到什麼（跑之前先猜，跑完再對答案）

* **1 → 2 → 3**：Triton 的 `BLOCK_SIZE` 跟 `num_warps` 決定「每個 thread 拿幾個元素」
  （`BLOCK_SIZE / (num_warps * 32)`）。每 thread 拿到 4 個 fp32 以上時，
  Triton 才有機會發出 128-bit 的載入指令。差距通常在 5% 以內，除非你設得很極端。
* **4 → 5**：block 大小在這種 kernel 上幾乎不影響——資料量夠大時，
  佔用率早就飽和了。**這一列的價值是讓你看到「有些旋鈕轉了沒用」。**
* **5 → 6**：float4 通常是這題唯一有感的改動，尤其在小一點的 `n`。
* **6 → 7**：grid-stride 在這題大概率打平甚至略慢。
  它真正的價值在 persistent kernel 和「block 數要固定」的場景，不在這裡。
* **`--sweep`**：`n` 太小時（< 2^20）你會看到頻寬遠低於上限——
  那不是 kernel 爛，是 launch overhead（幾 µs）跟 kernel 本身的時間同一個量級。
  這是之後每一題都要記得的事：**小 size 的數字要另外解讀。**

## 狀態

- [x] PyTorch baseline
- [x] Triton 版
- [x] CUDA C++ 版
- [ ] 在真的 GPU 上跑過，數字填進上表
- [ ] 能回答上面那個問題
- [ ] （加分）用 `ncu --set full` 看一次，確認 `dram__bytes.sum` 跟你算的 `bytes_moved` 對得上
