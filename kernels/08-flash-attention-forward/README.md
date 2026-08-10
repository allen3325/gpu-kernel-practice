# 08 · flash attention forward

```
O = softmax(Q @ K^T / sqrt(d) + mask) @ V        # 但不准把 Q@K^T 存下來
```

04（online softmax）+ 07（tiling）的合體。到這裡為止的每一題都是為了這一題。

---

## 這題在練什麼（核心概念）

* **不 materialize `S = QK^T`**：那是一個 `[B, H, N, N]` 的 tensor，
  `N = 8192` 時光是一個 head 就要 256 MB。標準 attention 的瓶頸不是計算，
  是**把這個矩陣寫出去再讀回來**。FlashAttention 的全部價值就是省掉這趟來回。
* **外層 loop 走 KV block、內層維護 running state**：對每個 Q block，
  逐個掃過 KV block，一路維護 `(m_i, l_i, O_i)`：
  * `m_i`：目前為止看到的 row max
  * `l_i`：目前為止的 exp 和
  * `O_i`：目前為止的加權輸出**（這是比 04 多出來的東西）**
  每次遇到新的 max，`l_i` 和 `O_i` **都要**乘上 `exp(m_old - m_new)` 修正。
* **IO complexity**：標準版是 `O(N²)` 的 HBM 存取，flash 是 `O(N²d² / M)`
  （`M` 是 SRAM 大小）。這題的 `bytes_moved` 要按「理論上必要的 Q/K/V/O 流量」算，
  才能看出你到底省掉多少。
* **causal mask 的處理**：上三角的 KV block 可以整塊跳過（`if block_start > block_end: continue`），
  這在長序列時是接近 2 倍的差距。
* **FlashAttention-2 的改動**：把 loop 順序換成外層 Q、內層 KV，
  以及把除以 `l_i` 的動作延到最後才做一次。知道差別在哪就好，不一定要實作。
* **這題該用 `tensor_core=True`**：兩個 matmul 都走 tensor core（Triton 的 `tl.dot`）。

## 對照材料

| 來源 | 位置 |
|---|---|
| GPU MODE | **Lecture 12** Flash Attention（主線教材）；**Lecture 13** Ring Attention（延伸） |
| 論文 | Dao et al., *FlashAttention*（2022，重點看 Algorithm 1 和 IO 分析）；*FlashAttention-2*（2023，看 loop 順序那一節） |
| 前置 | Milakov & Gimelshein 的 online softmax（見 04） |
| Triton 官方 tutorial | `06-fused-attention.py`（是可讀的完整實作，但**先自己寫一版再看**） |
| 真實程式碼 | vLLM `csrc/attention/`、SGLang 的 `python/sglang/srt/layers/attention/` |

## 做完應該能回答的問題

> **FlashAttention 的 FLOP 數比標準 attention **多**（因為 rescale 有額外運算），
> 為什麼還是快好幾倍？請用 HBM 存取量回答。
> 接著：`d`（head dim）從 64 變成 128 時，SRAM 裝得下的 block size 怎麼變？
> 這對 IO complexity 的公式有什麼影響？**

---

## Baseline（PyTorch）

```python
def reference(q, k, v, causal=False):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
```

第二個對照組：手寫的 naive 版（真的把 `S` materialize 出來），
這樣才看得到「省掉那趟來回」值多少。**兩個對照組都要。**

## 優化紀錄

環境：`（填）`  形狀：`B=? H=? N=? d=?`  dtype：`fp16 / bf16`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | TFLOP/s | % of roofline | vs SDPA | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `F.scaled_dot_product_attention` | —（對照組） | | | | 1.00x | |
| 1 | 手寫 naive（materialize S） | —（第二個對照組） | | | | | |
| 2 | Triton flash v1 | 只改成不 materialize | | | | | |
| 3 | + 調 BLOCK_M / BLOCK_N | 一次只調一個 | | | | | |
| 4 | + causal 跳過上三角 | | | | | | |
| 5 | CUDA C++ 版 | | | | | | |

序列長度 `N = 512 / 2048 / 8192` 分開記錄——省下來的 IO 是 `O(N²)`，差距會隨 N 拉開。

## 狀態

- [ ] PyTorch baseline（SDPA + 手寫 naive 兩個）
- [ ] 先在紙上寫出 rescale 的遞推式（`m, l, O` 三個都要），再開始寫程式
- [ ] Triton 版（non-causal → causal）
- [ ] CUDA C++ 版
- [ ] 能回答上面那個問題
