# 09 · paged attention（簡化版）

最終目標。decode 階段的 attention：`Q` 只有一個 token，
`K`/`V` 是散落在各處的固定大小 block，靠一張 block table 串起來。

```
query      : [num_seqs, num_heads, head_dim]              # 每個 seq 只有 1 個 token
key_cache  : [num_blocks, num_kv_heads, block_size, head_dim]
block_table: [num_seqs, max_blocks_per_seq]               # 邏輯 block -> 實體 block
seq_lens   : [num_seqs]
```

---

## 這題在練什麼（核心概念）

* **間接定址（block table）**：這是 paged attention 唯一真正新的東西。
  一個 seq 的 KV 在實體記憶體裡**不連續**，要先查表才知道下一段在哪：
  ```
  physical = block_table[seq, logical_block]
  addr     = key_cache + physical * block_stride + ...
  ```
  這一層 indirection 讓 KV cache 不必連續配置，
  才有辦法把 GPU 記憶體的浪費從 60~80% 壓到個位數——這是 vLLM 的核心論點。
* **decode 是徹底的 memory bound**：`Q` 只有 1 個 token，
  沒有大的 matmul 可做，時間全花在「把整個 KV cache 讀一遍」。
  → arithmetic intensity 極低，`%peak BW` 就是這題唯一該看的數字。
  **這跟 08 的 prefill 是完全相反的體質，一定要在 harness 的輸出上親眼看到這件事。**
* **GQA / MQA 的 head 對應**：`num_heads` 通常是 `num_kv_heads` 的 4~8 倍，
  多個 query head 共用同一份 KV。這直接減少了要讀的 KV 流量
  （也是 GQA 被發明出來的理由）。
* **變動長度的 `seq_lens`**：每個 seq 長度不同 → 每個 block 的工作量不同
  → load imbalance。這是 batch 裡最長那條決定整體時間的典型場景。
* **partition / split-KV**（vLLM v2 kernel 的做法）：seq 很長時，
  把一個 seq 的 KV 切成幾段給不同 block 平行處理，最後再合併
  ——合併的方式就是 04 的 online softmax rescale。**又是同一招。**

## 對照材料

| 來源 | 位置 |
|---|---|
| 論文 | Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*（vLLM，2023）——重點是 §4 的 block table 設計 |
| GPU MODE | **Lecture 12** Flash Attention（前置知識）；vLLM 相關的社群場次 |
| 真實程式碼 | vLLM `csrc/attention/paged_attention_v1.cu` / `paged_attention_v2.cu`（**這就是你這整個 repo 的終點**）；SGLang 的 `RadixAttention` |
| 前置 | 本 repo 的 04（online softmax）、08（flash attention） |

## 做完應該能回答的問題

> **同樣是 attention，為什麼 prefill（08）是 compute bound、
> decode（09）是 memory bound？請用 arithmetic intensity 算給我看。
> 接著：如果我把 batch size 從 1 加到 64，decode 的 AI 會怎麼變？
> 為什麼「continuous batching」是 serving 系統的第一優化項？**

---

## Baseline（PyTorch）

```python
def reference(query, key_cache, value_cache, block_table, seq_lens, scale):
    # 用 gather 把每個 seq 的 KV 拼回連續的 [seq_len, num_kv_heads, head_dim]，
    # 再做一般的 attention。慢，但答案一定對——這正是 reference 該做的事。
    ...
```

這一題的 reference 要自己寫（PyTorch 沒有現成的 paged attention）。
**先把 reference 寫對、寫得夠慢夠直白**，它才擋得住你後面的 kernel 出錯。

## 優化紀錄

環境：`（填）`  形狀：`num_seqs=? num_heads=? num_kv_heads=? head_dim=? block_size=16 seq_len=?`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GB/s | % of peak BW | vs reference | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | PyTorch gather + SDPA | —（對照組） | | | | 1.00x | |
| 1 | Triton：一個 block 一個 (seq, head) | 直觀版 | | | | | |
| 2 | + KV 一次讀一整個 page | 只改讀取的粒度 | | | | | |
| 3 | + GQA：kv head 只讀一次 | 只改 head 對應 | | | | | |
| 4 | + split-KV / partition | 只改長序列的切法 | | | | | |
| 5 | CUDA C++ 版 | | | | | | |

`seq_len = 128 / 1024 / 8192` 和 `num_seqs = 1 / 8 / 64` 都要分開記錄。

## 狀態

- [ ] PyTorch reference（慢但一定對）
- [ ] 畫一張 block table 的示意圖放進這個 README
- [ ] Triton 版
- [ ] CUDA C++ 版
- [ ] 讀一次 vLLM 的 `paged_attention_v1.cu`，把它跟自己的版本逐段對照，
      在這裡列出「他有做但我沒做」的三件事
- [ ] 能回答上面那個問題
