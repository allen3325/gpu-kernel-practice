# 05 · layernorm

```
out[i, :] = (x[i, :] - mean(x[i, :])) / sqrt(var(x[i, :]) + eps) * gamma + beta
```

結構跟 04 幾乎一樣（每個 row 做兩個 reduction），但精度的坑更多。
順手把 RMSNorm 也寫了——LLaMA 系列用的是它，而且更簡單。

---

## 這題在練什麼（核心概念）

* **兩個 reduction 一次掃完**：同時累加 `sum(x)` 和 `sum(x^2)`，
  再用 `var = E[x²] - E[x]²` 反推。快，但**數值上很危險**：
  兩個大數相減，當 `mean` 遠大於標準差時會嚴重失去有效位數。
* **Welford 演算法**：單次掃描、數值穩定的 mean/variance。
  合併兩個 partial 結果的公式要會查會用（block 內合併時需要）。
* **fp16/bf16 輸入、fp32 累加**：這是所有 production kernel 的鐵律。
  vLLM / SGLang 的 layernorm 一定是 `accumulate in float`，
  讀進來馬上 `__half2float`。你的版本如果直接用 half 累加，
  `D = 4096` 時 harness 就會抓到你。
* **`gamma` / `beta` 的重複讀取**：它們只有 `[D]` 大，每個 block 都要讀一次
  → 靠 L2 和 `__ldg` / read-only cache。這是第一次「同一份資料被讀很多次」。
* 順帶練 **RMSNorm**（不減 mean，只除 RMS），對照 LLaMA 的實作。

## 對照材料

| 來源 | 位置 |
|---|---|
| PMPP（4th ed.） | **Ch. 10** Reduction；**Ch. 5** Memory architecture and data locality |
| GPU MODE | **Lecture 14** Practitioners Guide to Triton；**Lecture 9** Reductions |
| Triton 官方 tutorial | `05-layer-norm.py`（含 backward，先看 forward 就好） |
| 真實程式碼 | vLLM `csrc/layernorm_kernels.cu`（RMSNorm，含 fp16 accumulate-in-fp32 的寫法） |

## 做完應該能回答的問題

> **為什麼 `var = E[x²] - E[x]²` 這個公式在 GPU kernel 裡很誘人，
> 卻是個已知的數值地雷？在什麼樣的輸入分布下它會炸？
> 你的 kernel 用 fp16 累加 4096 個元素，最大誤差大約會是多少量級？**

---

## Baseline（PyTorch）

```python
def reference(x, gamma, beta, eps=1e-5):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), gamma, beta, eps)
```

## 優化紀錄

環境：`（填）`

| # | 版本 | 這次只改了什麼 | 中位耗時 (ms) | GB/s | % of peak BW | vs PyTorch | 學到什麼 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `F.layer_norm` | —（對照組） | | | | 1.00x | |
| 1 | Triton 2-pass | 直觀版 | | | | | |
| 2 | Triton 1-pass（E[x²]） | 只改成單次掃描 | | | | | |
| 3 | Triton Welford | 只改 variance 的算法 | | | | | |
| 4 | CUDA C++ 版 | | | | | | |
| 5 | RMSNorm 版 | 少一個 reduction | | | | | |

fp32 和 fp16/bf16 的輸入**分開記錄**，並記下各自用的 `rtol/atol`。

## 狀態

- [ ] PyTorch baseline
- [ ] Triton 版
- [ ] CUDA C++ 版
- [ ] fp16 輸入 + fp32 累加的版本，並確認 harness 在「用 fp16 累加」時會 FAIL
- [ ] 能回答上面那個問題
