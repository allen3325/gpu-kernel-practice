# CLAUDE.md

這是一本 GPU kernel 練習簿，不是函式庫。最終目標是能讀懂並修改 vLLM / SGLang 的
attention kernel，並自己刻出簡化版 paged attention。

擁有者的背景：**AI inference 工程師，Python 為主，C/C++ 看得懂但不寫。**
所以 C++ 相關的說明一律「對照 + 片段」，不要展開成語言教學。
解釋一個概念時，優先用「這對應到 Python/PyTorch 的什麼」來說。

---

## 三條不能妥協的慣例

### 1. 每次優化只改一個變因

一次 commit / 一列表格 = 一個改動。
「順手把 block size 也調了」是禁止的——那會讓你永遠不知道是哪一項有效。

如果一個改動在物理上無法拆開（例如換 layout 一定要同時改 index 計算），
在 README 裡明講「這一列改了兩件事，因為 X 和 Y 綁在一起」。

### 2. 數字沒有對照組就不算數

* 每一題都**必須**有 PyTorch reference。`bench.harness.benchmark()` 把
  `reference` 設成必填參數就是為了這件事，不要繞過它。
* 每一個效能數字旁邊都要有 (a) PyTorch 的數字，以及 (b) 佔理論頻寬/算力的百分比。
  「0.4 ms」本身不含資訊，「0.4 ms，是 PyTorch 的 1.1 倍，達到 HBM 頻寬的 82%」才有。
* **沒有實際跑過的數字，一律留白，不要填「大概」。**
  這個 repo 建立時手邊沒有 GPU，所以 `01` 的表格是空的——那是刻意的。
  Claude 在協助時**絕對不要**推測或填入 benchmark 數字。

### 3. Triton 版永遠先於 CUDA C++ 版完成

順序是：PyTorch reference → Triton → CUDA C++。

理由：Triton 版逼你先把**演算法**想清楚（tiling 怎麼切、要 load 什麼），
而且它幾乎不會有記憶體越界的 bug。等演算法對了，再用 CUDA C++ 去問
「手動控制 shared memory / 暫存器能多拿多少」。

反過來做的話，你會同時在 debug 演算法和 debug 指標。

`cuda.cu` 可以先留 TODO，但 `triton.py` 沒完成前不要開始寫 `.cu`。

---

## Repo 結構

```
bench/
  harness.py        ← 全 repo 最重要的檔案。改它之前先跑 selftest
  device_specs.py   ← GPU 理論規格表（roofline 的上限來源）
  cuda_build.py     ← load_inline 包裝，不用 CMake
  loader.py         ← 按路徑載入 kernels/NN-xxx/ 底下的模組
  selftest.py       ← python -m bench.selftest
kernels/NN-name/
  README.md         ← 核心概念 / 對照材料 / 該回答的問題 / 優化紀錄表
  triton.py         ← Triton 實作（先做）
  cuda.cu           ← CUDA C++ 實作（後做）。只放 kernel + host 函式
  cuda.py           ← 函式宣告 + 用 load_inline 編 cuda.cu
  bench.py          ← 跑對照
notes/
  cpp-for-kernel-reading.md
```

## 常用指令

```bash
python -m bench.selftest                      # harness 自我檢查（沒 GPU 也能跑）
python kernels/01-vector-add/bench.py         # 跑一題的完整對照
python kernels/01-vector-add/bench.py --md    # 印出可貼進 README 的表格
python kernels/01-vector-add/triton.py        # 只快速檢查 Triton 版正確性
python kernels/01-vector-add/cuda.py          # 只編譯 + 檢查 CUDA 版正確性
```

## 加一題新的 kernel 時

1. 先寫 `README.md` 的「核心概念 / 對照材料 / 做完應該能回答的問題」——**在寫程式之前**。
   答不出「這題要練什麼」就不要開始寫。
2. 寫 PyTorch reference（求正確與直白，不求快）。
3. 手算 `bytes_moved`（理論最少流量）跟 `flops`，寫進 `bench.py`。
   **這兩個數字錯了，後面所有百分比都是假的。** 這是最容易騙到自己的一步。
4. Triton 版 → 跑 harness → 填表。
5. CUDA C++ 版 → 跑 harness → 填表。
6. 回去回答 README 裡那個問題。答不出來就是還沒做完。

## 使用 harness 的注意事項

* `bytes_moved` / `flops` 可以是常數，也可以是 `f(args, out) -> number`。
* `tensor_core=True` 只在 kernel 真的走 tensor core 時設（matmul、attention）。
  elementwise / reduction 設 `False`，否則 `%roof` 會被一個構不到的上限稀釋。
* `flush_l2=False` 是一個**獨立的實驗**（想看 L2 命中的效果），
  不是預設值。用它量出來的頻寬不能跟其他列放進同一張表比較。
* 浮點 reduction 的順序不同會造成合理的誤差。放寬 `rtol` 之前，
  要先確認誤差量級跟「累加順序不同」相符（通常是 `sqrt(N) * eps` 的量級），
  而不是直接調到通過為止。
* 改完 `harness.py` 一定要跑 `python -m bench.selftest`。

## 兩個環境上的坑

* `kernels/NN-xxx/triton.py` 這個檔名會遮蔽真正的 `triton` 套件。
  每個 `triton.py` 開頭那幾行把自己所在目錄從 `sys.path` 移除的樣板碼**不要刪**。
* 目錄名有連字號、開頭是數字，不是合法的 Python 套件名。
  跨檔案取用請用 `bench.loader.load_local("triton.py", caller_file=__file__)`，不要 import。

## 寫作風格

* README 和註解用繁體中文，程式碼識別字用英文。
* 註解回答「為什麼」，不要複述「做了什麼」。
  `// idx = blockIdx.x * blockDim.x + threadIdx.x  // 算出全域索引` 是廢話；
  `// 一定要用 PyTorch 當前的 stream，不然順序保證會斷` 才有價值。
* 每一題的 README 都要留下「我原本以為 X，結果是 Y」這種紀錄。
  **優化紀錄裡「試了但沒變快」的列跟變快的列一樣重要**，不要刪掉它們。
