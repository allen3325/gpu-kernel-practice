# 讀 kernel 需要的 C++ 子集

這不是 C++ 教學。這是一張對照表，目的只有一個：
**讓你打開 vLLM 的 `csrc/attention/paged_attention_v1.cu` 不會卡在語法上。**

前提：你會 Python，看得懂 C 風格的程式碼，但不寫 C++。
目標：能讀、能改參數、能加一個 kernel 變體。不包含：自己設計 class 階層、
寫 template metaprogramming、管理生命週期。那些東西**在 kernel 檔案裡幾乎不會出現**。

一句話版本：kernel 檔案裡的 C++ 其實是 **「C + 一點 template + 幾個 CUDA 關鍵字」**。

---

## 0. 一頁速查

| 你看到 | 它的意思 | Python 類比 |
|---|---|---|
| `float* p` | 指向 float 的指標 | 一段連續 float 記憶體的起點（≈ `np.ndarray` 的 `.data` 位址） |
| `const float* p` | 我不會透過 p 寫入 | 唯讀的 view |
| `float* __restrict__ p` | 我保證沒有別的指標指到這塊 | 「這幾個陣列不會重疊」的承諾 |
| `p[i]` | `*(p + i)` | `arr[i]`，但**沒有邊界檢查** |
| `p + i` | 位址往後 `i * sizeof(float)` bytes | 指標算術是**按元素**不是按 byte |
| `struct Foo { ... };` | 一堆欄位包在一起 | `@dataclass` |
| `Foo f; f.x` | 取欄位 | `f.x` |
| `template <int N>` | 編譯期參數，會為每個 N 產生一份程式碼 | Triton 的 `tl.constexpr` |
| `__global__` | GPU kernel，從 CPU 呼叫 | — |
| `__device__` | 只能在 GPU 上呼叫的函式 | — |
| `__shared__` | block 內共用的高速記憶體 | — |
| `kernel<<<g, b, s, st>>>(...)` | 啟動 kernel | — |
| `static_cast<int>(x)` | 型別轉換 | `int(x)` |
| `reinterpret_cast<float4*>(p)` | 「把這塊記憶體當成另一種型別看」 | `arr.view(np.float32)` |
| `int64_t` / `uint32_t` | 明確位元數的整數 | Python 的 int 沒有這回事 |
| `x ? a : b` | 三元運算 | `a if x else b` |
| `#pragma unroll` | 叫編譯器展開迴圈 | — |
| `namespace foo { }` / `foo::bar` | 命名空間 | module / `foo.bar` |
| `//` `/* */` | 註解 | `#` |

---

## 1. 指標與 memory layout（**唯一真正重要的一節**）

GPU kernel 裡沒有 tensor，只有**一根指標 + 你自己算的索引**。
`x[b][h][s][d]` 這種寫法不存在，你會看到的是：

```cpp
// x 的 shape 是 [B, H, S, D]，contiguous
const float* x;
int idx = ((b * H + h) * S + s) * D + d;   // 手動 flatten
float v = x[idx];
```

這一行就是 `x.stride()` 的展開式。對照 PyTorch：

```python
x.stride()   # (H*S*D, S*D, D, 1)
```

`((b * H + h) * S + s) * D + d` 逐項展開就是
`b*(H*S*D) + h*(S*D) + s*D + d`——**跟 stride 完全一樣**。
讀 kernel 時看到一長串乘加，先把它還原成 shape，你就知道它在讀什麼了。

### 常見寫法：先把指標推到起點，再用小索引

production kernel 幾乎都這樣寫，因為比較好讀也比較少乘法：

```cpp
// 先定位到「這個 (seq, head) 的 K 從哪裡開始」
const scalar_t* k_ptr = key_cache
                      + physical_block_number * kv_block_stride
                      + kv_head_idx * kv_head_stride;
// 之後就只用小索引
float k = k_ptr[offset];
```

看到 `xxx_stride` 這種變數名就知道：**它是「跳過一整個 xxx 要走幾個元素」**。

### 指標算術是按元素、不是按 byte

```cpp
float*  p;  p + 1;   // 位址 +4 bytes
double* q;  q + 1;   // 位址 +8 bytes
char*   c;  c + 1;   // 位址 +1 byte
```

所以 `reinterpret_cast<float4*>(p) + 1` 是往前 16 bytes。這是 01 題向量化載入的基礎。

### 二維 shared memory 的宣告

```cpp
__shared__ float tile[32][33];   // 33 不是 typo：padding 用來避開 bank conflict
tile[ty][tx] = ...;              // 實際 layout 是 row-major 的一維，等同 tile[ty*33 + tx]
```

---

## 2. `const` 與 `__restrict__`

```cpp
__global__ void add(const float* __restrict__ a,
                    const float* __restrict__ b,
                    float* __restrict__ out, int n)
```

| 修飾 | 對編譯器的意義 | 對你的意義 |
|---|---|---|
| `const float*` | 不會透過這根指標寫入 | 這是輸入 |
| `float* __restrict__` | 這塊記憶體沒有別的指標會碰 | 這是輸出，而且**它跟輸入不重疊** |

`__restrict__` 不是註解，它會改變產生的機器碼：
沒有它，編譯器必須假設 `out[0] = ...` 可能改到 `a[1]`，
所以每次都得重新從記憶體載入 `a`；有了它，載入結果可以留在暫存器裡重複用。
在 memory bound 的 kernel 上這是實打實的差別。

**但它是一個「承諾」**：如果你真的傳了重疊的指標進去（例如 in-place 操作），
答案會錯，而且不會有任何警告。看到 `__restrict__` 就要順便確認呼叫端沒有 aliasing。

`const float* p` 和 `float* const p` 的差別（前者是「內容唯讀」，後者是「指標本身不能改」）——
知道有這回事就好，kernel 裡看到的幾乎都是前者。

---

## 3. struct 與內建向量型別

`struct` 就是 dataclass，沒有別的。

```cpp
struct BlockTable {
  const int* data;
  int max_blocks;
};
```

真正常見的是 CUDA 內建的向量型別：

```cpp
float4 v = ...;          // struct { float x, y, z, w; }，且保證 16-byte 對齊
v.x, v.y, v.z, v.w
```

| 型別 | 大小 | 用途 |
|---|---|---|
| `float4` / `int4` | 16 bytes | 一條指令搬 128 bits，向量化載入的標準做法 |
| `float2` / `half2` | 8 / 4 bytes | `half2` 還能一條指令算兩個 fp16 加法 |
| `__half`, `__nv_bfloat16` | 2 bytes | fp16 / bf16 純量 |
| `uint4` | 16 bytes | vLLM 常用它當「16 bytes 的無型別搬運工具」 |

vLLM 的 attention kernel 裡大量出現這種寫法：

```cpp
using K_vec = typename Vec<scalar_t, VEC_SIZE>::Type;   // 依 dtype 挑對應的向量型別
K_vec k_vec = *reinterpret_cast<const K_vec*>(k_ptr + offset);
```

看到就翻譯成：**「一次讀 VEC_SIZE 個元素」**。細節不用追。

---

## 4. template：只需要認得兩種用法

### (a) 用型別當參數 —— 「同一份程式碼支援 fp32 / fp16 / bf16」

```cpp
template <typename scalar_t>
__global__ void add_kernel(const scalar_t* a, const scalar_t* b, scalar_t* out, int n) { ... }
```

`scalar_t` 就是個佔位符。編譯時會為每個實際用到的型別各生一份。
你會在 host 端看到它被展開：

```cpp
AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
    input.scalar_type(), "add_kernel", [&] {
      add_kernel<scalar_t><<<blocks, threads>>>(...);   // scalar_t 由巨集自動填入
    });
```

這個巨集做的事：看 tensor 的 dtype，展開成 if/else，
每個分支裡 `scalar_t` 是不同的具體型別。**當成一個 switch 就好。**

### (b) 用整數當參數 —— 「編譯期常數，等同 Triton 的 constexpr」

```cpp
template <int BLOCK_SIZE, int NUM_THREADS>
__global__ void paged_attention_kernel(...) {
  constexpr int WARPS = NUM_THREADS / 32;   // 編譯期就算好
  #pragma unroll
  for (int i = 0; i < BLOCK_SIZE; ++i) { ... }   // 可以完全展開
}
```

為什麼要這樣做而不用一般參數：編譯期已知的話，迴圈可以展開、
除法可以變成位移、陣列可以放進暫存器。**這是 kernel 快慢的關鍵之一。**

呼叫端會看到這種很嚇人的東西：

```cpp
#define LAUNCH_PAGED_ATTENTION(HEAD_SIZE)                       \
  paged_attention_kernel<T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS> \
      <<<grid, block, shared_mem_size, stream>>>(__VA_ARGS__);

switch (head_size) {
  case 64:  LAUNCH_PAGED_ATTENTION(64);  break;
  case 128: LAUNCH_PAGED_ATTENTION(128); break;
  ...
}
```

翻譯：**「head_size 有幾種可能，就編幾份專屬的 kernel。」**
這也是為什麼 vLLM 編譯要這麼久。

> 你**不需要**懂的 template 功能：SFINAE、偏特化、可變參數 template、
> `std::enable_if`、concepts。真的遇到就跳過，那些是函式庫作者的事。

---

## 5. CUDA 修飾字對照表

| 關鍵字 | 意思 | 備註 |
|---|---|---|
| `__global__` | kernel：CPU 呼叫、GPU 執行 | 回傳型別**必須**是 `void` |
| `__device__` | GPU 上的一般函式 | 通常會被 inline |
| `__host__` | CPU 函式（預設，很少明寫） | 常見 `__host__ __device__` 兩邊都能用 |
| `__forceinline__` | 強制 inline | kernel 裡的小 helper 幾乎都有 |
| `__shared__` | block 內共用記憶體，~100x 快於 global | 生命週期 = 一個 block |
| `extern __shared__ char smem[];` | 大小在 launch 時才決定的 shared memory | 對應 `<<<g,b,SIZE,st>>>` 的第三個參數 |
| `__constant__` | 唯讀常數記憶體（64 KB） | 現在較少用，`__ldg` 通常就夠 |
| `__restrict__` | 見上面第 2 節 | |
| `__launch_bounds__(N)` | 告訴編譯器每個 block 最多 N 個 thread | 用來限制暫存器用量、拉高 occupancy |
| `__syncthreads()` | block 內所有 thread 等在這裡 | **必須所有 thread 都執行到**，放在 `if` 裡面是經典 bug |
| `__syncwarp()` | 只同步一個 warp | |
| `__shfl_down_sync(mask, v, d)` | warp 內拿別的 lane 的暫存器值 | reduction 的標準工具（03 題） |
| `atomicAdd(p, v)` | 原子加 | 有競爭時很慢，通常先在 block 內 reduce 完再用 |
| `__ldg(p)` | 走 read-only cache 的載入 | 新版編譯器看到 `const __restrict__` 會自動用 |
| `#pragma unroll` | 展開迴圈 | 迴圈次數要編譯期已知才有效 |

### 內建變數（不用宣告就能用）

| 變數 | 意思 |
|---|---|
| `threadIdx.x/.y/.z` | 我在 block 裡的座標 |
| `blockIdx.x/.y/.z` | 我是第幾個 block |
| `blockDim.x/.y/.z` | 一個 block 幾個 thread |
| `gridDim.x/.y/.z` | 總共幾個 block |

99% 的 kernel 開頭都是這一行的變形：

```cpp
const int idx = blockIdx.x * blockDim.x + threadIdx.x;
```

---

## 6. PyTorch C++ 端會看到的東西

| 寫法 | 意思 | Python 對應 |
|---|---|---|
| `torch::Tensor` / `at::Tensor` | 同一個東西的兩個名字 | `torch.Tensor` |
| `t.data_ptr<float>()` | 拿到底層的 `float*` | `t.data_ptr()` |
| `t.numel()`, `t.size(0)`, `t.stride(1)` | 元素數 / 某維大小 / 某維 stride | 一樣 |
| `t.scalar_type()` | dtype | `t.dtype` |
| `t.is_contiguous()` | 是否連續 | 一樣 |
| `TORCH_CHECK(cond, "訊息")` | 條件不成立就丟 Python 例外 | `assert`，但看得到訊息 |
| `torch::empty_like(t)` | 配置同 shape 的未初始化 tensor | 一樣 |
| `at::cuda::getCurrentCUDAStream()` | 拿 PyTorch 正在用的 stream | **一定要用它**，不要用預設 stream |
| `C10_CUDA_KERNEL_LAUNCH_CHECK()` | 檢查 launch 有沒有失敗 | kernel launch 是非同步的，錯誤不會自己冒出來 |
| `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` | 把 C++ 函式暴露給 Python | 本 repo 讓 `load_inline` 依 `cuda.py` 的 `CPP_DECLS` 自動產生這一段 |

---

## 7. 讀一段真的東西

下面是 vLLM 風格的 paged attention kernel 簽章（簡化過，但形狀是真的）。
逐行對照上面的表，應該每一個符號都認得：

```cpp
template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE, int NUM_THREADS>
__global__ void paged_attention_v1_kernel(
    scalar_t* __restrict__ out,             // [num_seqs, num_heads, head_size]
    const scalar_t* __restrict__ q,         // [num_seqs, num_heads, head_size]
    const scalar_t* __restrict__ k_cache,   // [num_blocks, num_kv_heads, head_size/x, block_size, x]
    const scalar_t* __restrict__ v_cache,   // [num_blocks, num_kv_heads, head_size, block_size]
    const int* __restrict__ block_tables,   // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens,       // [num_seqs]
    const float scale,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride) {

  const int seq_idx  = blockIdx.y;                       // 一個 block 負責一個 (seq, head)
  const int head_idx = blockIdx.x;
  const int seq_len  = seq_lens[seq_idx];                // 這條 seq 現在多長

  // 這條 seq 的 block table 從哪裡開始
  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;

  for (int block_idx = 0; block_idx < num_blocks_for_this_seq; ++block_idx) {
    const int physical_block_number = block_table[block_idx];        // ← 間接定址，整題的重點

    const scalar_t* k_ptr = k_cache
                          + physical_block_number * kv_block_stride  // 跳到那個實體 block
                          + kv_head_idx * kv_head_stride;            // 再跳到那個 kv head
    ...
  }
}
```

三個觀察，能講出來就代表你讀懂了：

1. **所有 tensor 都退化成指標 + stride**，shape 只活在註解裡。
   所以那些註解不是可有可無的，它們是唯一的型別資訊。
2. `block_tables` 那一層查表就是 paged attention 的全部新意，
   其他部分跟一般 attention 沒兩樣。
3. `HEAD_SIZE` / `BLOCK_SIZE` 是 template 參數不是函式參數
   → 每種組合各編一份 → 迴圈能完全展開。

---

## 8. 可以安全略過的 C++

讀 kernel 時遇到這些，跳過不會有損失：

* class 繼承、virtual、多型 —— GPU 程式碼裡基本不存在
* 智慧指標 `unique_ptr` / `shared_ptr` —— 只出現在 host 端管理資源
* move semantics、右值參考 `&&`、`std::move` —— 效能細節，不影響語意
* 例外處理 `try/catch` —— CUDA kernel 裡不能用例外
* `auto` 的推導細節 —— 當成 Python 的變數就好
* lambda 的捕獲清單 `[&]` / `[=]` —— 當成 closure，`&` 是抓參考、`=` 是抓複本
* STL 容器（`vector`、`map`）—— host 端才有，kernel 裡不能用
* `constexpr` 函式、`if constexpr` —— 知道是「編譯期做完」就夠了

---

## 9. 改 kernel 時最容易踩的三個坑

1. **忘記邊界檢查 / mask**。越界讀不會報錯，只會給你別人的資料。
   症狀：答案「大部分對」，少數位置是垃圾 → 正是 harness 會抓到的那種。
2. **`__syncthreads()` 放在分支裡**。只要有一個 thread 沒執行到就會 deadlock 或答案錯。
   規則：`__syncthreads()` 必須在所有 thread 都會走到的位置。
3. **改了 `.cu` 但跑的還是舊的**。load_inline 有 cache。
   本 repo 的 `build_cuda()` 已經把原始碼 hash 放進 module 名字來避開這件事，
   但如果你自己呼叫 `load_inline`，記得改 `name` 或設 `fresh=True`。

抓 1 和 2 的工具：

```bash
compute-sanitizer --tool memcheck  python kernels/01-vector-add/bench.py   # 越界讀寫
compute-sanitizer --tool racecheck python kernels/07-tiled-matmul/bench.py # shared memory race
```
