// 01-vector-add / CUDA C++ 版本
//
// 這個檔案只放 kernel 和 host 端的包裝函式，**不放 pybind 的綁定**。
// 綁定寫在 cuda.py 的 CPP_DECLS 裡，交給 load_inline 產生。
// 這樣分是因為 pybind11 的 template 很重，讓 nvcc 去編它容易踩到編譯器相容性問題；
// 交給 g++ 編那一小段就沒事。vLLM 也是這樣分的：
// kernel 在 csrc/*.cu，綁定集中在 csrc/torch_bindings.cpp。
//
// 讀法提示（給 Python 背景的人）：
//   * __global__ 的函式 = kernel，從 host 呼叫、在 GPU 上跑，回傳型別一定是 void
//     （要輸出東西就寫進參數給的指標）。
//   * const float* __restrict__ a
//         const  → 這塊記憶體我不會寫
//         *      → 這是一個指標（≈ 一段連續記憶體的起始位址 + 型別）
//         __restrict__ → 我保證這個指標跟其他指標不會指到同一塊記憶體
//                        （編譯器因此敢把載入結果放進暫存器重複使用、敢重排指令）
//   * <<<grid, block>>> 是 CUDA 特有的語法，只出現在 host 端呼叫 kernel 的那一行。

#include <torch/types.h>             // torch::Tensor、TORCH_CHECK
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream / getCurrentDeviceProperties
#include <c10/cuda/CUDAException.h>  // C10_CUDA_KERNEL_LAUNCH_CHECK
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

// ---------------------------------------------------------------------------
// v1: 一個 thread 處理一個元素。教科書 hello world。
// ---------------------------------------------------------------------------
__global__ void vector_add_naive_kernel(const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        float* __restrict__ out,
                                        int n) {
  // blockIdx.x  : 我是第幾個 block（0 .. gridDim.x-1）
  // blockDim.x  : 一個 block 有幾個 thread
  // threadIdx.x : 我在 block 裡是第幾個 thread
  // 三個湊起來就是「我在全域是第幾號」。這行是 CUDA 裡出現頻率最高的一行。
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // 邊界檢查。n 通常不是 blockDim 的整數倍，最後一個 block 一定有 thread 越界。
  if (idx < n) {
    out[idx] = a[idx] + b[idx];
  }
}

// ---------------------------------------------------------------------------
// v2: 一個 thread 處理四個元素，用 float4 一次搬 128 bits。
//
// 為什麼會比較快：GPU 的記憶體交易是以 32-byte sector 為單位發出的。
// 一個 thread 只讀 4 bytes 時，要湊滿一次交易需要整個 warp 的位址剛好連續；
// 改成每個 thread 讀 16 bytes，同樣一條指令就搬走 4 倍的資料，
// 需要的 load 指令數、位址計算、以及 in-flight 的記憶體請求筆數都變少。
// 這在「指令發射跟不上記憶體頻寬」的小 kernel 上有感。
// ---------------------------------------------------------------------------
__global__ void vector_add_vec4_kernel(const float4* __restrict__ a4,
                                       const float4* __restrict__ b4,
                                       float4* __restrict__ out4,
                                       int n4,          // 完整的 float4 有幾個
                                       const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       int n) {         // 原本的元素總數
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n4) {
    // float4 是 CUDA 內建的 struct { float x, y, z, w; }，
    // 而且宣告時帶了 16-byte 對齊，所以編譯器可以發 LDG.E.128 一次載入。
    const float4 va = a4[idx];
    const float4 vb = b4[idx];
    float4 vo;
    vo.x = va.x + vb.x;
    vo.y = va.y + vb.y;
    vo.z = va.z + vb.z;
    vo.w = va.w + vb.w;
    out4[idx] = vo;
  }

  // 尾巴：n 不是 4 的倍數時最多剩 3 個元素，交給前 3 個 thread 個別處理。
  const int rem = n - n4 * 4;
  if (idx < rem) {
    const int j = n4 * 4 + idx;
    out[j] = a[j] + b[j];
  }
}

// ---------------------------------------------------------------------------
// v3: float4 + grid-stride loop。
//
// 差別只有一個：block 數量不再跟 n 綁死，而是固定開「剛好塞滿 GPU」的量，
// 每個 thread 用 while 迴圈走過多筆資料。
//   好處：block 數固定 → launch 的排程成本固定，也方便做 persistent kernel。
//   壞處：多了迴圈的位址計算。
// 在 vector add 這種極度 memory bound 的題目上，兩者通常打平——
// 這正是值得你親手量一次的地方：**不是每個「優化」都會變快**。
// ---------------------------------------------------------------------------
__global__ void vector_add_vec4_gridstride_kernel(const float4* __restrict__ a4,
                                                  const float4* __restrict__ b4,
                                                  float4* __restrict__ out4,
                                                  int n4,
                                                  const float* __restrict__ a,
                                                  const float* __restrict__ b,
                                                  float* __restrict__ out,
                                                  int n) {
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n4; idx += stride) {
    const float4 va = a4[idx];
    const float4 vb = b4[idx];
    float4 vo;
    vo.x = va.x + vb.x;
    vo.y = va.y + vb.y;
    vo.z = va.z + vb.z;
    vo.w = va.w + vb.w;
    out4[idx] = vo;
  }

  const int rem = n - n4 * 4;
  const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx0 < rem) {
    const int j = n4 * 4 + idx0;
    out[j] = a[j] + b[j];
  }
}

// ---------------------------------------------------------------------------
// Host 端：檢查 + 算 grid 大小 + launch。
// 這一層在 vLLM / SGLang 裡對應 csrc/*.cu 裡那些 torch::Tensor 進、torch::Tensor 出的函式。
// ---------------------------------------------------------------------------

namespace {

void check_inputs(const torch::Tensor& a, const torch::Tensor& b) {
  // TORCH_CHECK ≈ Python 的 assert，但失敗時丟的是 Python 看得懂的例外。
  // 這些檢查看起來囉唆，但 kernel 裡讀到錯誤的記憶體是不會報錯的，只會給你錯答案。
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "輸入必須在 CUDA 裝置上");
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
              "這一題只支援 float32");
  TORCH_CHECK(a.sizes() == b.sizes(), "兩個輸入的 shape 必須一樣");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "輸入必須是 contiguous");
  TORCH_CHECK(a.numel() <= std::numeric_limits<int>::max(),
              "這一版用 int 當索引，元素數不能超過 2^31-1");
}

inline int ceil_div(int x, int y) { return (x + y - 1) / y; }

}  // namespace

torch::Tensor vector_add_naive(torch::Tensor a, torch::Tensor b, int64_t block) {
  check_inputs(a, b);
  torch::Tensor out = torch::empty_like(a);
  const int n = static_cast<int>(a.numel());
  const int threads = static_cast<int>(block);
  const int blocks = ceil_div(n, threads);

  // 一定要拿 PyTorch 當前的 stream，不要用預設 stream（0）。
  // 用錯 stream 會讓你的 kernel 跟 PyTorch 其他運算之間少了順序保證，
  // 而且 benchmark 的 cuda event 也是記在當前 stream 上的。
  vector_add_naive_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);

  // launch 是非同步的，錯誤要主動撈。這行只檢查「launch 參數對不對」，
  // kernel 執行中的錯誤要等下一次同步才會浮出來（用 compute-sanitizer 抓）。
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor vector_add_vec4(torch::Tensor a, torch::Tensor b, int64_t block) {
  check_inputs(a, b);
  torch::Tensor out = torch::empty_like(a);
  const int n = static_cast<int>(a.numel());

  const float* pa = a.data_ptr<float>();
  const float* pb = b.data_ptr<float>();
  float* po = out.data_ptr<float>();

  // float4 需要 16-byte 對齊。PyTorch 的 caching allocator 給的起始位址遠比 16 大，
  // 但如果傳進來的是某個 tensor 的 slice（非 0 起點的 view），就可能不對齊。
  TORCH_CHECK(reinterpret_cast<uintptr_t>(pa) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(pb) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(po) % 16 == 0,
              "float4 版本需要 16-byte 對齊的指標（別傳非零起點的 slice）");

  const int n4 = n / 4;
  const int threads = static_cast<int>(block);
  const int blocks = ceil_div(std::max(n4, 1), threads);

  vector_add_vec4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float4*>(pa), reinterpret_cast<const float4*>(pb),
      reinterpret_cast<float4*>(po), n4, pa, pb, po, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor vector_add_vec4_gridstride(torch::Tensor a, torch::Tensor b,
                                         int64_t block, int64_t waves) {
  check_inputs(a, b);
  torch::Tensor out = torch::empty_like(a);
  const int n = static_cast<int>(a.numel());

  const float* pa = a.data_ptr<float>();
  const float* pb = b.data_ptr<float>();
  float* po = out.data_ptr<float>();
  TORCH_CHECK(reinterpret_cast<uintptr_t>(pa) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(pb) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(po) % 16 == 0,
              "float4 版本需要 16-byte 對齊的指標");

  const int n4 = n / 4;
  const int threads = static_cast<int>(block);

  // 開「SM 數 x waves」個 block，而不是「資料量 / block 大小」個。
  int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int blocks = sm_count * static_cast<int>(waves);
  blocks = std::min(blocks, std::max(ceil_div(std::max(n4, 1), threads), 1));

  vector_add_vec4_gridstride_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float4*>(pa), reinterpret_cast<const float4*>(pb),
      reinterpret_cast<float4*>(po), n4, pa, pb, po, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// 綁定不在這裡——見 cuda.py 的 CPP_DECLS 與 FUNCTIONS。
// 那邊的宣告必須跟上面三個函式的簽章**逐字相符**，不然會是 link error
// （訊息長得像 undefined symbol: vector_add_naive(at::Tensor, at::Tensor, long)）。
