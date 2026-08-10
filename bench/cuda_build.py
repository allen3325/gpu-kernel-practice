"""用 torch.utils.cpp_extension.load_inline 編譯 .cu，不碰 CMake。

為什麼是 load_inline 而不是 setup.py / CMake：
  * 在 notebook 或 REPL 裡改一行 → 重跑一個 cell → 30 秒內拿到新 kernel，
    這個迭代速度才是練習的重點。
  * 產物有 cache（ninja 會做 incremental build），沒改就不會重編。
  * 缺點是第一次編譯要等，而且錯誤訊息是一大坨 nvcc 輸出——
    verbose=True 時會全部印出來，看最上面那一條 error 就好。

慣例：`cuda.cu` 只放 kernel 和 host 包裝函式，pybind 的綁定由 `cuda.py` 提供
一份函式宣告（`cpp_source`）+ 名稱清單（`functions`），交給 load_inline 產生。
這樣 nvcc 不必去編 pybind11 的那堆 template（相容性問題的大宗），
分工也跟 vLLM 一樣：kernel 在 csrc/*.cu，綁定在 csrc/torch_bindings.cpp。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_ROOT = Path(os.environ.get("GPUKP_BUILD_DIR", REPO_ROOT / ".cache" / "cuda_ext"))

# 預設 flag。刻意「不」加 --use_fast_math：
# 它會把 expf / rsqrtf 換成低精度版本，softmax、layernorm 的 allclose 可能就掛了。
# 想試它的效果，請當成一次獨立的「單一變因」實驗自己傳進來：
#     build_cuda(..., extra_cuda_cflags=[*DEFAULT_CUDA_FLAGS, "--use_fast_math"])
DEFAULT_CUDA_FLAGS: tuple[str, ...] = (
    "-O3",
    "-lineinfo",          # 讓 ncu / compute-sanitizer 能對回原始碼行號
    "-Xptxas=-v",         # 編譯時印出每個 kernel 的 register / smem 用量（verbose=True 才看得到）
)
DEFAULT_CPP_FLAGS: tuple[str, ...] = ("-O3", "-std=c++17")


def cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def build_cuda(
    name: str,
    source: str | os.PathLike[str],
    *,
    cpp_source: str = "",
    functions: Sequence[str] | None = None,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_cflags: Sequence[str] | None = None,
    verbose: bool = False,
    fresh: bool = False,
):
    """編譯一份 CUDA 原始碼並回傳可呼叫的 module。

    參數
    ----
    name : 這個 extension 的名字。**同一個 process 內不要重複用同一個名字配不同
        原始碼**，Python 的 module cache 會讓你以為改動沒生效。這裡已經自動把
        原始碼的 hash 接在名字後面，所以改了程式碼就會編出新的 module。
    source : .cu 檔的路徑，或直接是原始碼字串。
    cpp_source : host 端函式的宣告（給 g++ 編）。搭配 functions=[...]，
        load_inline 會據此自動產生 pybind 綁定。
    functions : 要暴露給 Python 的函式名。如果你的 .cu 自己寫了 PYBIND11_MODULE，
        這裡留 None（但那樣 nvcc 就得去編 pybind11，不建議）。
    fresh : True 的話清掉這個 extension 的 build 目錄後重編（懷疑 cache 髒掉時用）。
    """
    import torch
    from torch.utils.cpp_extension import load_inline

    # source 可以是路徑，也可以是一整段原始碼字串。
    # 判準：沒有換行、而且真的存在這個檔案 -> 當成路徑。
    text = str(source)
    if isinstance(source, os.PathLike) or ("\n" not in text and Path(text).is_file()):
        code = Path(text).read_text(encoding="utf-8")
    else:
        code = text

    if not torch.cuda.is_available():
        raise RuntimeError(
            "沒有可用的 CUDA 裝置，無法編譯 / 執行 CUDA extension。"
            "（Triton 版同樣需要 GPU；這台機器上只能跑 PyTorch CPU 參考實作。）"
        )

    # hash 一起把宣告和 flag 算進去：任何一項變了就編一份新的 module，
    # 這樣在 notebook 裡改完 .cu 重跑就一定拿得到新版本。
    fingerprint = "\0".join([code, cpp_source, *(extra_cuda_cflags or DEFAULT_CUDA_FLAGS)])
    digest = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:8]
    mod_name = f"{name}_{digest}"
    build_dir = BUILD_ROOT / mod_name

    if fresh and build_dir.exists():
        import shutil

        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    return load_inline(
        name=mod_name,
        cpp_sources=[cpp_source] if cpp_source else [""],
        cuda_sources=[code],
        functions=list(functions) if functions else None,
        extra_cflags=list(extra_cflags or DEFAULT_CPP_FLAGS),
        extra_cuda_cflags=list(extra_cuda_cflags or DEFAULT_CUDA_FLAGS),
        build_directory=str(build_dir),
        verbose=verbose,
    )
