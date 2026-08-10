"""從檔案路徑載入 module。

為什麼需要這個？因為 `kernels/01-vector-add/` 這種目錄名不是合法的 Python
識別字（開頭是數字、中間有連字號），沒辦法用 `import kernels.01-vector-add.triton`。
所以每題的 bench.py 用這個 helper 直接按路徑載入隔壁的 triton.py / cuda.py。

順帶一提，`triton.py` 這個檔名會遮蔽真正的 triton 套件——如果你直接
`python kernels/01-vector-add/triton.py`，sys.path[0] 就是那個目錄，
`import triton` 會 import 到它自己。每個 triton.py 開頭都有幾行把自己
所在的目錄從 sys.path 拿掉的樣板碼在處理這件事，不要刪掉它。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def load_local(filename: str, *, caller_file: str | None = None, alias: str | None = None) -> ModuleType:
    """載入呼叫者同目錄下的某個 .py。

        triton_impl = load_local("triton.py", caller_file=__file__)
        triton_impl.vector_add(x, y)
    """
    here = Path(caller_file).resolve().parent if caller_file else Path.cwd()
    path = (here / filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")

    # module 名字刻意不用 "triton"，避免撞到真的 triton 套件
    name = alias or f"_gpukp_{here.name.replace('-', '_')}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"無法從 {path} 建立 module spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent
