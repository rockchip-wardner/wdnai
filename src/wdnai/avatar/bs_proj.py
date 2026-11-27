"""AdaIN 调制投影（``bs_proj``）—— ``net_decode.pt`` 的 numpy 等价实现。

原实现
======

``net_decode.pt`` 里的 ``bs_proj`` 子模块把 32 维嘴型参数映射成 decoder
的 AdaIN 调制信号。结构极简：

.. code-block:: text

    c (…, 32) → Linear(32 → 256) → SiLU → Linear(256 → 256) → (…, 256)

（中间那个 ``SiLU`` 是 ``bs_proj.1``，两个 ``Linear`` 分别是 ``bs_proj.0``
和 ``bs_proj.2``。）

本实现
======

同样的算子用 numpy 写，**不依赖 torch**：两次 BLAS 矩阵乘 + 一次 SiLU。

``bs_proj`` 的权重只占 ``net_decode.pt`` 的 1 MB 里的 300 KB，decoder 本体
早已转成 RKNN 跑在 NPU 上 —— 所以这个投影是**唯一**还需要 torch 的部分，
把它 numpy 化之后，数字人运行时就不再需要 torch 了。

精度
====

BLAS 矩阵乘与 PyTorch 的 ``linear`` 走同一套路径（都是 GEMM），累加顺序
一致时结果可以逐位相同；实测最大绝对差 < 1e-5（float32 量级）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np


def _silu(x: np.ndarray) -> np.ndarray:
    """``torch.nn.SiLU`` 的等价写法：``x * sigmoid(x)``。"""
    return x / (1.0 + np.exp(-x))


class BsProj:
    """AdaIN 调制投影 —— ``net_decode.pt`` 的 ``bs_proj`` 等价实现。

    用法::

        proj = BsProj.from_npz(avatar_dir / "bs_proj.npz")
        param256 = proj(np.zeros((1, 32), dtype=np.float32))   # -> (1, 256)
    """

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self._w = weights

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_npz(cls, path: Any) -> "BsProj":
        """从 ``.npz`` 载入权重。

        ``.npz`` 由 ``tools/export_avatar_weights.py`` 从原始
        ``net_decode.pt`` 的 ``bs_proj`` 子模块导出。
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                "AdaIN 投影权重缺失: {}（形象素材不完整 —— 缺 bs_proj.npz）".format(p)
            )
        with np.load(str(p)) as data:
            weights = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        return cls(weights)

    # ------------------------------------------------------------------ #
    # 前向
    # ------------------------------------------------------------------ #
    def __call__(self, c: np.ndarray) -> np.ndarray:
        """``(…, 32)`` 嘴型参数 → ``(…, 256)`` AdaIN 调制信号。"""
        w = self._w
        x = np.asarray(c, dtype=np.float32)
        if x.shape[-1] != 32:
            raise ValueError(
                "bs_proj 期望最后一维是 32（嘴型参数维度），实际是 {}".format(x.shape[-1])
            )
        # Linear(32 → 256)：torch.linear(c, W, b) = c @ W.T + b
        x = x @ w["w0"].T + w["b0"]
        x = _silu(x)
        # Linear(256 → 256)
        return x @ w["w2"].T + w["b2"]


__all__ = ["BsProj"]
