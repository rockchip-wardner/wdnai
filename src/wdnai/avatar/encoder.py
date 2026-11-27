"""参考帧编码器 —— ``net_encode.pt`` 的 numpy / OpenCV 等价实现。

原实现
======

形象素材里的 ``net_encode.pt`` 是一个 TorchScript 小卷积网（46 KB）：把
150 张同源参考帧编码成 4 级特征金字塔，喂给 decoder 当 skip 输入。结构是
3 个下采样块，每块：

.. code-block:: text

    dw = conv2d(x, W[Co,1,3,3], b[Co], stride=2, pad=1, groups=Co)   # 深度可分离
    h  = leaky_relu(dw, 0.1)
    p  = conv2d(h, W[Co2,Co,1,1], bias=None, stride=1, pad=0)       # 逐点
    n  = batchnorm_eval(p, gamma, beta, running_mean, running_var)   # eval 模式
    out = leaky_relu(n, 0.1)

块内 ``dw_dbb.nonlinear()`` 虽然在 TorchScript 里被调用，但返回值被丢弃
（``forward`` 返回的是 ``dbb_reparam(x)``），所以**不是**算子的一部分。

本实现
======

同样的算子，用 numpy + OpenCV 重写，**不依赖 torch**：

* 深度卷积 → ``cv2.filter2D``（相关运算，与 PyTorch 的 conv2d 同约定）
  + ``[::2, ::2]`` 抽样。边界用 ``BORDER_CONSTANT`` 补零 —— PyTorch 的
  conv2d 零填充就是这个语义，而 ``cv2.filter2D`` 的默认
  ``BORDER_REFLECT_101`` 是**错的**。
* 逐点卷积 → 一次 BLAS 矩阵乘（把 HW 折成行）。
* BatchNorm → eval 模式公式，``eps`` 与 PyTorch 默认值一致（1e-5）。
* LeakyReLU → ``np.where(x > 0, x, slope * x)``。

精度
====

卷积的累加顺序与 PyTorch 内部实现不同，结果**不会逐位相同**，但误差在
float32 舍入量级（相对 ~1e-6）。这些特征只作为 decoder 的 skip 输入，
而 decoder 本身已经是 w8a8 量化模型 —— 误差远在噪声以下。

等效性在 119 构建机上实测过（torch vs numpy，150 张真实参考帧）：
最大绝对差 < 1e-4，各层余弦相似度 > 0.999999。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

#: BatchNorm eval 模式的 eps —— 与 ``torch.nn.BatchNorm2d`` 默认值一致。
#: TorchScript 里读不到这个属性（模块被序列化后不暴露），按默认值取，
#: 并在 119 上用真实数据反查确认过（见模块 docstring 的「精度」一节）。
BN_EPS = 1e-5

#: LeakyReLU 的负半轴斜率。
LEAKY_SLOPE = 0.1


def _leaky_relu(x: np.ndarray, slope: float = LEAKY_SLOPE) -> np.ndarray:
    """``torch.nn.LeakyReLU`` 的等价写法。

    ``np.where`` 会把两个分支都算出来（多一次乘法），但对 384² 的 float32
    张量来说这点开销可以忽略；而 ``np.maximum(x, slope*x)`` 在 ``x`` 为负时
    取 ``slope*x``、为正时取 ``x``，与 PyTorch 语义一致且更快 ——
    负值时 ``slope*x > x``，正值时 ``slope*x < x``，所以
    ``maximum(x, slope*x)`` 正好是 PyTorch 的结果。
    """
    return np.maximum(x, slope * x)


class RefFrameEncoder:
    """参考帧编码器 —— ``net_encode.pt`` 的等价实现。

    用法::

        enc = RefFrameEncoder.from_npz(avatar_dir / "net_encode.npz")
        pyramid = enc.encode(rgb_uint8)     # -> [x, b0, b1, b2]
    """

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self._w = weights

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_npz(cls, path: Any) -> "RefFrameEncoder":
        """从 ``.npz`` 载入权重。

        ``.npz`` 由 ``tools/export_avatar_weights.py`` 从原始
        ``net_encode.pt`` 导出 —— 键名见该脚本的 ``_export_encoder``。
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                "参考帧编码器权重缺失: {}（形象素材不完整 —— 缺 net_encode.npz）".format(p)
            )
        with np.load(str(p)) as data:
            weights = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        return cls(weights)

    # ------------------------------------------------------------------ #
    # 前向
    # ------------------------------------------------------------------ #
    def encode(self, rgb_u8: np.ndarray) -> List[np.ndarray]:
        """一张参考帧 → 4 级特征金字塔。

        参数
        ----
        rgb_u8:
            ``(S, S, 3)`` uint8，**RGB** 顺序，**已经 resize 到目标边长 S**
            （S = decoder 档位 256 / 384 / 512）。调用方负责 BGR→RGB 与
            resize —— 渲染器本来就要拿到 resize 后的图（照片色彩校正的
            增益图要用它），resize 一次就够。

        返回
        ----
        list of 4 个 ``(1, H, W, C)`` float32（**NHWC**，带 batch 维）：

        ==============  =======  =======
        层级            尺寸     通道
        ==============  =======  =======
        ``[0]`` 输入     1×S×S   3
        ``[1]`` block0   1×S/2×S/2  16
        ``[2]`` block1   1×S/4×S/4  32
        ``[3]`` block2   1×S/8×S/8  64
        ==============  =======  =======

        NHWC（而不是 NCHW）是**消费方定的**：decoder 的 RKNN 输入封装按
        NHWC 收，再自己 transpose 成 NCHW 喂 NPU（见 ``decoder_npu.py``）。
        """
        x = self._preprocess(rgb_u8)
        levels = [x]
        h = x
        for blk in range(3):
            h = self._block(h, blk)
            levels.append(h)
        # CHW → NHWC（带 batch 维），与原实现 ``t.permute(0, 2, 3, 1)`` 一致
        return [np.ascontiguousarray(
            t.transpose(1, 2, 0)[None, ...]) for t in levels]

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _preprocess(self, rgb_u8: np.ndarray) -> np.ndarray:
        """uint8 RGB → float32 CHW，归一化到 [-1, 1]。

        与原实现逐字一致：除 255、减 0.5、除 0.5。
        """
        img = np.ascontiguousarray(rgb_u8)
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        # HWC → CHW（float32）
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def _block(self, x: np.ndarray, idx: int) -> np.ndarray:
        """一个下采样块：dw → leaky → pw → BN → leaky。"""
        w = self._w
        dw_w = w["b{}_dw_w".format(idx)]        # (Co, 1, 3, 3)
        dw_b = w["b{}_dw_b".format(idx)]        # (Co,)
        pw_w = w["b{}_pw_w".format(idx)]        # (Co2, Co, 1, 1)
        bn_g = w["b{}_bn_g".format(idx)]        # (Co2,)
        bn_b = w["b{}_bn_b".format(idx)]        # (Co2,)
        bn_m = w["b{}_bn_m".format(idx)]        # (Co2,)
        bn_v = w["b{}_bn_v".format(idx)]        # (Co2,)

        import cv2  # noqa: PLC0415 —— 局部 import：只在真的要编码时才付 import 成本

        # --- 深度卷积（groups=Co, stride=2, pad=1） ---
        # cv2.filter2D 是相关运算，与 PyTorch conv2d 同约定；BORDER_CONSTANT
        # 补零，对齐 PyTorch 的零填充语义。
        ch, h_in, w_in = x.shape
        acc = np.empty((ch, h_in, w_in), dtype=np.float32)
        for c in range(ch):
            kernel = dw_w[c, 0]                # (3, 3)
            # BORDER_CONSTANT 补零 —— 对齐 PyTorch conv2d 的零填充语义
            # （cv2.filter2D 的默认 BORDER_REFLECT_101 是错的）。
            acc[c] = cv2.filter2D(
                x[c], -1, kernel, borderType=cv2.BORDER_CONSTANT,
            )
        acc += dw_b.reshape(ch, 1, 1)
        # 抽样（stride=2）：filter2D 的输出尺寸与输入相同，抽完正好是
        # floor((H + 2 - 3) / 2) + 1，与 PyTorch 一致。
        acc = acc[:, ::2, ::2]
        acc = _leaky_relu(acc)

        # --- 逐点卷积（1×1，无 bias） ---
        # out[co2] = sum_c W[co2, c] * in[c]  ⇒  (H*W, Co) @ (Co, Co2)
        co2, co = pw_w.shape[0], pw_w.shape[1]
        flat = acc.transpose(1, 2, 0).reshape(-1, co)          # (H*W, Co)
        out = flat @ pw_w.reshape(co2, co).T                    # (H*W, Co2)
        h_out = acc.shape[1]
        w_out = acc.shape[2]
        out = out.reshape(h_out, w_out, co2).transpose(2, 0, 1)  # → CHW

        # --- BatchNorm（eval） ---
        scale = bn_g / np.sqrt(bn_v + BN_EPS)
        out = (out - bn_m.reshape(co2, 1, 1)) * scale.reshape(co2, 1, 1) + \
            bn_b.reshape(co2, 1, 1)

        return _leaky_relu(out)


__all__ = ["RefFrameEncoder", "BN_EPS", "LEAKY_SLOPE"]
