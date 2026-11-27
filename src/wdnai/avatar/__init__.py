"""数字人（avatar）运行时 —— 零 torch 依赖。

这个包是 LiteAvatar 数字人「去 torch 化」的落地：原先数字人渲染要拖一整套
PyTorch（~394 MB）才能跑，只因为两个网络：

* ``net_encode.pt`` —— 参考帧编码器（46 KB 的小卷积网）
* ``net_decode.pt`` 里的 ``bs_proj`` —— AdaIN 调制投影（两层全连接）

两者都已经改写成 numpy / OpenCV 等价实现（:mod:`wdnai.avatar.encoder` 与
:mod:`wdnai.avatar.bs_proj`），权重由 ``tools/export_avatar_weights.py``
从原始 TorchScript 导出成 ``.npz`` 随形象素材一起分发。**板端运行时不再
需要 torch。**

模块一览
--------

============================  ==========================================
模块                          职责
============================  ==========================================
:mod:`~wdnai.avatar.encoder`   参考帧编码器（替代 ``net_encode.pt``）
:mod:`~wdnai.avatar.bs_proj`   AdaIN 调制投影（替代 ``net_decode.pt`` 的一部分）
============================  ==========================================
"""

__all__ = ["bs_proj", "encoder"]
