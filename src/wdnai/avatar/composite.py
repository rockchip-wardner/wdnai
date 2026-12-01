"""嘴部贴图的 GPU 离屏合成 —— 基于 wdnav 的 ``SurfaceComposer``。

为什么走 wdnav
=============

CPU 路径是 ``cv2.resize`` + numpy 加权混合：嘴部 256×256 先双线性放大到
face_box 尺寸，再按羽化蒙版和背景混合。两步都在 CPU 上做，而且双线性放大
会把源像素的高频摊平 —— 放大 1.2~2.5 倍时，decoder 输出里本来就有的碎斑
（牙齿糊成一团）被进一步放大，看起来就是"嘴巴周围花屏"。

wdnav 的离屏合成器（OpenGL ES）能一步做完：

* **缩放贴图** —— 源纹理 256×256，目标矩形 = face_box，GPU 用
  16 抽头 Catmull-Rom 重建滤波放大（比双线性锐）；
* **羽化叠加** —— 贴图第 4 通道当 alpha，``dst = src*a + dst*(1-a)``，
  和 CPU 路径的 ``merge_mask`` 语义完全一致；
* **离屏** —— 合成到 FBO 再从 DMA-BUF 读回 numpy，**不需要显示框架**
  （无 X11 / 无 Wayland / 无窗口系统）。

着色器还顺手做了**贴图增强**（饱和度 + 对比度自适应锐化）：decoder 出来的
嘴部贴图天生"发灰、发糊"，在着色器里补一下，唇线变锐、颜色变鲜活，
CPU 完全不参与。

画布只取 face_box 那一块
========================

DMA-BUF 回读在 Mali 上是**非缓存设备内存**，实测带宽只有 ~280 MB/s ——
整幅 890×1920 画布回读要 24 ms/帧，比合成本身还贵一个数量级。

数字人每帧只有 face_box 那一块会变（其余是原封不动的背景帧），所以合成
画布就取 face_box 尺寸：

===============  ==================
画布             回读耗时
===============  ==================
face_box 419×289  ~1.7 ms
整幅 890×1920     ~24 ms
===============  ==================

背景帧在 CPU 上照常拷贝，只有脸这一块来回走 GPU。

⚠️ **没有 CPU 兜底**：EGL 初始化失败、wdnav 装不上、合成器建不起来 ——
一律直接抛异常，整个渲染作业失败。不偷偷退回 CPU 路径。
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import numpy as np

LOG = logging.getLogger("apps.digital_human.gpu_composite")

#: 合成后端。``gpu`` = wdnav 离屏 OpenGL；``cpu`` = cv2 贴图。
#: 可用 ``WDNAI_AVATAR_COMPOSITE`` 覆盖。
COMPOSITE_BACKEND = (os.environ.get("WDNAI_AVATAR_COMPOSITE") or "gpu").strip().lower()
#: GPU 缩放贴图的重建滤波。``catmull`` = 16 抽头 Catmull-Rom（锐）；
#: ``bilinear`` = GL_LINEAR。可用 ``WDNAI_AVATAR_COMPOSITE_FILTER`` 覆盖。
#:
#: ⚠️ **默认 bilinear —— 官方口径**。官方 demo 用
#: ``cv2.resize(mouth_image, (x2-x1, y2-y1))``（默认 INTER_LINEAR）把
#: decoder 输出放大到 face_box，再按 ``merge_mask`` 混合。Catmull-Rom 是我们
#: 自己加的锐化手段，与官方不一致。
COMPOSITE_FILTER = (
    os.environ.get("WDNAI_AVATAR_COMPOSITE_FILTER") or "bilinear").strip().lower()

#: 合成一次的最长等待（秒）。DMA-BUF 回读偶尔会被调度拖延，给足余量。
COMPOSITE_TIMEOUT = float(os.environ.get("WDNAI_AVATAR_COMPOSITE_TIMEOUT") or 10.0)

#: **边缘自适应羽化**（接缝抑制）。
#:
#: 参考帧和背景视频是**两段不同素材** —— 贴图自己的轮廓（发丝/下颌/衣领）
#: 和背景的轮廓错位，face_box 边界就出现一条接缝亮线。着色器按贴图的局部
#: 梯度调制 alpha：羽化带里的强边缘处把 alpha 拉低，让背景的轮廓透出来。
#:
#: ``SEAM_GAIN``  = 梯度归一化增益（1/阈值，越小越敏感）
#: ``SEAM_ALPHA`` = 压制强度 k（0~1）
#:
#: 实测（生产形象 643×425 face_box，接缝环 = face_box 边框内外 14 px 带）：
#: 同源参考帧下 p99 6.9~7.8、max 30~37；开边缘自适应后 max 30→27、37→29，
#: 脸部内部完全不受影响（着色器只在羽化带里改 alpha）。设 0 = 关。
#:
#: ⚠️ **默认 0（关）—— 官方口径**：官方 demo 只有一次朴素的
#: ``mouth * (1 - merge_mask) + bg * merge_mask``，没有任何边缘自适应。
#: 官方素材的 ref_frames 与 bg 视频**不同源**（帧号差中位 +32），接缝确实
#: 可能存在，但官方不处理 —— 与官方保持一致优先。
SEAM_GAIN = float(os.environ.get("WDNAI_AVATAR_SEAM_GAIN") or 0.0)
SEAM_ALPHA = float(os.environ.get("WDNAI_AVATAR_SEAM_ALPHA") or 1.0)

#: **贴图增强**（在 wdnav 的 OpenGL 着色器里做，CPU 不参与）。
#:
#: decoder 出来的嘴部贴图有两个天生短板：
#:
#: 1. **发灰** —— 生成式贴图的饱和度普遍低于实拍背景，贴上去嘴唇显得寡淡；
#: 2. **发糊** —— 256×256 放大到 face_box（约 1.5 倍）之后唇线、牙缝被摊平。
#:
#: 着色器里加两个算子（``uEnh``）：
#:
#: * ``SAT`` —— 饱和度倍率；
#: * ``SHARPEN`` / ``SHARPEN_THRESH`` —— 对比度自适应锐化：权重按邻域亮度
#:   跨度给，修正量钳在邻域极值内 → 唇线变锐，**不过冲、不振铃**。
#:
#: 实测（384 档 = 模型原生分辨率，4 个形象 × 4 帧，真 GPU 路径）：
#:
#: ==============  ==========  ==========  ==========  ==========
#: 形象            嘴部lapvar   梯度p99     过冲像素   边界梯度Δ
#: ==============  ==========  ==========  ==========  ==========
#: 增强关          16.0/14.2   ——         0         ——
#: 生产(1.12/1.2)  27.5/19.8   ——         0         ——
#: ==============  ==========  ==========  ==========  ==========
#:
#: ⚠️ **384 档下要调轻**：模型本身的输出已经够锐（比 256 档清晰得多），
#: 再按 256 档的强度加会把唇色推得过艳，看着假。256 档的取值
#: （1.25 / 2.0）是给"糊"的画面用的。
#:
#: ⚠️ **做了照片色彩校正之后又调轻一档**（1.12/1.2 → 1.05/0.8/0.02）：
#: 校正已经把模型重绘的"假牙竖条"压下去大半，锐化再把这些残留的硬边
#: 顶起来就成了新的伪影源。不过实测在网页显示尺度下三档（1.12/1.2、
#: 1.05/0.8、1.0/0）的下唇带对比度只差 0.3%（76.0 / 75.7 / 75.0）——
#: 所以这里取中间档，别再往细里调了，那是在拟合噪声。
#:
#! 「边界梯度Δ」= 羽化带内成片的空间梯度 − 背景的空间梯度。**负值**说明
#: 贴图比背景还平滑（没有在蒙版边界留下色阶环）；生产配置下依然为负 ✓。
#: 「过冲像素」= 贴图区被推到 >250 的像素数（白边/振铃）—— 全部为 0 ✓。
#: ⚠️ **默认 1.0 / 0.0（= 全关）—— 官方口径**。官方 demo 直接把 decoder
#: 输出 resize 后按 ``merge_mask`` 混合，**没有任何饱和度/锐化增强**。
#: 下面记录的是我们（2026-11-30）自己加的增强及其调参依据 ——
#: 要恢复那些效果，把两个环境变量设回去即可（1.05 / 0.8）。
PASTE_SAT = float(os.environ.get("WDNAI_AVATAR_PASTE_SAT") or 1.0)
PASTE_SHARPEN = float(os.environ.get("WDNAI_AVATAR_PASTE_SHARPEN") or 0.0)
PASTE_SHARPEN_THRESH = float(os.environ.get("WDNAI_AVATAR_PASTE_SHARPEN_THRESH")
                              or 0.02)


class GpuCompositor:
    """wdnav 离屏合成器 —— face_box 区域内的背景 + 缩放贴图的嘴部。

    两张 surface（画布 = face_box 尺寸）：

    * **背景层**（``BGR888``，1:1）—— face_box 那一块的背景像素；
    * **嘴部层**（``BGRA888``，源 = decoder 输出尺寸）—— GPU 缩放到整个
      face_box，第 4 通道是羽化 alpha。

    用法::

        comp = GpuCompositor(419, 289, src_size=256, merge_mask=mask)
        region = comp.composite(bg_crop_bgr, mouth_rgb)  # -> (289, 419, 3) BGR
        comp.close()
    """

    def __init__(self, width: int, height: int, *,
                 src_size: int, merge_mask: np.ndarray,
                 filter: str = COMPOSITE_FILTER,
                 edge_gain: float = SEAM_GAIN,
                 edge_alpha: float = SEAM_ALPHA,
                 sat: float = PASTE_SAT,
                 sharpen: float = PASTE_SHARPEN,
                 sharpen_threshold: float = PASTE_SHARPEN_THRESH) -> None:
        import cv2
        import wdnav

        self.width = int(width)
        self.height = int(height)
        self.src_size = int(src_size)
        self.filter = filter
        self.cv2 = cv2

        # min_interval=0 —— 单生产者同步贴图，每 post 一次就要马上 read。
        # 默认的 30 Hz 节流是给多生产者对齐用的，会让每帧都等满一个间隔。
        self.comp = wdnav.SurfaceComposer(self.width, self.height, min_interval=0.0)
        try:
            self.bg = self.comp.create_surface(
                0, 0, self.width, self.height, zpos=0, fmt="BGR888")
            self.fg = self.comp.create_surface(
                0, 0, self.width, self.height, zpos=1, fmt="BGRA888",
                src_w=self.src_size, src_h=self.src_size, filter=filter,
                edge_gain=edge_gain, edge_alpha=edge_alpha,
                sat=sat, sharpen=sharpen, sharpen_threshold=sharpen_threshold)
        except Exception:
            self.comp.close()
            raise

        # 羽化 alpha：``merge_mask`` 是"保留背景"的权重（1 = 全背景），
        # 所以前景 alpha = 1 - mask。蒙版在 face_box 分辨率上算好，
        # 缩到贴图源尺寸 —— GPU 会把 alpha 一起做重建滤波，边缘更平滑。
        alpha = 255.0 - merge_mask[:, :, 0].astype(np.float32) * 255.0
        alpha = np.clip(alpha, 0.0, 255.0).astype(np.uint8)
        alpha = cv2.resize(alpha, (self.src_size, self.src_size),
                           interpolation=cv2.INTER_LINEAR)
        self._fg_buf = self.fg.latest_ndarray
        self._fg_buf[:, :, 3] = alpha
        self._bg_buf = self.bg.latest_ndarray

    def composite(self, bg_crop: np.ndarray, mouth_rgb: np.ndarray,
                  alpha: Optional[np.ndarray] = None) -> np.ndarray:
        """合成 face_box 区域。

        ``bg_crop``  —— ``(H, W, 3)`` uint8 BGR，face_box 那一块的背景。
        ``mouth_rgb`` —— ``(S, S, 3)`` uint8，RGB（decoder 输出的顺序）。
        ``alpha``    —— 可选，``(S, S)`` uint8，**贴图源尺寸**的 alpha 蒙版
                       （255 = 用前景）。给了就用它替换默认的羽化蒙版 ——
                       嘴部蒙版就是这么传的：只让"真的变了"的嘴部被贴上去，
                       脸缘/头发/衣领保留背景原图。

        返回 ``(H, W, 3)`` uint8 BGR。
        """
        if bg_crop.shape[:2] != (self.height, self.width):
            raise ValueError("GpuCompositor: 背景块尺寸 {} 与画布 {} 不符".format(
                bg_crop.shape[:2], (self.height, self.width)))
        if mouth_rgb.shape[:2] != (self.src_size, self.src_size):
            raise ValueError("GpuCompositor: 嘴部帧尺寸 {} 与贴图源尺寸 {} 不符".format(
                mouth_rgb.shape[:2], self.src_size))

        # 背景块贴上去（脸这一块的原始像素）
        self._bg_buf[:, :] = bg_crop
        # 嘴部：RGB → BGR（wdnav 的 CPU 缓冲是 BGR 约定）
        self._fg_buf[:, :, 0:3] = mouth_rgb[:, :, ::-1]
        if alpha is not None:
            if alpha.shape != (self.src_size, self.src_size):
                raise ValueError("GpuCompositor: alpha 尺寸 {} 应为 {}".format(
                    alpha.shape, (self.src_size, self.src_size)))
            self._fg_buf[:, :, 3] = alpha

        self.bg.post()
        self.fg.post()
        # 屏障：保证两层进了同一轮合成（worker 可能在两次 post 之间跑掉一轮）
        self.comp.flush(timeout=COMPOSITE_TIMEOUT)
        return self.comp.read(timeout=COMPOSITE_TIMEOUT)

    def close(self) -> None:
        try:
            self.comp.close()
        except Exception:  # noqa: BLE001 —— 清理路径
            LOG.warning("关闭 GPU 合成器异常", exc_info=True)

    def __enter__(self) -> "GpuCompositor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def build_compositor(width: int, height: int, *, src_size: int,
                     merge_mask: np.ndarray) -> Optional[GpuCompositor]:
    """按后端开关建合成器 —— ``cpu`` 返回 ``None``。

    ``gpu`` 时建不起来就抛异常（**不兜底**）。
    """
    if COMPOSITE_BACKEND == "cpu":
        return None
    if COMPOSITE_BACKEND != "gpu":
        raise ValueError(
            "WDNAI_AVATAR_COMPOSITE 只支持 'gpu' / 'cpu'，当前是 {!r}".format(
                COMPOSITE_BACKEND))
    try:
        return GpuCompositor(width, height, src_size=src_size,
                             merge_mask=merge_mask)
    except Exception as exc:
        raise RuntimeError(
            "GPU 离屏合成器初始化失败（wdnav/EGL）：{} —— "
            "没有 CPU 兜底，检查 libshim_mali.so 与 GBM 平台是否可用".format(exc)
        ) from exc


__all__ = [
    "COMPOSITE_BACKEND",
    "COMPOSITE_FILTER",
    "PASTE_SAT",
    "PASTE_SHARPEN",
    "PASTE_SHARPEN_THRESH",
    "GpuCompositor",
    "build_compositor",
]
