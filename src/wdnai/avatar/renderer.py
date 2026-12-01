"""LiteAvatar 形象渲染器 —— 零 torch 依赖。

这一段代码原本住在数字人卡片的 ``engine_main.py``（跑在带 torch 的独立
venv 子进程里）。现在它搬进了 SDK：算力 worker 直接跑它。

**去 torch 化**做了什么
======================

原实现有两个 TorchScript 网络：

* ``net_encode.pt`` —— 参考帧编码器 → 换成
  :class:`wdnai.avatar.encoder.RefFrameEncoder`（numpy / OpenCV 等价实现，
  权重来自 ``net_encode.npz``）。
* ``net_decode.pt`` 里的 ``bs_proj`` —— AdaIN 调制投影 → 换成
  :class:`wdnai.avatar.bs_proj.BsProj`（numpy 等价实现，权重来自
  ``bs_proj.npz``）。

decoder 本体早就在 NPU 上（``net_decode.rknn``），没动过。

等效性在 119 构建机上实测过（torch vs numpy，150 张真实参考帧 ×
256/384/512 三档）：最大绝对差 < 1e-5，余弦相似度 1.00000000。

渲染分辨率
==========

原版固定 384×384 —— **这是模型的原生分辨率**。256 档会把模型推出训练
分布（嘴角黑斑、唇周黄绿晕）；512 档慢 3.5× 且只略好。

合成后端
==========

``gpu``（默认）—— wdnav 的**离屏** OpenGL 合成器：嘴部当纹理**缩放贴图**
进 face_box 矩形（16 抽头 Catmull-Rom 重建滤波），贴图第 4 通道当 alpha
做羽化叠加，一步做完，**不需要显示框架**。
``cpu`` —— ``cv2.resize``（双线性）+ numpy 加权混合。

用 ``WDNAI_AVATAR_COMPOSITE`` 切换（``gpu`` / ``cpu``）。GPU 路径建不起来
直接抛异常 —— **没有 CPU 兜底**。

官方口径（2026-12-01 起对齐）
=============================

本实现**严格按官方开源 demo** ``/datasets/lite-avatar/lite_avatar.py``
（HumanAIGC-Engineering/LiteAvatar）来，官方代码里的对应关系：

===========================  ============================================
官方 demo                    本实现
===========================  ============================================
``load_data`` 读            ``ref_frames/ref_%05d.jpg`` —— **官方**参考帧，
``ref_frames/``             按序号取前 ``bg_frame_cnt`` 张
``param2img`` 用            ``self.ref_latents[bg_frame_id]``
``ref_img_list[bg_frame_id]``
``merge_mouth_to_bg``        整张 decoder 输出 resize 到 face_box，
                            按 ``merge_mask`` 混合（中心换脸、边缘留背景）
``handle`` 里的              ``index % cnt`` 正向往返（ping-pong）
``frame_id`` 往返``
===========================  ============================================

⚠️ **官方素材里 ``ref_frames/`` 与 ``bg_video.mp4`` 本就不是同源的**
（实测官方 sample_data：帧号差 j−i 中位 +32，且没有任何一帧能对上）——
官方就是拿「另一段素材的参考帧」当 latent 用的。我们本地 18 个形象的
``bg_video.mp4`` / ``ref_frames/`` 与官方包 **md5 完全一致**。

⇒ 2026-11-30 那条「latent 必须同源」的结论**已被官方代码推翻**。
同理，下面这些**官方一概没有**的机制，现在默认全关，只留作 A/B 对照：

============================  ===================================
机制                          现状
============================  ===================================
嘴部 ROI 蒙版（只贴嘴）        ``WDNAI_AVATAR_MOUTH_MASK=0``（默认关）
逐帧口腔 ROI                  ``WDNAI_AVATAR_MOUTH_CAVITY=0``（默认关）
ROI 羽化                      随上面两个一起失效
照片色彩校正（增益图）          ``WDNAI_AVATAR_COLOR_CORR=0``（默认关）
跳过前导闭眼段                ``WDNAI_AVATAR_EYE_KEEP=0``（默认关）
============================  ===================================

⇒ 默认路径**不需要中性基准**（官方没有「中性解」这概念）⇒ 每个形象
少 150 次 NPU 推理（384 档约 10 s）。
"""
from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from queue import Queue
from typing import Any, List, Optional

import numpy as np

from .bs_proj import BsProj
from .encoder import RefFrameEncoder

#: 渲染器缓存上限（个数）。可用 ``WDNAI_AVATAR_RENDER_CACHE`` 调。
#:
#: ⚠️ **默认 1，而且这个「1」不是常驻的** —— 嵌入式设备内存很贵,一个渲染器
#: 要占 **1.5 GB**（latent 885 MB + 背景帧 649 MB + 参考图 66 MB）+
#: 3 个 NPU 上下文（~111 MB）。
#:
#: ⇒ 宿主在作业的**最后一段**传 ``release_after=True`` ⇒ 作业一结束渲染器
#: 就被释放,内存立刻还给系统 ⇒ **作业之间不常驻**。
#:
#: ⇒ 保留这 1 个是为了让**同一作业的多段**复用同一个渲染器 —— 重建一次
#: 要 2.7 s（3 个 NPU 上下文 + 编 150 帧参考 + 解 150 帧背景视频）,一个
#: 20 s 的作业有 3 段,每段重建就白扔 8 s。
#:
#: ⇒ 设成 ``0`` = 严格不缓存（每段都重建,只在极端缺内存时用）。
RENDER_CACHE_SIZE = max(0, int(os.environ.get("WDNAI_AVATAR_RENDER_CACHE") or 1))

#: 按形象目录缓存的渲染器（LRU）。渲染器比较占内存（参考帧隐特征 + 背景帧），
#: 所以只留最近几个。
_RENDERERS: "OrderedDict[str, Any]" = OrderedDict()

#: **decoder NPU 上下文的池**（按形象 + 分辨率）。
#:
#: ⚠️ **嵌入式设备内存很贵** —— 真正占内存的是**素材**，不是上下文：
#:
#: ==========================  ==============
#: 素材（latent + 背景帧 + 图）  **1.6 GB**/形象
#: decoder NPU 上下文             ~37 MB/个
#: ==========================  ==============
#:
#: ⇒ 作业之间**丢掉素材、留下上下文**：内存从 2.4 GB 掉到 ~111 MB，同时
#: 下次作业**不用重建 RKNN 上下文**（3 个上下文 ~1.6 s）。
#:
#: 池大小 ``WDNAI_AVATAR_DECODER_POOL``（默认 1 个形象）。借出期间池里
#: 没有它们 ⇒ 淘汰**不会**误杀正在用的上下文。
_DECODER_POOL: "OrderedDict[str, list]" = OrderedDict()
DECODER_POOL_SIZE = max(1, int(os.environ.get("WDNAI_AVATAR_DECODER_POOL") or 1))


def _decoder_pool_key(avatar_dir: Any, size: int) -> str:
    return "{}|{}".format(avatar_dir, size)


def _take_decoders(avatar_dir: Any, size: int, count: int, factory) -> list:
    """从池里**借** ``count`` 个 decoder 上下文（不够就现建）。"""
    key = _decoder_pool_key(avatar_dir, size)
    decs = list(_DECODER_POOL.pop(key, None) or [])
    while len(decs) < count:
        decs.append(factory())
    return decs


def _return_decoders(avatar_dir: Any, size: int, decoders: list) -> None:
    """把 decoder 上下文**还回池子**（不销毁 —— 下次作业直接复用）。"""
    if not decoders:
        return
    key = _decoder_pool_key(avatar_dir, size)
    _DECODER_POOL[key] = list(decoders)
    _DECODER_POOL.move_to_end(key)
    while len(_DECODER_POOL) > DECODER_POOL_SIZE:
        old_key, old = _DECODER_POOL.popitem(last=False)
        for dec in old:
            try:
                dec.release()
            except Exception:  # noqa: BLE001 —— 清理路径
                log("关闭 decoder NPU 异常", exc_info=True)
        log("decoder 上下文池淘汰: {}".format(old_key))


def log(msg: str) -> None:
    """往 stderr 写一行日志（worker 的 stdout 是 RPC 协议通道，不能占用）。"""
    sys.stderr.write("[avatar.renderer] {}\n".format(msg))
    sys.stderr.flush()


def close_all_renderers() -> None:
    """释放所有缓存的渲染器（进程退出时调用）。"""
    for key, r in list(_RENDERERS.items()):
        try:
            r.close()
        except Exception:  # noqa: BLE001 —— 清理路径尽力而为
            pass
        _RENDERERS.pop(key, None)
    # 上下文池里的也一起销毁 —— 进程要退出了。
    for key, decs in list(_DECODER_POOL.items()):
        for dec in decs:
            try:
                dec.release()
            except Exception:  # noqa: BLE001 —— 清理路径尽力而为
                pass
        _DECODER_POOL.pop(key, None)


#: **中性基准缓存的实现版本标记**。
#:
#: 中性基准是用参考帧的隐特征解出来的，而隐特征来自参考帧编码器 ——
#: 换实现（TorchScript → numpy）后同样的输入会解出略微不同的图。
#: 缓存目录名里带上这个标记，两份缓存就不会互相覆盖，也不会混用。
IMPL_VERSION = "np1"

#: 参与渲染的背景帧 / 参考帧数量（原版 ``bg_frame_cnt=150`` 写死）
BG_FRAME_COUNT = 150

#: ---- 素材「前导闭眼段」 ---- #
#:
#: 官方素材的 ``bg_video.mp4`` 开头往往有一小段**人还没进入状态**的镜头 ——
#: 眼睛闭着。⚠️ **眼睛不在 ``face_box`` 里**（脸框从鼻梁起）⇒ 渲染压根不碰
#: 眼睛 ⇒ 用户看到的脸完全来自 bg 帧 ⇒ bg 帧闭眼 = 成片闭眼。
#:
#: ⇒ 渲染时**跳过前导闭眼段**，只拿睁眼的帧当背景。
#:
#: ⚠️ **官方 demo 没有这一步**（它就是 ``frame_id % cnt`` 正向往返，前导闭眼段
#: 照用）—— 但官方自带素材全程睁眼，从没暴露过这个问题。
#:
#: 形象 id → 起始 bg 帧号（这一帧之前的都不要）。
#:
#: ⚠️ **逐帧人工确认的**（18 个形象全帧看过，``/tmp/dh_pipe/eye_all_g*.jpg``）。
#: 自动判据试过四种（能量+Otsu、限制脸的 x 范围、灰阶极差、模板相关），
#: **全部不可靠** —— 细长眼型睁着眼会被判成闭眼（P1-64Az 误判率 39%），
#: 头部运动/表情差异也会主导模板相关（P1Z8uu6 全程半睁被判 0~151 闭眼）。
#:
#: * ``P12On91c``：帧 0~71 **全闭**，72 起睁眼（帧 72 半睁、73+ 完全睁）。
#:   这个形象的 ``preview.png``（界面里显示的那张）是**睁眼**的 ⇒ 素材没问题，
#:   是渲染把开头这 72 帧闭眼用上了 ⇒ 成片看着「眼睛一直没睁开」。
#: * ``P1CgOolwJwk``：帧 0~26 **全闭**，27 半睁、28+ 睁眼。
#:
#: ⇒ 只影响**背景帧的选取**，不影响 latent / 合成 / 校正（那些都按官方口径）。
#: ⚠️ 这是整条链路里**唯一一处偏离官方**的地方 —— 官方代码没有任何眼睛逻辑
#: （``lite_avatar.py`` 里搜不到 eye/blink/eyelid/pupil），它只是照用 bg 帧 0；
#: 但官方自带的 sample 素材**全程睁眼**（``bg_video.mp4`` 与我们本地 sample
#: 形象 md5 一致），所以官方从没暴露过这个问题。
#:
#: 环境变量：``WDNAI_AVATAR_EYE_KEEP``（默认 1 = 按表跳过；0 = 全用，等于官方）、
#: ``WDNAI_AVATAR_EYE_START``（强制指定起始帧号，覆盖本表）。
EYE_KEEP_DEFAULT = 1
EYE_LEAD_CLOSED = {
    "P12On91c_j8bghkq5ZUlXSsg": 72,
    "P1CgOolwJwkGaZLu3BDN6S_w": 28,
}

#: **Parallel decoding: how many RKNN contexts.**
#:
#: The RK3588 NPU has **3 cores** -- each RKNN context occupies one core, so
#: multiple contexts run genuinely in parallel (not threads contending for a
#: single core). Measured on the board (P12On91c, 384, CPU compositing):
#:
#: ============  =========================
#: contexts      throughput
#: ============  =========================
#: 1             13.5 fps (73.9 ms/frame)
#: 2             31.3 fps
#: 3             44.2 fps
#: ============  =========================
#:
#: End to end (3 decoders + 2 post threads): **47.7 fps**, and the output is
#: **pixel-for-pixel identical** to the serial path (150/150 frames, max
#: difference 0).
#:
#: Why the output rate used to be so low -- the per-frame cost breakdown:
#:
#: ==============================  ========
#: NPU decode (inputs_set + run)       63.1 ms
#: 　of which pure model compute        34.0 ms
#: 　of which runtime f32->quant         21.7 ms
#: numeric post-processing                1.4 ms
#: CPU compositing (resize + blend)     13.3 ms
#: JPEG encode + write                   8.9 ms
#: ==============================  ========
#:
#: The decode chain alone is 74 ms, so no amount of pipelining gets below
#: 13.5 fps. The upstream README claims "30fps on only CPU devices" -- that
#: means a **desktop x86 CPU**, and upstream runs pure float32 torch with no
#: quantisation step at all, hence none of the 21.7 ms above.
#:
#: Env var: ``WDNAI_AVATAR_DEC_THREADS`` (default 3; 1 = back to serial).
#:
#: Note: the GPU offscreen compositor **cannot** be used concurrently (the
#: EGL context is bound to its creating thread and the buffers are shared),
#: so ``WDNAI_AVATAR_COMPOSITE=gpu`` falls back to the serial path.
DEC_THREADS_DEFAULT = 3

#: 渲染流水线里 **CPU 后处理线程**与 NPU 解码之间的缓冲深度（帧）。
#:
#: 深度 2 = 后处理线程手里最多有 2 帧待做。够深就不会让解码线程空等，
#: 又够浅 —— 帧能**尽快**落盘（调用方在渲染过程中轮询这个目录）。
#: 每帧 1920×890×3 ≈ 5 MB，深度 2 就是 10 MB。
POST_QUEUE_DEPTH = max(1, int(os.environ.get("WDNAI_AVATAR_POST_QUEUE") or 2))

#: **嘴部蒙版**（只贴"真的动了"的嘴部，其余保留背景原图）。
#:
#: 差分的基准是**中性解码图**，不是参考帧原图：
#: ``|dec(当前参数) − dec(中性参数)|``。
#:
#: 为什么
#: ======
#:
#: decoder 是**重绘**模型 —— 它输出的脸跟原图就有明显差异（嘴部 MAE 14 灰阶、
#: PSNR 21.8 dB，牙齿画不出来），而且这份"重绘误差"**跟嘴型参数无关**。
#: 同一个隐特征，中性参数和当前参数各解一次，误差在两张图里共有，相减即抵消
#: —— 剩下的只有"嘴型变化"。
#:
#: 用参考帧当基准就不行：那是"重绘误差 + 嘴型变化"的和，**分不开**，
#: 于是重绘走样（脸缘硬边、唇周奶白晕）被一起贴回去。
#:
#: 三个步骤
#: =======
#:
#: 1. **预低通**（``PREBLUR``）：差分图先做一次大核高斯（21×21 / σ=7）。
#: 2. **阈值**（``DIFF_LO`` / ``_HI``）：候选区域 = ``lp > LO``（6 / 24）。
#: 3. **开运算**（``BLOB_OPEN``，9×9）：去掉零碎的细结构，只留嘴部那块。
#:
#: 实测（真实生产参数，4 个形象 × 8 帧，成片 vs 背景）：
#:
#: ==================  ==========  ==========  ==========
#: 方案                 嘴部保真    奶白晕染    脸污染
#: ==================  ==========  ==========  ==========
#: 整张脸贴回（老行为）      7.04       8.30       0.78
#: 重绘误差当蒙版            5.58       8.29       0.44
#: **嘴型运动当蒙版**       **5.51**   **0.00**   **0.00**
#: ==================  ==========  ==========  ==========
#:
#: ⚠️ 这些值在**渲染器构造时**读（不是 import 时）—— 引擎是常驻进程，
#: 要能按实例改开关做 A/B。环境变量：
#: ``WDNAI_AVATAR_MOUTH_MASK``（**默认 0** = 关 ⇒ 整张脸按 ``merge_mask``
#: 替换，**官方 demo 的做法**；1 = 只贴嘴部）、
#: ``WDNAI_AVATAR_MOUTH_MODE``（``blob`` / ``lp`` / ``thr``）、
#: ``WDNAI_AVATAR_MOUTH_PREBLUR`` / ``_PREBLUR_SIGMA``（预低通 21 / 7）、
#: ``WDNAI_AVATAR_MOUTH_DIFF_LO`` / ``_HI``（阈值 6 / 24）、
#: ``WDNAI_AVATAR_MOUTH_BLOB_OPEN``（开运算核 9）、
#: ``WDNAI_AVATAR_MOUTH_BLUR`` / ``_SIGMA``（蒙版羽化 21 / 6）。
MOUTH_MASK_DEFAULT = 0
MOUTH_MODE_DEFAULT = "blob"
MOUTH_PREBLUR_DEFAULT = 21
MOUTH_PREBLUR_SIGMA_DEFAULT = 7.0
MOUTH_DIFF_LO_DEFAULT = 6
MOUTH_DIFF_HI_DEFAULT = 24
MOUTH_BLOB_OPEN_DEFAULT = 9
MOUTH_MASK_BLUR_DEFAULT = 21
MOUTH_MASK_SIGMA_DEFAULT = 6.0

#: **嘴部 ROI** —— 贴图蒙版的**硬约束**（只许在嘴部区域里替换像素）。
#:
#: 背景
#: =====
#:
#: 嘴部蒙版的信号是「|生成图 − 中性图|」。但嘴型参数经 AdaIN 调制后
#: **整张脸都跟着变**：实测下颌带的有符号差分是**净变亮**（正 3756 像素 /
#: 负 151，最亮 +192），下颌那条高对比轮廓被重画了一遍。于是差分在下颌
#: 也有很强响应，再经低通 + 形态学闭运算，下颌弧就和下唇**连成一片**，
#: 蒙版把**整张下半张脸**圈了进去。
#:
#: 而官方 ``ref_frames/`` 是**另一段视频**（同一个人、张着嘴说话的版本），
#: 和 ``bg_video.mp4``（闭嘴的版本）**不是同一次拍摄** —— 实测同号脸块
#: 残差 MAE 7.2，而能在 bg 全体帧里找到的**最优匹配**也只有 6.4
#: （同源重裁是 0.45，JPEG 噪声级）。它那个版本的下颌带一圈**硬亮边**，
#: 贴过去就是用户报的「**下巴发白**」——下颌上一道奶白色的亮痕。
#:
#: 实测（真实生产参数，下颌带 = face_box 下缘 25%）：
#:
#: ==============  ==================
#: 蒙版            下颌带 vs 背景亮度
#: ==============  ==================
#: 旧（不钳 ROI）      **+11 ~ +13.6**
#: **钳 ROI**           **+0.0**
#: ==============  ==================
#:
#: ROI 怎么来
#: ==========
#:
#: 用「|官方 ref − 同源 bg 裁剪|」—— 两张都是**真照片**、几何对齐，
#: 差异最大的地方就是嘴（官方 ref 张嘴、bg 闭嘴）；**没有 decoder 的
#: 重绘误差**，所以下颌不会出现假响应。跨帧平均 → 低通 → 阈值 → 取
#: **离嘴部先验最近**的连通块 = 嘴，膨胀后当蒙版的硬约束。
#:
#: 环境变量：``WDNAI_AVATAR_MOUTH_ROI``（0 = 关，回到旧行为）。
#:
#: ⚠️ **默认 0 —— 官方 demo 没有 ROI 蒙版**。官方是**整张脸**按 ``merge_mask``
#: 混合替换（见 ``_compose``），不存在「只贴嘴部」这一说。
MOUTH_ROI_DEFAULT = 0
#: 信号阈值（灰阶）
MOUTH_ROI_DIFF_T = 30
#: 膨胀核（把嘴部块往外放一点，容得下嘴唇的活动范围）
MOUTH_ROI_DILATE = 9
#: 嘴部 ROI 的**羽化半径**（σ，canvas 像素）—— 贴图蒙版裁剪用。
#:
#: ⚠️ **为什么必须羽化** —— ROI 是**二值**的（0/255）。拿它直接裁蒙版
#: (``alpha *= roi/255``) 等于在 ROI 的边界上**一刀切下去** ⇒ 成片嘴缘留一条
#: **阶梯状硬边**（蒙版的阈值 + ROI 的锯齿边叠在一起）⇒ 用户说的「嘴唇有贴图错误」。
#: 典型现场：下唇右下角一个方方正正的切口，贴着下巴。
#:
#: ⇒ 裁剪改用羽化版（``GaussianBlur(roi, σ)``），边界变成软过渡 ⇒ 硬边消失。
#:
#: 实测（P1-64Az，嘴部同参数对照）：嘴部误差 3.17 → 2.95（σ6）→ 2.86（σ8），
#: 下巴误差 2.11 → 2.02 → 1.95（羽化不会让蒙版漏到下巴，反而更干净）。
#: 环境变量 ``WDNAI_AVATAR_ROI_FEATHER``，设 0 = 回到旧的硬裁行为。
MOUTH_ROI_FEATHER = 6.0

#: **口腔 ROI**（逐帧）—— 嘴部蒙版的**真正**形状来源。
#:
#: ⚠️⚠️ 这才是「双层嘴 / 上唇暗线 / 下唇暗斑 / 嘴巴张不开」的**共同根因**。
#:
#: 旧 ROI 来自「官方 ref（嘴张开） − bg 裁剪（嘴闭合）」的**差异块** ——
#: 而这个差异里混着**下颌下移**（张嘴时下巴真的往下走）⇒ 差异块一路拖到下巴
#: ⇒ 蒙版把**下巴**也贴上去 ⇒ decoder 重绘的下巴（偏暗 43 级）糊在实拍下巴上
#: ⇒ **下唇下面一块硬边暗斑**。
#:
#: 同时差异块的**大小**取决于官方素材嘴张得多开 ⇒ 逐形象差很多：
#: 官方素材嘴只微张的形象（P1-aEYb）差异块只有 51 px 高 ⇒ 只保留 10~13%
#: 的运动响应（别的形象 30~50%）⇒ **张开的嘴被 ROI 剪掉 ⇒ 嘴巴张不开**。
#:
#: ⇒ 改用 **decoder 自己的口腔**当 ROI:「当前解比中性解突然变暗的地方」
#: ——**同源、逐帧、精确** ⇒ 形状就是「嘴张开的那块」,不含下颌位移。
#:
#: 实测（嘴部误差 / 下巴误差最大值，同参数同背景帧）：
#:
#: ============  ===================  ==================
#: 形象            旧 ROI              口腔 ROI
#: ============  ===================  ==================
#: P1-64Az        3.15 / 40           **0.77 / 0**
#: P1-64Az(p55)   4.75 / 56           **1.13 / 0**
#: P1-aEYb        1.23 / 0            **0.00 / 0**
#: P12On91c       7.60 / 50           **6.58 / 40**
#: ============  ===================  ==================
#:
#: 环境变量 ``WDNAI_AVATAR_MOUTH_CAVITY``（默认 0 = 关；1 = 启用旧的
#: 「逐帧口腔 ROI」方案，留作 A/B 对照）。
#:
#: ⚠️ **官方 demo 没有 ROI 蒙版** —— 它整张脸按 ``merge_mask`` 替换。
MOUTH_CAVITY_DEFAULT = 0
#: 口腔判据：当前解灰度低于此值、且比中性解暗这么多 ⇒ 算「新出现的口腔」。
MOUTH_CAVITY_DARK = 105
MOUTH_CAVITY_DELTA = 22
#: 口腔外扩多少（canvas 像素）—— 覆盖牙齿和下唇。
MOUTH_CAVITY_DILATE = 13
#: 口腔块的最小面积（canvas 像素）—— 太小的是零碎噪声。
MOUTH_CAVITY_MIN_AREA = 120

#: **已停用** —— 逐形象 latent 源覆盖。
#:
#: 2026-11-30 的结论是「bg 素材全程闭嘴的形象（同源 latent 先验偏闭嘴）⇒
#: 嘴张不开 ⇒ 这类形象改用官方 ``ref_frames/``」。2026-12-01 拿到官方 demo
#: 源码后这个前提被推翻：**官方一律用 ``ref_frames/``**，根本不存在
#: 「同源 latent」这条路，也就不需要逐形象例外表。
#:
#: ⇒ 现在 latent 默认就是官方 ``ref_frames/``（见 ``__init__`` 里的
#: ``WDNAI_AVATAR_LATENT_SRC``），本表**不再被任何代码使用**，留作记录。
MOUTH_LATENT_OFFICIAL = {
    "P1-aEYbtyyVpaMF2dSSpMxCw",
}
#: 嘴部先验（canvas 相对坐标）—— 18 个官方形象实测：嘴部中心 x 0.50 / y 0.54
MOUTH_ROI_PRIOR_X = 0.50
MOUTH_ROI_PRIOR_Y = 0.54
#: 候选块的**先验带**（质心必须落在里面）——
#: 嘴在脸框的中上部，下颌/脖子/背景那些大块的质心都在 0.72 以下。
MOUTH_ROI_BAND_X0 = 0.25
MOUTH_ROI_BAND_X1 = 0.85
MOUTH_ROI_BAND_Y0 = 0.30
MOUTH_ROI_BAND_Y1 = 0.72
#: 候选块的最小面积（太小的是零碎噪声）
MOUTH_ROI_MIN_AREA = 400
#: 兜底矩形（信号算不出嘴时用）—— 与先验带一致
MOUTH_ROI_FALLBACK = (MOUTH_ROI_BAND_X0, MOUTH_ROI_BAND_X1,
                      MOUTH_ROI_BAND_Y0, MOUTH_ROI_BAND_Y1)
#: 蒙版里小于这个面积（canvas 像素）的连通块直接丢掉 ——
#: 耳朵/鼻孔那种零碎响应贴回画面就是一个小方块。
MOUTH_MIN_AREA_DEFAULT = 400

#: **照片色彩校正**（把 decoder 重绘的「渲染风格」换回实拍的观感）。
#:
#: 为什么要校正
#: ============
#:
#: decoder 是**重绘**模型，不是"在原图上改几个像素"。它重绘出来的嘴唇
#: 和实拍差得很远（把嘴部原分辨率放大看）：
#:
#: * 下唇被画成**一排高亮的竖条** —— 像一排假牙，实拍那里只是柔和的唇纹；
#: * 唇色被渲染得又红又"平"，像涂了口红；
#: * 上唇中间有一块硬边高光块。
#:
#: 嘴部蒙版（|生成图 − 中性图|）只圈出"嘴型动过"的地方，而这些走样
#: 恰好都落在**被替换掉的嘴唇区域**里 —— 所以最终成片的嘴唇就是模型
#: 画的那副样子。**这就是用户看到的"嘴唇伪影"。**
#:
#: ⚠️ 这是**模型自身的产物**，不是量化误差也不是贴图算法问题：119 上
#: 用原始 TorchScript 模型（未量化）跑同一批参数，384 档的嘴部一样有
#: 假牙竖条和涂抹感。
#:
#: 怎么校正
#: ==========
#:
#: 实拍图 ``src`` 和模型中性重绘 ``neu`` 的比值就是"模型风格 → 实拍风格"
#: 的**增益图**：
#:
#:     gain = src / neu          （逐通道，对数域做高斯平滑）
#:     校正后 = 生成图 × gain
#:
#: 用生成图乘同一张增益图，等于把模型的画法替换成实拍的画法，而**嘴型
#: 形状保留**（增益图是静态的，跟嘴型参数无关）。
#:
#: ⚠️⚠️ **分子必须和分母的「嘴部状态」一致** —— 这是踩过的最贵的一个坑。
#:
#: 分母 ``neu`` 是用**中性嘴型参数**解出来的 ⇒ 嘴是**闭合**的。
#: 官方 ``ref_frames/`` 里的参考帧嘴是**张开/说话**的（另一次拍摄）。
#: 拿这两张做逐像素比值，嘴部算出来的其实是
#: 「**张开嘴的像素 ÷ 闭合嘴的像素**」——
#:
#: * 牙齿区：白牙 ÷ 唇色暗 ⇒ 比值离谱 ⇒ 牙齿被校正成**黄绿色**；
#: * 唇区：唇 ÷ 口腔暗 ⇒ 唇被压成**过饱和的品红**；
#: * 下颌边缘：两边亮度差大 ⇒ 一圈**亮晕**。
#:
#: 实测（形象 P17CcHqX4clKDXK3O_iFMR8A，嘴部 ROI 内均值 BGR）：
#:
#: ==================  ====================  ============
#: 源                  嘴部状态              ROI 内 BGR
#: ==================  ====================  ============
#: 官方 ``ref_frames``  张开（露齿、口腔暗）  [181, 92, 79]
#: 同源 bg 裁剪         闭合                  [202, 116, 100]
#: ``neu`` 中性基准     闭合                  [202, 112, 97]
#: ==================  ====================  ============
#:
#: ⇒ 官方 ref ÷ neu 在嘴部是 R 0.82 / G 0.82 / B 0.90 的**乱比值**；
#:   同源 bg 裁剪 ÷ neu 是 R 1.03 / G 1.03 / B 1.00 的**正常校正**。
#:
#: 所以增益图默认用**同源 bg 裁剪**当分子（``bg``）；``ref`` 保留旧行为
#: 供 A/B 对照。**中性基准 ``neu`` 不动** —— 它必须和推理用的隐特征同源
#: （否则嘴部蒙版会跑偏，见 ``_mouth_alpha``）。
#:
#: 环境变量：``WDNAI_AVATAR_COLOR_CORR_SRC``（``bg`` / ``ref``）。
#:
#: 实测（显示尺度下的嘴部高频能量，越低越不"碎"）：
#:
#: =====================  =========
#: 方案                    能量
#: =====================  =========
#: 原样贴回                  152.5
#: 只关着色器增强             139.8
#: **增益校正**             **129.0**
#: 加法残差（ref − neu）      198.5
#: =====================  =========
#:
#: 增益图在**半分辨率**上算（192×192），逐帧双线性放大 —— 质量与全分辨率
#: 基本一致（129.2 vs 129.0），但每帧只要 ~0.7 ms。
#:
#: 环境变量：``WDNAI_AVATAR_COLOR_CORR``（0 = 关）、
#: ``WDNAI_AVATAR_COLOR_CORR_LO`` / ``_HI``（增益钳位 0.55 / 1.8）。
#:
#: ⚠️ **默认 0 —— 官方 demo 没有这一步**（见文件头的「官方口径」说明）。
#: 增益图是我们自己加的（官方 ref 张着嘴、bg 闭嘴 ⇒ 逐像素比值失真 ⇒
#: 「绿牙 / 品红唇」），但在官方口径（整脸替换）下不再需要。
COLOR_CORR_DEFAULT = 0
COLOR_CORR_GAIN_LO_DEFAULT = 0.55
COLOR_CORR_GAIN_HI_DEFAULT = 1.8
#: 增益图分子用哪套源图：``bg`` = 同源背景裁剪（默认，嘴部状态与中性基准
#: 一致）；``ref`` = 官方参考帧（旧行为，嘴部状态不一致 ⇒ 增益是垃圾）。
COLOR_CORR_SRC_DEFAULT = "bg"
#: 嘴部「状态一致性」判定阈值 —— 分子和分母在嘴部 ROI 内的最大通道差
#: 均值超过它，就认为两张图的嘴部状态不一致（一张张嘴一张闭嘴），
#: 此时嘴部不做逐像素校正（改用脸区中位增益）。
#:
#: 实测（18 个形象，嘴部 ROI 内「最大通道差」的中位数）：
#: 同源 bg 裁剪 **7.5~23.1**（闭嘴 vs 闭嘴）、官方 ref **31.1~59.9**（张嘴 vs 闭嘴）
#: ⇒ 阈值取两段之间的空档 **27**：bg 路径一个形象都不误判，
#: ref 路径 18 个形象全部被兜底（回退时也不会出绿牙）。
COLOR_CORR_MOUTH_STATE_MAX = 27.0

#: **背景墙缝修补** —— 去掉背景视频里那条细竖线。
#:
#: 现象
#: ====
#:
#: 官方素材（``bg_video.mp4``）的墙面上有一道**细竖缝**，就在人像头发右边
#: 一二十像素的地方。网页上很显眼（用户报"图像右侧、头发边上有一条竖线"）。
#:
#: ⚠️ **素材本身就有**：从 ModelScope 画廊下的官方 zip 解出来的
#: ``bg_video.mp4`` 和本地文件 **md5 完全一致** —— 所以换素材、修素材都
#: 绕不过去，只能在渲染时修。
#:
#: 怎么找
#: ======
#:
#: 逐列取**整列灰度的中位数**（人物只占一部分行，中位数天然落在背景上），
#: 得到一条"墙面色剖面"。竖缝在剖面上是一个**孤立凹陷**：
#:
#:     dip[x] = (m[x-2] + m[x+2]) / 2 − m[x]      越大越像缝
#:     sym[x] = |m[x-2] − m[x+2]|                  真实物体边缘这里很大
#:
#: ``sym`` 是关键：墙缝两侧是同一面墙（左右几乎一样），而头发边缘、白布
#: 边缘这些**真实轮廓**两侧差得很多，不会被误判。
#:
#: 怎么修
#: ======
#:
#: 只改**同时满足**下面三条的像素：
#:
#: 1. 比两侧插值暗 ≥ 1.5 级（确实是一条暗线）；
#: 2. 两侧亮度差 ≤ 6 级（局部水平方向是平滑的，不是真实轮廓）；
#: 3. 本身是**亮且低饱和**的（墙面 / 白布）—— 头发、皮肤一律不碰。
#:
#: 实测：P12On91c 每帧只改 ~560 个像素（整帧 144 万），头发一根没动。
#:
#: 环境变量：``WDNAI_AVATAR_BG_SEAM_FIX``（0 = 关）。
BG_SEAM_FIX_DEFAULT = 1
#: 判定竖缝的凹陷阈值（中位数剖面上的级差）。
BG_SEAM_DIP_THRESH = 4.0
#: 判定竖缝的对称性阈值（两侧级差上限）。
BG_SEAM_SYM_THRESH = 6.0
#: 竖缝所在列的「墙面占比」下限（低饱和 + 高亮度）。
BG_SEAM_MIN_WALL = 0.10
#: 修补时的门限：比插值暗多少才算暗线、两侧允许差多少、墙面像素的饱和度
#: 与亮度门限。
#:
#: ⚠️ ``MAX_DIP`` 是**安全阀**：墙缝的凹陷只有 4~12 级，而发梢边缘那种
#: 「半个亮像素挨着暗头发」能到 100+ 级 —— 那是真实轮廓，不该修。
BG_SEAM_REPAIR_MIN_DIP = 1.5
BG_SEAM_REPAIR_MAX_DIP = 40.0
BG_SEAM_REPAIR_MAX_SIDE_DIFF = 6.0
BG_SEAM_REPAIR_MAX_SAT = 32
BG_SEAM_REPAIR_MIN_VAL = 110


def _detect_bg_seams(frames, cv2, np):
    """在背景帧里找「墙面细竖缝」所在的列。

    返回 ``[(x0, x1), ...]``（x0..x1 是同一条缝的列范围）。

    判据见 ``BG_SEAM_DIP_THRESH`` 上面那段说明：整列灰度中位数剖面上的
    **孤立凹陷**（``dip`` 大）且**两侧对称**（``sym`` 小）。
    """
    if not frames:
        return []
    # 隔帧取样 + 隔行取样：人物只占一部分行，整列中位数落在背景上；
    # 隔行不影响中位数，却把检测的运算量压到 1/4。
    sample = frames[::max(1, len(frames) // 15)]
    dips, syms, walls = [], [], []
    for im in sample:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)[::4]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[::4]
        wall = ((hsv[:, :, 1] < BG_SEAM_REPAIR_MAX_SAT)
                & (hsv[:, :, 2] > BG_SEAM_REPAIR_MIN_VAL))
        m = np.median(g, axis=0)
        nb = (np.roll(m, 2) + np.roll(m, -2)) * 0.5
        nb[:2] = nb[2:4]
        nb[-2:] = nb[-4:-2]
        dips.append(nb - m)
        syms.append(np.abs(np.roll(m, 2) - np.roll(m, -2)))
        walls.append(wall.mean(axis=0))
    dip = np.median(np.array(dips), axis=0)
    sym = np.median(np.array(syms), axis=0)
    wal = np.median(np.array(walls), axis=0)
    hits = [x for x in range(3, len(dip) - 3)
            if dip[x] >= BG_SEAM_DIP_THRESH
            and sym[x] <= BG_SEAM_SYM_THRESH
            and wal[x] >= BG_SEAM_MIN_WALL]
    groups = []
    for x in hits:
        if groups and x - groups[-1][-1] <= 2:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [(g[0], g[-1]) for g in groups]


def _repair_bg_seams(frames, groups, cv2, np):
    """把背景帧里缝上的暗像素换成两侧插值（见 ``BG_SEAM_FIX_DEFAULT``）。

    * **就地改** —— 150 帧背景各 4.3 MB，复制一份就是 +648 MB 峰值。板子
      只有 8 GB 内存（引擎本身常驻就 ~3.9 GB），不能再多占这一份。
    * 只在**缝所在的那几列**上算 —— 整幅做 HSV 转换要 150 × 4 ms，
      裁成 5 列宽的窄条就几乎不花钱了。
    """
    if not groups:
        return frames
    for im in frames:
        for x0, x1 in groups:
            cols = list(range(x0, x1 + 1))
            # left/right/cur 都是拷贝 —— 后面写回 im 不会影响这里的取值
            left = im[:, [c - 2 for c in cols]].astype(np.float32)
            right = im[:, [c + 2 for c in cols]].astype(np.float32)
            interp = (left + right) * 0.5
            cur = im[:, cols].astype(np.float32)
            dip = interp - cur
            # 墙面判定只在这几列上做（窄条 HSV）
            strip = im[:, x0 - 2:x1 + 3]
            hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
            wall = ((hsv[:, :, 1] < BG_SEAM_REPAIR_MAX_SAT)
                    & (hsv[:, :, 2] > BG_SEAM_REPAIR_MIN_VAL))[:, 2:-2]
            ok = ((dip >= BG_SEAM_REPAIR_MIN_DIP)
                  & (dip <= BG_SEAM_REPAIR_MAX_DIP)
                  & (np.abs(left - right) <= BG_SEAM_REPAIR_MAX_SIDE_DIFF)
                  & wall[:, :, None]).all(axis=2)
            if not ok.any():
                continue
            newcols = np.where(ok[:, :, None], interp, cur).astype(np.uint8)
            for k, c in enumerate(cols):
                im[:, c] = newcols[:, k]
    return frames


def _cache_root() -> Path:
    """**运行时缓存**的根目录 —— 不放模型目录里。

    为什么
    ======

    模型目录（``~/models/Lite-Avatar/``）是**素材**：官方发布内容，带
    SHA256 校验清单，可能被重新下载覆盖。运行时产物（中性解码基准缓存
    之类）往里写会带来三个问题：

    * 素材目录被运行时污染 —— "哪些是素材、哪些是产物" 分不清；
    * 清单校验会因为缓存文件对不上（或者清单里根本没有它们）；
    * 换模型目录 / 重新部署时，得手工分辨哪些能删。

    所以按 XDG 惯例放 ``~/.cache/lite-avatar/``（``XDG_CACHE_HOME``
    优先），可用 ``WDNAI_AVATAR_CACHE_DIR`` 覆盖。
    """
    override = (os.environ.get("WDNAI_AVATAR_CACHE_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "lite-avatar"




class Renderer:
    """LiteAvatar 的 2D 形象渲染器。

    两个网络（**都不再依赖 torch**）：

    * 参考帧编码器 —— 参考帧 → 隐特征（金字塔），numpy / OpenCV 实现
      （``net_encode.npz``）；
    * decoder —— (隐特征, 32 维嘴型参数) → 嘴部图像，**跑在 NPU 上**
      （``net_decode.rknn``）。

    嘴部图像再按 ``face_box.txt`` 给的框贴回背景帧（羽化蒙版）。

    渲染分辨率
    ==========

    原版固定 384×384 —— **这是模型的原生分辨率**（原仓库 ``lite_avatar.py``
    把参考帧 resize 到 384×384 再进 encoder，decoder 输出也是 384×384）。

    现在默认 384×384（``WDNAI_AVATAR_RENDER_SIZE`` 可调）。

    ⚠️ **跑 256 会把模型推出训练分布** —— 实测（同参数、同形象、119 原始
    PyTorch 模型与板端 NPU 两侧一致）：256² 下 decoder 画出来的脸是油画质感，
    **嘴角有黑斑、唇周有黄绿色晕**（用户说的"嘴巴周围花屏"）；384² 下这两样
    明显消失、唇线更锐。

    ⚠️ 384 不是"视觉几乎无差别" —— 之前"256 视觉几乎无差别"的结论是错的。
    同帧同参数 256→384 对照，牙齿区 lapvar 13.6 → 16.9，白牙清晰可辨。

    ⚠️ 但 **decoder 的 RKNN 形状是固化的**（``net_decode.onnx``：
    input [1,64,32,32] / skip [1,32,64,64] / skip2 [1,16,128,128] /
    skip3 [1,3,256,256] → output [1,3,256,256]），要上 384 必须在 119 上
    重建 18 个 ``net_decode.rknn``。encoder 本身支持任意分辨率，不是瓶颈。

    合成后端
    ==========

    嘴部贴回背景这一步可以走两条路：

    * ``gpu``（默认）—— wdnav 的**离屏** OpenGL 合成器：256×256 的嘴部当
      纹理**缩放贴图**进 face_box 矩形（16 抽头 Catmull-Rom 重建滤波），
      贴图第 4 通道当 alpha 做羽化叠加，一步做完。**不需要显示框架**
      （无 X11 / 无 Wayland / 无窗口系统）。
    * ``cpu`` —— 原来的 ``cv2.resize``（双线性）+ numpy 加权混合。

    用 ``WDNAI_AVATAR_COMPOSITE`` 切换（``gpu`` / ``cpu``）。GPU 路径建不
    起来直接抛异常 —— **没有 CPU 兜底**。

    decoder 跑在哪
    =============

    decoder（``net_decode``）占了整条管线的 **89%**，而且是访存密集型的小算子
    串 —— CPU 上只跑得出峰值的 3%，正好是 NPU 的强项。decoder 现在**只有 NPU
    这一条路**：形象目录里的 ``net_decode.rknn``（RKNN2，RK3588 内置 NPU）。

    ================  ==========  ==========
    后端              单帧耗时    相对 CPU
    ================  ==========  ==========
    CPU (TorchScript)  ~95 ms     1×
    NPU (RKNN2 W8A8)  ~28 ms     **3.4×**
    ================  ==========  ==========

    NPU 模型的量化精度是 cos=0.99985 / PSNR=45 dB（相对 fp32），肉眼无差。

    ⚠️ **没有 CPU 兜底**：
      * 形象目录里没有 ``net_decode.rknn`` → 直接报错，不偷偷换成 CPU；
      * NPU 加载失败 / 推理失败 → 直接抛异常，整段作业失败。

    ``bs_proj``（32 维嘴型参数 → 256 维 AdaIN gamma/beta，0.07 MFLOP）
    在 CPU 上算 —— 用 numpy 实现（``bs_proj.npz``）。
    decoder 本体 100% 在 NPU 上跑。
    """

    def __init__(self, avatar_dir: Path, size: int = 0,
                 on_progress: Optional[Any] = None) -> None:
        import cv2
        import numpy as np

        self.cv2 = cv2
        self.np = np
        #: 进度回调 ``callable(dict)`` —— 渲染时每几帧调一次。
        #: 原实现在引擎进程里往 stdout 写 JSON 行；搬进 SDK 后改成回调
        #: （worker 的 stdout 是 RPC 协议通道，不能占用）。
        self.on_progress = on_progress
        self.avatar_dir = avatar_dir
        # **渲染分辨率** —— decoder 出图多大。
        #
        # encoder / decoder 都是全卷积的，换分辨率**不用改模型**，只是隐特征的
        # 空间尺寸变了（256→32²、384→48²、512→64²），所以 RKNN 要按对应
        # shape 重建（见 ``_load_npu`` 的模型文件名规则）。
        #
        # 默认 **256**：稳态渲染 8.2s/171 帧。384 档嘴部锐度 +14%、512 档
        # +49~79%，但渲染要 14.9s / 28.5s —— 收益不抵等待，先跑 256。
        #
        # ⚠️ 形象目录里必须有**对应档位**的模型文件
        # （``net_decode.rknn`` / ``net_decode_384.rknn`` / ``net_decode_512.rknn``）。
        # ⚠️ **384 是模型的原生分辨率**（原仓库 LiteAvatar 的
        # ``lite_avatar.py`` 把参考帧 resize 到 384×384 再进 encoder，
        # decoder 输出也是 384×384）。
        #
        # 跑 256 会把模型推出训练分布：输出的脸变成油画质感，**嘴角出现
        # 黑斑、唇周出现黄绿色晕**（用户说的"嘴巴周围花屏"）。实测
        # 同一批参数、同一张脸：384 档嘴角干净、唇线锐利；256 档两边都有。
        #
        # 代价：decoder 慢 ~1.8 倍（256 → 384）。app 里的「15 fps 更快」
        # 档位下，384@15fps 与 256@30fps 的渲染耗时基本持平。
        self.size = int(size or os.environ.get("WDNAI_AVATAR_RENDER_SIZE") or 384)

        #: 参考帧编码器 —— ``net_encode.pt`` 的 numpy 等价实现
        #: （权重在 ``net_encode.npz``）。**零 torch**。
        self.encoder = RefFrameEncoder.from_npz(avatar_dir / "net_encode.npz")
        #: AdaIN 调制信号的投影（32 维嘴型参数 → 256 维 gamma/beta）。
        #: 只取这一个子模块 —— decoder 本体不用 CPU 算。
        #: 同样是 numpy 等价实现（权重在 ``bs_proj.npz``）。
        self.bs_proj = BsProj.from_npz(avatar_dir / "bs_proj.npz")
        self.neutral = np.load(str(avatar_dir / "neutral_pose.npy")).astype(np.float32)

        #: 帧输出目录（``render()`` 调用时设置）—— ``_write_frame`` 用它落盘。
        self._out_dir: Optional[Path] = None

        # 嘴部区域 + 羽化蒙版
        # ⚠️ **必须在背景帧之前读** —— 剔除闭眼帧要用人脸框的上边缘定位眼睛带。
        y1, y2, x1, x2 = (int(v) for v in
                          (avatar_dir / "face_box.txt").read_text().split())
        self.y1, self.y2, self.x1, self.x2 = y1, y2, x1, x2

        #: 剔除「闭眼」背景帧 —— 见 ``EYE_KEEP_DEFAULT``。
        self.eye_keep_on = (os.environ.get("WDNAI_AVATAR_EYE_KEEP")
                            or str(EYE_KEEP_DEFAULT)).strip() != "0"

        # 背景视频帧
        self.bg_frames: list = []
        cap = cv2.VideoCapture(str(avatar_dir / "bg_video.mp4"))
        while True:
            ret, img = cap.read()
            if not ret:
                break
            self.bg_frames.append(img)
        cap.release()
        if not self.bg_frames:
            raise RuntimeError("背景视频没有读到帧: {}".format(avatar_dir / "bg_video.mp4"))
        # 原版把 bg_frame_cnt 写死成 150（``load_data_sync(..., bg_frame_cnt=150)``），
        # 并且只加载前 150 个参考帧。20250612 那批形象的 bg_video.mp4 / ref_frames
        # 是 300 帧 —— 这里跟原版一样截到 150，渲染耗时和内存才跟其它形象一致。
        self.bg_count = min(BG_FRAME_COUNT, len(self.bg_frames))
        self.bg_frames = self.bg_frames[:self.bg_count]
        #: 背景帧的**原始索引**（剔除闭眼帧后不再是 0..n-1 连续）——
        #: 参考帧按这个索引取（``ref_frames_bg/ref_%05d.jpg`` 的编号 = bg 帧号）。
        self.bg_keep: list = list(range(self.bg_count))
        self.bg_keep_sig = "all"
        if self.eye_keep_on:
            start = self._eye_lead_closed(avatar_dir, self.bg_count)
            if start > 0:
                self.bg_keep = list(range(start, self.bg_count))
                self.bg_frames = self.bg_frames[start:]
                self.bg_count = len(self.bg_frames)
                self.bg_keep_sig = hashlib.sha1(
                    ",".join(str(i) for i in self.bg_keep).encode("utf-8")).hexdigest()[:8]
                log("跳过前导闭眼段：保留 {}/{} 帧（原始索引 {}..{}）".format(
                    self.bg_count, len(self.bg_keep), self.bg_keep[0], self.bg_keep[-1]))
        #: 输出帧的尺寸（背景帧的尺寸，1920×890）—— 调用方要拿它填
        #: VideoAttachment 的 width/height。
        self.frame_height = int(self.bg_frames[0].shape[0])
        self.frame_width = int(self.bg_frames[0].shape[1])

        # **墙缝修补** —— 官方素材的墙面上有一道细竖缝，正好在人像头发右边
        # （用户报的"图像右侧、头发边上有一条竖线"）。素材 md5 跟画廊官方包
        # 一致，换素材绕不过去，只能在这里修。
        #
        # 只动「亮且低饱和」（墙面/白布）里「比两侧插值暗、且两侧本身接近」
        # 的像素 —— 头发、皮肤、真实物体轮廓一律不碰。
        self.bg_seam_fix = (os.environ.get("WDNAI_AVATAR_BG_SEAM_FIX")
                            or str(BG_SEAM_FIX_DEFAULT)).strip() != "0"
        if self.bg_seam_fix:
            seams = _detect_bg_seams(self.bg_frames, cv2, np)
            if seams:
                self.bg_frames = _repair_bg_seams(self.bg_frames, seams, cv2, np)
                log("背景墙缝修补：{} 条竖缝 {}".format(
                    len(seams),
                    " ".join("x{}-{}".format(a, b) for a, b in seams)))

        # 嘴部区域 + 羽化蒙版
        # ⚠️ **必须在背景帧之前读** —— 剔除闭眼帧要用人脸框的上边缘定位眼睛带。
        mask = (np.ones((y2 - y1, x2 - x1, 3)) * 255).astype(np.uint8)
        mask[10:-10, 10:-10, :] *= 0
        mask = cv2.GaussianBlur(mask, (21, 21), 15)
        self.merge_mask = mask.astype(np.float32) / 255.0

        # 合成后端：``gpu`` = wdnav 离屏 OpenGL（缩放贴图 + 羽化叠加），
        # ``cpu`` = cv2.resize + numpy 加权混合。
        #
        # ⚠️ GPU 路径建不起来就抛异常 —— **没有 CPU 兜底**。
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from .composite import build_compositor       # noqa: PLC0415

        self.compositor = build_compositor(
            self.x2 - self.x1, self.y2 - self.y1,
            src_size=self.size, merge_mask=self.merge_mask)

        # 嘴部蒙版的参数（**构造时**读环境变量 —— 引擎常驻，要能按实例切）。
        self.mouth_mask = (os.environ.get("WDNAI_AVATAR_MOUTH_MASK")
                           or str(MOUTH_MASK_DEFAULT)).strip() != "0"
        self.mouth_mode = (os.environ.get("WDNAI_AVATAR_MOUTH_MODE")
                           or MOUTH_MODE_DEFAULT).strip().lower()
        if self.mouth_mode not in ("blob", "lp", "thr"):
            raise ValueError(
                "WDNAI_AVATAR_MOUTH_MODE 只支持 'blob' / 'lp' / 'thr'，当前是 {!r}".format(
                    self.mouth_mode))
        self.mouth_preblur = int(os.environ.get("WDNAI_AVATAR_MOUTH_PREBLUR")
                                or MOUTH_PREBLUR_DEFAULT)
        self.mouth_preblur_sigma = float(
            os.environ.get("WDNAI_AVATAR_MOUTH_PREBLUR_SIGMA")
            or MOUTH_PREBLUR_SIGMA_DEFAULT)
        self.mouth_diff_lo = int(os.environ.get("WDNAI_AVATAR_MOUTH_DIFF_LO")
                                 or MOUTH_DIFF_LO_DEFAULT)
        self.mouth_diff_hi = int(os.environ.get("WDNAI_AVATAR_MOUTH_DIFF_HI")
                                 or MOUTH_DIFF_HI_DEFAULT)
        self.mouth_blob_open = int(os.environ.get("WDNAI_AVATAR_MOUTH_BLOB_OPEN")
                                   or MOUTH_BLOB_OPEN_DEFAULT)
        self.mouth_blur = int(os.environ.get("WDNAI_AVATAR_MOUTH_BLUR")
                              or MOUTH_MASK_BLUR_DEFAULT)
        self.mouth_sigma = float(os.environ.get("WDNAI_AVATAR_MOUTH_SIGMA")
                                 or MOUTH_MASK_SIGMA_DEFAULT)
        # 嘴部 ROI（贴图蒙版的硬约束）—— 见 ``MOUTH_ROI_DEFAULT`` 的说明。
        self.mouth_roi_on = (os.environ.get("WDNAI_AVATAR_MOUTH_ROI")
                             or str(MOUTH_ROI_DEFAULT)).strip() != "0"
        self.mouth_roi_t = int(os.environ.get("WDNAI_AVATAR_MOUTH_ROI_T")
                               or MOUTH_ROI_DIFF_T)
        self.mouth_roi_dilate = int(os.environ.get("WDNAI_AVATAR_MOUTH_ROI_DILATE")
                                    or MOUTH_ROI_DILATE)
        #: 嘴部 ROI 的**羽化半径**（σ，canvas 像素）—— 见 ``MOUTH_ROI_FEATHER``。
        self.mouth_roi_feather = float(os.environ.get("WDNAI_AVATAR_ROI_FEATHER")
                                       or MOUTH_ROI_FEATHER)
        #: 逐帧「口腔 ROI」开关 —— 见 ``MOUTH_CAVITY_DEFAULT``。
        self.mouth_cavity_on = (os.environ.get("WDNAI_AVATAR_MOUTH_CAVITY")
                                or str(MOUTH_CAVITY_DEFAULT)).strip() != "0"
        self.mouth_cavity_dark = int(os.environ.get("WDNAI_AVATAR_MOUTH_CAVITY_DARK")
                                     or MOUTH_CAVITY_DARK)
        self.mouth_cavity_delta = int(os.environ.get("WDNAI_AVATAR_MOUTH_CAVITY_DELTA")
                                      or MOUTH_CAVITY_DELTA)
        self.mouth_cavity_dilate = int(os.environ.get("WDNAI_AVATAR_MOUTH_CAVITY_DILATE")
                                       or MOUTH_CAVITY_DILATE)
        self.mouth_cavity_min_area = int(os.environ.get("WDNAI_AVATAR_MOUTH_CAVITY_MIN_AREA")
                                         or MOUTH_CAVITY_MIN_AREA)
        #: 蒙版里小于这个面积的连通块直接丢掉（耳朵/鼻孔那种零碎响应）
        self.mouth_min_area = int(os.environ.get("WDNAI_AVATAR_MOUTH_MIN_AREA")
                                  or MOUTH_MIN_AREA_DEFAULT)
        #: 嘴部 ROI（canvas 尺寸 uint8 0/255）—— 加载时算一次。
        self.mouth_roi = None
        #: 嘴部 ROI 的**羽化版**（uint8 0..255，边界是软过渡）——
        #: 蒙版裁剪必须用它，用二值版会在嘴缘留一条阶梯状硬边。
        self.mouth_roi_soft = None

        # 照片色彩校正的参数（构造时读环境变量）。
        self.color_corr = (os.environ.get("WDNAI_AVATAR_COLOR_CORR")
                           or str(COLOR_CORR_DEFAULT)).strip() != "0"
        self.color_corr_lo = float(os.environ.get("WDNAI_AVATAR_COLOR_CORR_LO")
                                   or COLOR_CORR_GAIN_LO_DEFAULT)
        self.color_corr_hi = float(os.environ.get("WDNAI_AVATAR_COLOR_CORR_HI")
                                   or COLOR_CORR_GAIN_HI_DEFAULT)
        self.color_corr_sigma = float(os.environ.get("WDNAI_AVATAR_COLOR_CORR_SIGMA")
                                      or (MOUTH_PREBLUR_SIGMA_DEFAULT / 2.0))
        #: 增益图的**分子**用哪套源图 —— 见 ``COLOR_CORR_SRC_DEFAULT`` 的说明。
        #: ``bg`` = 同源背景裁剪（嘴部状态与中性基准一致，默认）；
        #: ``ref`` = 官方参考帧（旧行为）。
        self.color_corr_src = (os.environ.get("WDNAI_AVATAR_COLOR_CORR_SRC")
                               or COLOR_CORR_SRC_DEFAULT).strip().lower()
        if self.color_corr_src not in ("bg", "ref"):
            raise ValueError(
                "WDNAI_AVATAR_COLOR_CORR_SRC 只支持 'bg' / 'ref'，当前是 {!r}".format(
                    self.color_corr_src))
        #: 嘴型参数的**补偿倍数**（同源 latent 下嘴张得小，用它补幅度）。
        #: 1.0 = 不补偿（默认）。
        self.mouth_gain = float(os.environ.get("WDNAI_AVATAR_MOUTH_GAIN") or 1.0)

        # 参考帧 → 隐特征（一次算好，之后复用）
        #
        # ⚠️ **参考帧必须和背景视频同源**。官方素材包里 ref_frames/ 是**另一段
        # 视频**按同样 face_box 裁的 —— 贴图的脸和背景的头颈对不上，边界出现
        # 接缝亮线、脸的边缘出现双轮廓。引擎按帧号配对（ref_latents[bg_id] ↔
        # bg 帧 bg_id），所以同源才是设计意图。
        #
        # ``ref_frames_bg/`` 是从 bg_video.mp4 重裁的**同源**参考帧 —— 缺失时
        # 引擎会自己重裁一份（见 ``_gen_ref_frames_bg``）。官方 ref_frames/
        # （另一段视频裁的，不同源）已在下载时丢弃。
        # 实测接缝环 p99 20.7 → 8.7、max 91 → 35，脸部内部不变。
        #
        # ⚠️ 隐特征按 **NHWC** 存（RKNN 的 4D 输入布局）—— NPU 路径可以直接
        # 零拷贝喂进去，每帧省掉一次 2.5 MB 的转置。
        # 显式覆盖参考帧目录（``ref_frames`` / ``ref_frames_bg`` / 任意目录名）——
        # A/B 对比和临时回退用。
        #
        # ⚠️⚠️ **latent 默认用同源 ``ref_frames_bg/``**，不是官方 ``ref_frames/``。
        #
        # 曾经的结论是反的（2026-11-30 订正）：当时只用 ``P17CcHqX4clKDXK3O_iFMR8A``
        # 一个形象量过「口腔暗像素」，得出「官方 ref 幅度 4249~4985 vs 同源
        # 2402~3209 ⇒ 官方 ref 更好」。**18 个形象全量实测后这个结论不成立**
        # —— 官方 ref 只在个别形象上更好，多数形象反而**压制**幅度：
        #
        # ==========================  ==========  ==========
        # 形象                          官方 ref     同源 bg
        # ==========================  ==========  ==========
        # P1-64AzfrJY037WpS69RiUMw        356        **3174**
        # P1-aEYbtyyVpaMF2dSSpMxCw        729       **17754**
        # P1CgOolwJwkGaZLu3BDN6S_w        495        **5309**
        # P1VNnC7-CkyhEXGujcILIlZA       1692        **4701**
        # P17CcHqX4clKDXK3O_iFMR8A       1778         1831
        # ==========================  ==========  ==========
        #
        # 真正的原因是**几何**：decoder 重绘的嘴必须和背景帧的嘴在**同一个位置**。
        # 官方 ref 是另一次拍摄，嘴的位置/状态跟 bg 视频对不上 ⇒ 贴回去是
        # **双层嘴**（背景闭着的唇 + 贴图张开的唇，上下错开一截）。
        # 同源 ref 是 bg 视频同一时刻裁的 ⇒ 几何完全对齐。
        #
        # 实测 18 个形象的纵向错位（贴图 vs 背景，canvas 像素）：
        # 官方 ref **−0.1 ~ −8.1 px**，同源 **全部 ≤ 0.6 px**。
        #
        # ⚠️ 但**嘴部 ROI 的定位源仍用官方 ref** —— 它的定位信号是「官方 ref
        # （嘴张开）− 同源 bg 裁剪（嘴闭合）」的差异，用同源图就是自己减自己
        # ⇒ ROI 退化成先验矩形 ⇒ 蒙版放行到下巴 ⇒ 贴出方形亮斑。
        # ⇒ **latent 源与 ROI 源必须分开**（见下面）。
        #
        # ⚠️ 官方 ``ref_frames/`` 和 ``bg_video.mp4`` **不是同一段素材** ——
        # 实测同号脸块 MAE：官方 7.2 vs 同源重裁 0.45（JPEG 噪声级），
        # 官方那张的嘴是**张开/说话**的，背景视频里常常是**闭合**的。
        #
        # ⇒ 三套素材**各管一件事**，不能互相替代：
        #
        # * **隐特征（latent）** 默认用**同源** ``ref_frames_bg/`` —— 几何最准
        #   （错位 ≤ 0.4 px；官方 ref 是 −0.1 ~ −8.1 px）。
        #   例外：bg 素材全程闭嘴的形象，同源 latent 的 AdaIN 先验偏「闭嘴」⇒
        #   嘴型参数推不开 ⇒ 逐形象覆盖成官方（见 ``MOUTH_LATENT_OFFICIAL``）。
        #   ⚠️ 旧结论「latent 必须同源，否则双层嘴」**曾经对过**（那时 ROI 是
        #   「官方 ref − bg」的差异块，把下颌位移也圈进去了）。ROI 改成
        #   **decoder 自己的口腔**之后，双层嘴的根因消失 —— 上唇暗线、
        #   下唇硬边暗斑全部没有了。
        # * **嘴部 ROI** 用 **decoder 自己的口腔**（逐帧，见
        #   ``MOUTH_CAVITY_DEFAULT``）—— 静态的「官方 ref − bg」差异块只作
        #   嘴没张开时的兜底。
        # * **增益图的分子** 用同源 bg 裁剪 —— 要的是「嘴部状态跟中性基准
        #   一致」（都闭合），比值才不是垃圾（见 ``COLOR_CORR_SRC_DEFAULT``）。
        #
        # 换句话说：**latent / ROI / 增益图**三者的来源各自独立。
        forced = (os.environ.get("WDNAI_AVATAR_REF_DIR") or "").strip()
        official_dir = avatar_dir / "ref_frames"
        bg_ref_dir = avatar_dir / "ref_frames_bg"
        have_official = official_dir.is_dir() and any(official_dir.glob("ref_*.jpg"))

        # ---- latent 源：默认**官方** ref_frames（官方口径） ---- #
        #
        # 官方 demo（``/datasets/lite-avatar/lite_avatar.py`` 的 ``load_data``）：
        #
        #     for ii in range(bg_frame_cnt):
        #         img = cv2.imread(f'{data_dir}/ref_frames/ref_{ii:05d}.jpg')
        #         self.ref_img_list.append(self.encoder(img))
        #
        # ⇒ **就是官方 ``ref_frames/``**，按序号取前 ``bg_frame_cnt`` 张，
        # 推理时 ``ref_img_list[bg_frame_id]`` 与背景帧**按索引**配对。
        #
        # ⚠️ **官方素材里 ref_frames 与 bg_video 本就不是同源的**
        # （实测官方 sample_data：j−i 中位 +32、最小平均差仍 25 级 ⇒ 找不出
        # 任何一帧能对上）—— 官方就是拿「另一段素材的参考帧」当 latent 用的。
        # 我们本地 18 个形象的 ``bg_video.mp4`` / ``ref_frames/`` 与官方包
        # **md5 完全一致** ⇒ 之前怀疑的「素材被改过」可以排除。
        #
        # ⇒ 官方口径下 **latent = 官方 ref_frames**，不做同源替换。
        #
        # ``WDNAI_AVATAR_LATENT_SRC=bg`` 保留**同源重裁**（``ref_frames_bg/``）
        # 作 A/B 对照 —— 那是 2026-11-30 的「latent 必须同源」结论所依赖的
        # 路径，现在已被官方口径推翻。
        latent_src = (os.environ.get("WDNAI_AVATAR_LATENT_SRC") or "ref").strip().lower()
        if forced:
            ref_dir = avatar_dir / forced
            ref_source = "forced:" + forced
        elif latent_src == "ref":
            if have_official:
                ref_dir = official_dir
                ref_source = "official"
            elif bg_ref_dir.is_dir() and any(bg_ref_dir.glob("ref_*.jpg")):
                ref_dir = bg_ref_dir
                ref_source = "bg"
            else:
                ref_dir = official_dir
                ref_source = "official"
        else:
            # 同源（A/B 对照用）；没有就现生成一份（同源 = 从 bg_video 重裁）。
            have_bg = bg_ref_dir.is_dir() and any(bg_ref_dir.glob("ref_*.jpg"))
            if not have_bg:
                generated = self._gen_ref_frames_bg(avatar_dir, bg_ref_dir)
                have_bg = generated and any(bg_ref_dir.glob("ref_*.jpg"))
            if have_bg:
                ref_dir = bg_ref_dir
                ref_source = "bg"
            elif have_official:
                ref_dir = official_dir
                ref_source = "official"
            else:
                raise RuntimeError(
                    "形象 {} 没有可用的参考帧（既没有 ref_frames_bg/，"
                    "也没法从 bg_video.mp4 重裁）".format(avatar_dir.name))

        # ---- ROI 源：默认官方 ref（张嘴的差异能把嘴定位出来） ---- #
        roi_src = (os.environ.get("WDNAI_AVATAR_ROI_SRC") or "ref").strip().lower()
        if roi_src == "bg":
            roi_dir = bg_ref_dir
        elif have_official:
            roi_dir = official_dir
        else:
            roi_dir = ref_dir
        self.roi_source = roi_dir.name
        #: 参考帧来源 —— 参与中性基准缓存的 hash（换来源 ⇒ 缓存自动失效）。
        self.ref_source = ref_source
        log("参考帧来源：{}（{}）".format(ref_source, ref_dir.name))
        # ⚠️ **按序号取前 N 张**（官方口径）—— 官方 ``load_data`` 就是
        # ``for ii in range(bg_frame_cnt): ref_{ii:05d}.jpg``，推理时
        # ``ref_img_list[bg_frame_id]`` 按**位置**与背景帧配对。
        #
        # ⚠️⚠️ **跳过了前导闭眼段时，参考帧要同步偏移同样的帧数** ——
        # 否则 ``ref[j]``（内容约等于 bg[j+δ]）配到的背景变成 bg[j+skip+δ]，
        # 相对错位被放大 skip 帧 ⇒ decoder 画的脸型和背景的脸型对不上。
        # 同步偏移后，相对错位 δ **保持不变**（和没跳过时一样）。
        _skip = self.bg_keep[0] if self.bg_keep else 0
        _all_ref = sorted(ref_dir.glob("ref_*.jpg"))
        ref_files = _all_ref[_skip:_skip + self.bg_count]
        if len(ref_files) < self.bg_count:
            # 参考帧不够（素材不齐）⇒ 退回从头取。
            ref_files = _all_ref[:self.bg_count]
        if not ref_files:
            raise RuntimeError(
                "形象 {} 没有可用参考帧（{} 为空）—— 需要 bg_video.mp4 才能重裁同源参考帧".format(
                    avatar_dir.name, ref_dir))
        self.ref_latents: list = []
        #: 参考帧的 256×256 RGB 原图（和编码器输入完全一致）——
        #: 用来算"生成图 vs 源图"的差异图 → 嘴部蒙版（见 ``_mouth_alpha``）。
        self.ref_src: list = []
        t0 = time.time()
        for path in ref_files:
            img = cv2.cvtColor(cv2.imread(str(path))[:, :, 0:3], cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            self.ref_src.append(img)
            # 参考帧编码器（numpy / OpenCV 等价实现）—— 直接吃 uint8 RGB。
            lat = self.encoder.encode(img)
            self.ref_latents.append(lat)

        # ---- ROI 源的原图（嘴部定位用） ---- #
        #
        # ⚠️ **官方口径下这一整套都不需要** —— 官方是整张脸按 ``merge_mask``
        # 替换，没有嘴部 ROI、没有口腔 ROI、没有羽化。
        # ⇒ 默认**不加载**（150 张 384² RGB = 66 MB 常驻，省掉）。
        # 只有开了 ``WDNAI_AVATAR_MOUTH_ROI`` / ``WDNAI_AVATAR_MOUTH_MASK``
        # 这类 A/B 对照开关时才构建。
        self.roi_src: list = []
        if self.mouth_roi_on or self.mouth_mask or self.color_corr:
            if roi_dir != ref_dir:
                roi_files = sorted(roi_dir.glob("ref_*.jpg"))[_skip:_skip + self.bg_count]
                for path in roi_files:
                    img = cv2.imread(str(path))
                    if img is None:
                        continue
                    img = cv2.cvtColor(img[:, :, 0:3], cv2.COLOR_BGR2RGB)
                    self.roi_src.append(
                        cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR))
            if not self.roi_src:
                # 没有独立的 ROI 源（或者它就是 latent 源）⇒ 退而用 latent 的原图。
                self.roi_src = self.ref_src
            else:
                log("嘴部 ROI 定位源：{}（与 latent 源分开）".format(roi_dir.name))

        # decoder 的 NPU 后端 —— **唯一一条路**，加载失败直接抛异常。
        #
        # ⚠️ 放在最后加载：前面任何一步失败都不会留下悬空的 NPU 上下文
        # （``__init__`` 抛异常时没人会来调 ``close()``）。
        # **Parallel decoding** -- extra RKNN contexts, one per NPU core.
        # See ``DEC_THREADS_DEFAULT``.
        #
        # The contexts come from the pool first: they are cheap (~37 MB each)
        # compared with the material (1.6 GB), and reusing them saves ~1.6 s
        # of ``rknn_init`` per job. See ``_take_decoders``.
        self.dec_threads = max(1, int(os.environ.get("WDNAI_AVATAR_DEC_THREADS")
                                     or DEC_THREADS_DEFAULT))
        self.decoders = _take_decoders(
            avatar_dir, self.size, self.dec_threads,
            lambda: self._load_npu(avatar_dir),
        )
        self.npu = self.decoders[0]

        # **中性基准** —— 每个背景帧用中性嘴型解一次，缓存下来。
        #
        # 这是嘴部蒙版的**基准**：``|dec(当前参数) − dec(中性参数)|``
        # 只剩下"嘴型变化"，decoder 重绘脸缘/唇周的**走样误差被抵消**
        # （那部分误差在两张解码图里是共有的）。
        #
        # 代价：每个形象加载时多 150 次 NPU 推理（256 档 ~4 s、384 档 ~10 s）。
        # → **落盘缓存**：中性解的结果只跟（形象, 分辨率, 参考帧）有关，跟
        # 这次作业无关，所以存成 JPEG 复用（150 张 384² 的 JPEG ≈ 6 MB）。
        # 命中缓存时加载只要 ~0.2 s，省掉 384 档那 10 秒。
        #
        # 常驻内存：150 张 256² RGB = 29 MB；150 张 384² RGB = 66 MB。
        #
        # ⚠️ **官方口径下完全不需要中性基准** —— 它只是「嘴部蒙版」和「增益图」
        # 的输入，而这两样官方都没有 ⇒ 默认**不算**（省 150 次 NPU 推理，
        # 384 档约 10 s/形象）。要跑 A/B 对照时才构建。
        self.neu_tex: list = []
        if self.mouth_mask or self.color_corr or self.mouth_cavity_on:
            neu_param = self.bs_proj(self.neutral.reshape(1, -1))
            self.neu_tex = self._load_or_build_neutral(
                avatar_dir, neu_param, len(self.ref_latents))

        # **嘴部 ROI** —— 贴图蒙版的硬约束（见 ``MOUTH_ROI_DEFAULT`` 的说明）。
        #
        # 必须在参考帧和背景帧都就绪之后算：它比的是「参考帧 vs 同源背景裁剪」。
        # 也要**排在增益图之前** —— 增益图的状态一致性自检要用这张蒙版。
        self.mouth_roi = self._build_mouth_roi() if self.mouth_roi_on else None
        # 羽化版 —— 贴图蒙版裁剪用它（见 ``MOUTH_ROI_FEATHER``）。
        self.mouth_roi_soft = self._feather_roi(self.mouth_roi)

        # **照片色彩校正的增益图** —— 静态（每帧一张），加载时算好。
        # ⚠️ 默认关（官方无此步骤）。
        self.color_gain = self._build_color_gain() if self.color_corr else []

        log("渲染器就绪：{} 个参考帧（{}×{}），decoder=NPU，用时 {:.1f}s".format(
            len(self.ref_latents), self.size, self.size, time.time() - t0))

    def _eye_lead_closed(self, avatar_dir: Path, n_frames: int):
        """跳过素材开头「人还没进入状态」的闭眼段 —— 返回起始帧号。

        查 ``EYE_LEAD_CLOSED`` 白名单（人工逐帧确认过的），或环境变量
        ``WDNAI_AVATAR_EYE_START`` 强制指定。没有就返回 0（= 不用跳）。
        """
        forced = (os.environ.get("WDNAI_AVATAR_EYE_START") or "").strip()
        if forced:
            try:
                start = max(0, int(forced))
            except ValueError:
                start = 0
            if start:
                log("形象 {}：按环境变量从第 {} 帧开始取背景".format(
                    avatar_dir.name, start))
                return min(start, max(0, n_frames - 1))
            return 0
        start = EYE_LEAD_CLOSED.get(avatar_dir.name, 0)
        if not start:
            return 0
        if start >= n_frames:
            log("形象 {}：前导闭眼段起点 {} 超出素材帧数 {} —— 忽略".format(
                avatar_dir.name, start, n_frames))
            return 0
        log("形象 {}：跳过前 {} 帧（前导闭眼段）".format(avatar_dir.name, start))
        return start

    def _build_mouth_roi(self):
        """算嘴部 ROI 蒙版（canvas 尺寸 uint8 0/255）—— 没有就返回 None。

        信号：``|官方 ref − 同源 bg 裁剪|`` 的跨帧平均。

        两张都是**真照片**、按同一个 ``face_box`` 裁、几何对齐，差异最大的
        地方就是嘴（官方 ref 张着嘴说话、bg 视频里嘴闭着）。关键在于
        **没有 decoder 的重绘误差**，所以下颌那条高对比边缘不会产生假响应
        —— 而「|生成图 − 中性图|」这个信号下颌是**净变亮**的。

        跨帧平均 → 低通 → 阈值 → 连通块 → 取**离嘴部先验最近**的那块。

        ⚠️ 用的是 ``self.roi_src``（ROI 定位源），**不是** ``self.ref_src``
        （latent 源）。latent 若也用同源图，这两张就是同一批像素 ⇒ 差异
        恒 0 ⇒ ROI 退化成先验矩形 ⇒ 蒙版放行到下巴 ⇒ 贴出方形亮斑。
        """
        cv2 = self.cv2
        np = self.np
        n = len(self.roi_src)
        size = self.size
        if not n or not self.bg_frames:
            return None

        acc = np.zeros((size, size), np.float32)
        used = 0
        step = max(1, n // 30)
        for i in range(0, n, step):
            if i >= len(self.bg_frames):
                break
            crop = self.bg_frames[i][self.y1:self.y2, self.x1:self.x2]
            if crop.size == 0:
                continue
            # 背景是 BGR、参考帧是 RGB → 转成同一通道序再比
            bg = cv2.resize(crop[:, :, ::-1], (size, size), interpolation=cv2.INTER_AREA)
            ref = self.roi_src[i]
            acc += np.abs(ref.astype(np.int16) - bg.astype(np.int16)).max(axis=2).astype(np.float32)
            used += 1
        if not used:
            return None
        acc /= used

        lp = cv2.GaussianBlur(acc, (21, 21), 6.0)
        binary = (lp > self.mouth_roi_t).astype(np.uint8)
        if not binary.any():
            log("嘴部 ROI：信号太弱（max {:.1f}），退回先验矩形".format(float(lp.max())))
            return self._mouth_roi_fallback()

        ncc, lab, st, cent = cv2.connectedComponentsWithStats(binary, 8)
        px = MOUTH_ROI_PRIOR_X * size
        py = MOUTH_ROI_PRIOR_Y * size
        best = None
        for k in range(1, ncc):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < MOUTH_ROI_MIN_AREA:
                continue
            cx = cent[k][0] / size
            cy = cent[k][1] / size
            # 只看「先验带」里的块：嘴一定在脸框的中上部，
            # 下颌/脖子/背景那些大块一律排除（它们的质心在 0.72 以下）。
            if not (MOUTH_ROI_BAND_X0 <= cx <= MOUTH_ROI_BAND_X1):
                continue
            if not (MOUTH_ROI_BAND_Y0 <= cy <= MOUTH_ROI_BAND_Y1):
                continue
            # 带里可能还剩几块（例如下颌上沿的一小条）——取**质心最靠上**
            # 的那块：嘴永远比那些东西高。
            if best is None or cy < cent[best][1] / size:
                best = k
        if best is None:
            log("嘴部 ROI：先验带里找不到像嘴的连通块，退回先验矩形")
            return self._mouth_roi_fallback()

        area = int(st[best, cv2.CC_STAT_AREA])
        x = int(st[best, cv2.CC_STAT_LEFT])
        y = int(st[best, cv2.CC_STAT_TOP])
        w = int(st[best, cv2.CC_STAT_WIDTH])
        h = int(st[best, cv2.CC_STAT_HEIGHT])

        # 用**连通块本身的形状**（填实），不是它的包围盒。
        #
        # 包围盒是方的，右下角会带进一小块下颌 —— 正好是成片上那个
        # 「小白三角」的来源（脸框坐标 x354..381 y209..233）。
        # 块本身的形状是一张「嘴」，右下角自然没有那块。
        block = (lab == best).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(block, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi = np.zeros((size, size), np.uint8)
        cv2.drawContours(roi, cnts, -1, 255, thickness=cv2.FILLED)
        if self.mouth_roi_dilate > 0:
            k = self.mouth_roi_dilate
            roi = cv2.dilate(roi, np.ones((k, k), np.uint8))
        log("嘴部 ROI：块面积 {}  x {}..{}  y {}..{}  膨胀 {} → 覆盖 {:.1f}%".format(
            area, x, x + w, y, y + h, self.mouth_roi_dilate,
            100.0 * float((roi > 0).mean())))
        return roi

    def _mouth_roi_fallback(self):
        """嘴部 ROI 的兜底：按先验比例画一个矩形。

        18 个官方形象实测的嘴部相对范围（canvas 坐标）：
        ``x 0.25..0.78`` / ``y 0.31..0.71``，嘴部中心 ``x 0.50`` / ``y 0.54``。
        """
        cv2 = self.cv2
        np = self.np
        size = self.size
        x0, x1, y0, y1 = MOUTH_ROI_FALLBACK
        roi = np.zeros((size, size), np.uint8)
        roi[int(y0 * size):int(y1 * size), int(x0 * size):int(x1 * size)] = 255
        if self.mouth_roi_dilate > 0:
            k = self.mouth_roi_dilate
            roi = cv2.dilate(roi, np.ones((k, k), np.uint8))
        log("嘴部 ROI：使用先验矩形 x {:.2f}..{:.2f}  y {:.2f}..{:.2f}".format(
            x0, x1, y0, y1))
        return roi

    def _cavity_roi(self, mouth_rgb, bg_id):
        """**逐帧的嘴部 ROI** —— decoder 自己「刚张开的口腔」。

        判据:当前解里**比中性解突然变暗**的那块 —— 那就是嘴巴张开露出的口腔。
        ⇒ **同源**(同一份 latent)、**逐帧**、**精确**。

        为什么必须用它(而不是「官方 ref − bg」的差异块):
        * 差异块里混着**下颌下移**(张嘴时下巴真的往下走)⇒ 一路拖到下巴 ⇒
          蒙版把下巴也贴上去 ⇒ **下唇下面一块硬边暗斑**;
        * 差异块的**大小**取决于官方素材嘴张得多开 ⇒ 官方素材嘴只微张的形象
          差异块很小 ⇒ 把张开的嘴整个剪掉 ⇒ **嘴巴张不开**。

        返回羽化后的 ROI(uint8 0..255);嘴没张开(找不到口腔)时返回 ``None``
        —— 调用方回落到静态 ROI。
        """
        cv2 = self.cv2
        np = self.np
        if bg_id >= len(self.neu_tex):
            return None
        gc = cv2.cvtColor(mouth_rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
        gn = cv2.cvtColor(self.neu_tex[bg_id], cv2.COLOR_RGB2GRAY).astype(np.int16)
        cav = ((gc < self.mouth_cavity_dark)
               & (gn > gc + self.mouth_cavity_delta)).astype(np.uint8)
        cav = cv2.morphologyEx(cav, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cav = cv2.morphologyEx(cav, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        ncc, lab, st, cent = cv2.connectedComponentsWithStats(cav, 8)
        if ncc <= 1:
            return None
        # ⚠️⚠️ **必须在先验带里挑块** —— 不能直接取最大块。
        #
        # 口腔判据是「当前解比中性解突然变暗」。decoder 是**重绘**模型,嘴型参数
        # 变了它会把**胡须/下颌的阴影也重绘一版** —— 官方 latent 下这一版的胡须
        # 常常比中性解暗 22 级以上、灰阶 < 105 ⇒ **胡须阴影被误判成口腔**。
        #
        # 实测(P1-aEYb 官方 latent)：好帧的口腔块在 y 151..189(质心 0.44 ✓),
        # 坏帧的「口腔」块在 y 288..358(质心 0.84 ✗)—— 蒙版于是盖到**下巴**,
        # 把 decoder 重绘的胡须贴回去 ⇒ 下颌一块暗斑(chin Δ −2.3)。
        #
        # 先验带(``MOUTH_ROI_BAND_*``)就是 18 个形象实测的嘴部位置范围,和
        # ``_build_mouth_roi`` 用的是同一道门 —— 下颌/脖子/背景一律出局。
        size = self.size
        best = 0
        best_area = 0
        for k in range(1, ncc):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < self.mouth_cavity_min_area:
                continue
            cx = cent[k][0] / size
            cy = cent[k][1] / size
            if not (MOUTH_ROI_BAND_X0 <= cx <= MOUTH_ROI_BAND_X1):
                continue
            if not (MOUTH_ROI_BAND_Y0 <= cy <= MOUTH_ROI_BAND_Y1):
                continue
            if area > best_area:
                best = k
                best_area = area
        if best == 0:
            # 带里没有口腔(嘴没张开,或者判据全被胡须噪声占了)⇒ 回落静态 ROI。
            return None
        block = (lab == best).astype(np.uint8) * 255
        if self.mouth_cavity_dilate > 0:
            k = self.mouth_cavity_dilate
            block = cv2.dilate(block, np.ones((k, k), np.uint8))
        return self._feather_roi(block)

    def _feather_roi(self, roi):
        """把二值的嘴部 ROI 变成**羽化版**（uint8 0..255）—— 蒙版裁剪用。

        为什么：ROI 是二值的（0/255），直接拿它裁蒙版
        （``alpha *= roi/255``）等于在 ROI 的边界上**一刀切** ⇒ 成片嘴缘留一条
        **阶梯状硬边**（蒙版本身的阈值台阶 + ROI 的锯齿边叠在一起）⇒ 用户说的
        「嘴唇有贴图错误」（典型现场：下唇右下角一个方方正正的切口贴着下巴）。

        羽化之后边界是软过渡 ⇒ 硬边消失；而且蒙版在 ROI 外围是渐隐的，
        不会把 ROI 外面的东西整块贴回来 ⇒ 下巴反而更干净。

        ``WDNAI_AVATAR_ROI_FEATHER=0`` ⇒ 回到旧的硬裁行为（留作 A/B 对照）。
        """
        cv2 = self.cv2
        np = self.np
        if roi is None:
            return None
        sigma = float(self.mouth_roi_feather)
        if sigma <= 0:
            return roi
        soft = cv2.GaussianBlur(roi.astype(np.float32), (0, 0), sigma)
        # ⚠️ **不要再把 ROI 内部的像素拉回 255** —— 那等于把边界重新变回硬边。
        # 高斯模糊的天然形态就是「内部 ≈255、边界渐变、外部 →0」，正是要的。
        return np.clip(soft, 0, 255).astype(np.uint8)

    def _color_gain_sources(self):
        """增益图的**分子** —— 逐帧产出「实拍原图」（RGB，size×size）。

        默认是**同源背景裁剪**（``bg``）：它和中性基准 ``neu`` 的嘴部状态
        一致（都闭合），逐像素比值才有意义 —— 见 ``COLOR_CORR_SRC_DEFAULT``。

        ``ref`` 保留官方参考帧（旧行为）供 A/B 对照。

        ⚠️ 这是**生成器**，不是列表 —— 一次只攥着一张（384×384×3 ≈ 442 KB）。
        先把 150 张全攒成列表的话是 **66 MB**，而渲染器有 LRU 缓存
        （默认同时留 2 个）⇒ 板子上白吃 132 MB。
        """
        cv2 = self.cv2
        if self.color_corr_src == "ref":
            for img in self.ref_src:
                yield img
            return
        for i in range(len(self.neu_tex)):
            if i >= len(self.bg_frames):
                break
            crop = self.bg_frames[i][self.y1:self.y2, self.x1:self.x2]
            if crop.size == 0:
                # face_box 越界 —— 退化成官方参考帧（异常素材才会走到）。
                yield (self.ref_src[i] if i < len(self.ref_src)
                       else np.zeros((self.size, self.size, 3), np.uint8))
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            yield cv2.resize(rgb, (self.size, self.size),
                             interpolation=cv2.INTER_LINEAR)

    def _build_color_gain(self) -> list:
        """算每帧的「模型风格 → 实拍风格」增益图。

        ``gain = src / neu``（逐通道，对数域高斯平滑后 exp 回来），
        在**半分辨率**上算、uint8 量化存下来 —— 每帧只要把它双线性放大
        再乘到生成图上（~0.7 ms/帧）。

        增益钳在 ``[LO, HI]``：实拍和模型重绘在暗部差得很大，比值会爆，
        不钳的话暗部会被放大成噪点。

        ⚠️ 分子 ``src`` 的**嘴部状态**必须和分母 ``neu`` 一致（都闭合）——
        否则嘴部的比值是「张嘴 ÷ 闭嘴」的垃圾（绿牙、品红唇）。默认的
        同源 bg 裁剪满足这一点；另有状态一致性自检兜底（见下面的判定）。
        """
        cv2 = self.cv2
        np = self.np
        if not self.color_corr:
            return []
        lo = self.color_corr_lo
        hi = self.color_corr_hi
        half = max(8, self.size // 2)
        srcs = self._color_gain_sources()
        # 嘴部 ROI（半分辨率）—— 状态一致性自检要用。
        roi = None
        if self.mouth_roi is not None:
            roi = cv2.resize(self.mouth_roi, (half, half),
                             interpolation=cv2.INTER_AREA) > 127
        out = []
        fixed = 0
        for i, neu in enumerate(self.neu_tex):
            src = next(srcs, None)
            if src is None:
                break
            r2 = cv2.resize(src, (half, half), interpolation=cv2.INTER_AREA)
            n2 = cv2.resize(neu, (half, half), interpolation=cv2.INTER_AREA)
            lg = np.log((r2.astype(np.float32) + 8.0) / (n2.astype(np.float32) + 8.0))
            lg = cv2.GaussianBlur(lg, (0, 0), self.color_corr_sigma)
            g = np.clip(np.exp(lg), lo, hi)
            if roi is not None and roi.any() and self.color_corr_src == "ref":
                # **嘴部状态一致性自检** —— 只对 ``ref`` 源有意义。
                #
                # 默认的 ``bg`` 源：分子 = 同源 bg 实拍（嘴闭合），分母 =
                # decoder 的中性解（嘴也是闭合的）⇒ 状态天然一致，不需要判。
                # ⚠️ 别用「分子 vs 分母的像素差」当判据 —— decoder 的**重绘
                # 误差**本身就有 26~28 级（同源实拍 vs 中性解，实测），跟嘴
                # 开合无关 ⇒ 会误判。
                #
                # ``ref`` 源：分子是官方 ref（嘴张开），分母闭合 ⇒ 状态不一致，
                # 嘴部的比值是「张开 ÷ 闭合」的垃圾 ⇒ 嘴部不做逐像素校正。
                d = np.abs(r2.astype(np.int16) - n2.astype(np.int16)).max(axis=2)
                if float(d[roi].mean()) > COLOR_CORR_MOUTH_STATE_MAX:
                    g = self._fill_gain_mouth(g, roi)
                    fixed += 1
            # 量化到 uint8：步长 (hi-lo)/255 ≈ 0.005，误差 0.25%，看不出来
            q = np.round((g - lo) * (255.0 / (hi - lo))).astype(np.uint8)
            out.append(q)
        if fixed:
            log("照片色彩校正：{} 张增益图的嘴部状态与中性基准不一致，"
                "已用脸区中位增益兜底".format(fixed))
        log("照片色彩校正：{} 张增益图（{}×{}，源={}），增益范围 [{}, {}]".format(
            len(out), half, half, self.color_corr_src, lo, hi))
        return out

    def _fill_gain_mouth(self, gain, roi):
        """把嘴部 ROI 内的增益换成 ROI 外的**通道中位值**。

        状态不一致时嘴部不做逐像素校正（增益=脸区中位）—— 宁可少校正，
        也不能校正出一嘴绿牙。
        """
        np = self.np
        out = gain.copy()
        outside = ~roi
        for c in range(gain.shape[2]):
            vals = gain[:, :, c][outside]
            if vals.size == 0:
                continue
            out[:, :, c][roi] = float(np.median(vals))
        return out

    def _color_correct(self, mouth, bg_id: int):
        """把生成图乘上「实拍风格」增益图 —— 见 ``COLOR_CORR_DEFAULT`` 的说明。"""
        if not self.color_gain:
            return mouth
        if bg_id >= len(self.color_gain):
            # 参考帧比背景帧少（素材不齐）—— 没有对应的增益图就不校正。
            return mouth
        cv2 = self.cv2
        np = self.np
        g = cv2.resize(self.color_gain[bg_id], (self.size, self.size),
                       interpolation=cv2.INTER_LINEAR)
        lo, hi = self.color_corr_lo, self.color_corr_hi
        gain = g.astype(np.float32) * ((hi - lo) / 255.0) + lo
        # cv2.multiply 直接饱和到 uint8（比 numpy 的 clip+astype 快 4 倍：
        # 2.57 ms → 0.65 ms/帧）。舍入规则差 1 级，肉眼无差。
        return cv2.multiply(mouth, gain, dtype=cv2.CV_8U)

    def _gen_ref_frames_bg(self, avatar_dir: Path, out_dir: Path) -> bool:
        """从**已解出的背景帧**重裁一份同源参考帧到 ``out_dir``。

        和 ``regen_ref_frames.py`` 同源同参数（JPEG q95、按 face_box 裁），
        但直接复用引擎已经解好的 ``self.bg_frames`` —— 不用再解一遍视频。

        失败就返回 False，调用方回落到官方 ``ref_frames/``。
        """
        cv2 = self.cv2
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            n = 0
            for i, idx in enumerate(self.bg_keep):
                crop = self.bg_frames[i][self.y1:self.y2, self.x1:self.x2]
                # 编号 = 该帧在**原 bg 视频**里的序号 —— 加载时会按同样的
                # 偏移量取（见 ``ref_files``），这样「参考帧 ↔ 背景帧」的
                # 相对关系不会因跳过前导段而错位。
                cv2.imwrite(str(out_dir / "ref_{:05d}.jpg".format(idx)), crop,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                n += 1
            log("形象 {}：同源参考帧缺失，已重裁 {} 张到 {}".format(
                avatar_dir.name, n, out_dir.name))
            return n > 0
        except Exception:  # noqa: BLE001 —— 生成失败就回落到官方参考帧
            log("形象 {}：重裁同源参考帧失败，回落到官方 ref_frames/".format(
                avatar_dir.name), exc_info=True)
            return False

    def _neutral_cache_dir(self, avatar_dir: Path) -> Path:
        """中性解的落盘缓存目录（按分辨率分档）。

        ⚠️ **在模型目录之外**（见 ``_cache_root``）—— 缓存是运行时产物，
        不是素材。目录名带形象 id + 素材路径的哈希：不同模型目录下的
        同名形象不会互相覆盖。

        每张图 = 一个背景帧的中性解码（150 张 ≈ 3 MB），按分辨率分档。

        ⚠️ 目录名里带 **实现版本标记**（``np1``）：中性基准是用**参考帧的
        隐特征**解出来的，而隐特征来自参考帧编码器 —— 换实现（TorchScript
        → numpy）后同样的输入会解出**略微不同**的图（w8a8 量化的 decoder
        会把 1e-6 的输入扰动放大成 18/255 级）。
        实测：旧引擎（TorchScript）与新实现（numpy）各建一份中性基准时，
        嘴部蒙版的边界会错开 1 像素，成片有 ~3% 的像素差（PSNR 53.8 dB，
        肉眼不可见）。**两份缓存混用会让蒙版基准和当前帧的隐特征不对应**
        —— 所以版本标记是必需的，不是洁癖。

        ⚠️ 目录名里还带 **参考帧来源**（``self.ref_source``）—— 中性基准是
        「某一套参考帧的隐特征 + 中性参数」解出来的。换参考帧（官方
        ``ref_frames/`` ↔ 同源重裁 ``ref_frames_bg/``）必须让缓存失效，
        否则基准和当前帧的隐特征不对应，嘴部蒙版整个跑偏。
        """
        tag = hashlib.sha1(
            "{}|{}|{}|{}".format(avatar_dir.resolve(), self.ref_source,
                                 self.size, self.bg_keep_sig).encode("utf-8")).hexdigest()[:8]
        return (_cache_root() / "{}_{}".format(avatar_dir.name, tag)
                / "neutral_{}_{}".format(self.size, IMPL_VERSION))

    def _load_or_build_neutral(self, avatar_dir: Path, neu_param: np.ndarray,
                               count: int) -> list:
        """取中性解码图：**优先读磁盘缓存**，没有就现算并写缓存。

        缓存只依赖（形象, 分辨率, 参考帧, 中性参数），跟具体作业无关 ——
        所以复用是安全的。JPEG 存的是 uint8 蒙版用的基准图，q92 的误差
        （±1 级）远小于蒙版的大核低通（21×21/σ=7），不影响结果。
        """
        cv2 = self.cv2
        np = self.np
        cache_dir = self._neutral_cache_dir(avatar_dir)
        paths = [cache_dir / "n{:05d}.jpg".format(i) for i in range(count)]

        # ---- 命中缓存 ----
        if all(p.is_file() for p in paths):
            try:
                tex = [cv2.imread(str(p))[:, :, ::-1] for p in paths]
                if len(tex) == count and all(t is not None and
                                            t.shape[:2] == (self.size, self.size)
                                            for t in tex):
                    log("中性基准命中缓存：{}（{} 张，{}×{}）".format(
                        cache_dir, count, self.size, self.size))
                    return tex
            except Exception:  # noqa: BLE001 —— 缓存坏了就重算
                pass

        # ---- 现算 ----
        t0 = time.time()
        tex = []
        for lat in self.ref_latents:
            m = self._decode(lat, neu_param)
            m = np.clip(np.asarray(m) / 2 + 0.5, 0, 1)
            tex.append((m[0].transpose(1, 2, 0) * 255).astype(np.uint8))
        log("中性基准现算 {} 张（{}×{}），用时 {:.1f}s".format(
            count, self.size, self.size, time.time() - t0))

        # ---- 写缓存（失败无所谓，只是下次再算一遍）----
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for p, t in zip(paths, tex):
                cv2.imwrite(str(p), t[:, :, ::-1],
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        except Exception:  # noqa: BLE001 —— 缓存写失败不影响主流程
            pass
        return tex

    def _load_npu(self, avatar_dir: Path):
        """加载 decoder 的 RKNN2 模型到 RK3588 内置 NPU。

        模型文件按**渲染分辨率**分档存放：

        ==================  ==========================
        渲染分辨率           模型文件名
        ==================  ==========================
        256（默认）          ``net_decode.rknn``
        384                  ``net_decode_384.rknn``
        512                  ``net_decode_512.rknn``
        ==================  ==========================

        encoder / decoder 都是全卷积的，**换分辨率不用改模型**，只是
        隐特征的空间尺寸变了（256→32²，384→48²，512→64²），所以
        RKNN 转换时要按对应 shape 重建。

        ⚠️ **没有 CPU 兜底**：模型缺失或加载失败都直接抛异常，整个渲染器
        建不起来 —— 宁可让作业明确失败，也不偷偷换成慢 3.4 倍的 CPU 路径。
        """
        name = ("net_decode.rknn" if self.size == 256
                else "net_decode_{}.rknn".format(self.size))
        rknn_path = avatar_dir / name
        if not rknn_path.is_file():
            raise RuntimeError(
                "形象 {} 缺少 {} —— decoder 只有 NPU 这一条路，没有 CPU 兜底。"
                "（新下载的形象需要在 119 上跑 build_all_decoders.py 转换；"
                "渲染分辨率 {} 需要对应的模型）".format(
                    avatar_dir.name, name, self.size))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from .decoder_npu import DecoderNPU       # noqa: PLC0415

        npu = DecoderNPU(str(rknn_path))
        try:
            npu.load()
        except Exception as exc:
            # 加载失败要把已建立的 NPU 上下文销毁掉 —— 不然会一直挂着
            npu.release()
            raise RuntimeError("decoder NPU 模型加载失败（{}）: {}".format(
                rknn_path, exc)) from exc
        return npu

    @property
    def decoder_backend(self) -> str:
        """decoder 后端 —— 只有 ``npu`` 这一个取值。"""
        return "npu"

    def close(self, keep_decoders: bool = False) -> None:
        """释放渲染器占的资源（NPU 上下文、GPU 合成器、素材）。

        渲染器被 LRU 淘汰时调用 —— 不释放的话 NPU 上下文会一直挂着。

        ⚠️ **素材也一起放掉**（latent / 背景帧 / 参考图,合起来 1.5 GB）。
        嵌入式设备内存很贵,无缓存模式下这是唯一的回收点 ⇒ 必须真的
        清掉引用,不能只置空容器。

        ``keep_decoders=True``
            **不销毁** NPU 上下文 —— 调用方会把它们还回上下文池
            （素材 1.6 GB 该丢,上下文 37 MB/个 可以留,还能省掉下次
            重建的 ~1.6 s）。
        """
        decoders = list(getattr(self, "decoders", None) or [])
        if self.npu is not None and self.npu not in decoders:
            decoders.append(self.npu)
        self.decoders = []
        self.npu = None
        if not keep_decoders:
            for dec in decoders:
                if dec is None:
                    continue
                try:
                    dec.release()
                except Exception:  # noqa: BLE001 —— 清理路径
                    log("关闭 decoder NPU 异常", exc_info=True)
        if getattr(self, "compositor", None) is not None:
            try:
                self.compositor.close()
            except Exception as exc:  # noqa: BLE001 —— 清理路径
                # ⚠️ 进程**退出期**会走到这里：那时 ``sys.meta_path`` 已经没了，
                # wdnav 的 close() 抛 ImportError —— 那是解释器关停的正常现象，
                # 不该刷一整段 traceback。
                log("关闭 GPU 合成器异常（进程退出期属正常）: {}".format(
                    type(exc).__name__))
            self.compositor = None
        # ---- 大块素材：清引用 ⇒ numpy 立刻把内存还给系统 ----
        for name in ("ref_latents", "bg_frames", "ref_src", "roi_src",
                     "neu_tex", "roi_files"):
            if hasattr(self, name):
                try:
                    setattr(self, name, [])
                except Exception:  # noqa: BLE001 —— 清理路径
                    pass

    def _bg_frame_id(self, index: int) -> int:
        """背景帧在正向 / 反向之间往返（原版行为）。"""
        if int(index / self.bg_count) % 2 == 0:
            return index % self.bg_count
        return self.bg_count - 1 - index % self.bg_count

    def _bg_index(self, out_index: int, step: float = 1.0) -> int:
        """输出帧号 → 背景（参考）帧号，**换算到源帧单位**。

        ⚠️ **为什么必须换算** —— 官方的做法是「param 索引 ii 配背景帧 ii」
        （见官方 ``lite_avatar.py`` 的 ``handle()``：``frame_id = ii``），
        两者在**同一条 30 fps 时间轴**上。

        我们抽帧之后，嘴型参数是「每 ``step`` 个源帧取一个」⇒ 输出帧
        ``k`` 的嘴型来自源帧 ``round(k * step)``；如果背景还按输出帧号取
        （``_bg_frame_id(k)``），背景就只走了 1/``step`` 的速度 ⇒ **背景
        （头的摆动）相对嘴型慢放** ⇒ 嘴在动、头在慢动作。

        ⇒ 背景必须按**源帧单位**推进：``round(k * step)``。

        ⚠️ ``step == 1``（不抽帧）时结果与老代码**逐帧相同** ⇒ 官方口径
        回归不受影响。

        ⚠️ **取整规则必须和抽帧那边一致** —— 都是「四舍五入」
        （``int(x + 0.5)``），**不能**用 Python 内置 ``round()``（它是
        banker's rounding：``.5`` 取偶数）⇒ 两边在 ``i*step`` 正好落在
        ``.5`` 的帧上会差 1 个源帧 ⇒ 背景和嘴型对不上（实测 24 fps 下
        460 帧里有 58 帧超差）。
        """
        step = float(step)
        if step <= 1.0 + 1e-9:
            return int(out_index)
        return int(out_index * step + 0.5)

    def _mouth_alpha(self, mouth_rgb, bg_id: int):
        """**嘴部蒙版** —— 只贴"真的动了"的嘴部，其余保留背景原图。

        为什么
        ======

        decoder 输出的是**整张脸**（256×256，含头发、下巴、脖子）。把它不透明地
        贴回 face_box，有两个后果：

        1. 把背景里**清晰的**原图换成 decoder **重绘的、偏糊的**脸 ——
           脸的轮廓（发丝过渡、下颌线）从柔和变成硬边，视觉上就是"人头
           边缘有条缝"；
        2. decoder 重绘的**唇周皮肤**比原图白一截，贴回去就是一圈**奶白色的
           晕**（用户说的"嘴巴周围花屏"）。

        关键认识
        ========

        decoder 是**重绘**模型，不是"在原图上改几个像素"。它重绘出来的脸
        （哪怕参数是中性、嘴根本不动）跟原图就有明显差异 —— 实测嘴部
        MAE 14 灰阶、PSNR 21.8 dB，牙齿完全画不出来。

        但这份"重绘误差"**跟嘴型参数无关**：同一个隐特征，用中性参数和用
        当前参数各解一次，两张解码图里都有这份误差。相减就抵消了：

            Δ = dec(ref_latent, 当前参数) − dec(ref_latent, 中性参数)
                 └── 只剩嘴型变化 ──┘   └─ 重绘误差被抵消 ─┘

        实测（真实生产参数，4 个形象 × 8 帧）：

        ==============  ==========  ==========  ==========
        方案              嘴部保真    奶白晕染    脸污染
        ==============  ==========  ==========  ==========
        整张脸贴回（老）      7.04       8.30       0.78
        重绘误差当蒙版        5.58       8.29       0.44
        **嘴型运动当蒙版**   **5.51**   **0.00**   **0.00**
        ==============  ==========  ==========  ==========

        晕染和脸污染**归零**，嘴部保真只损失 22%。

        做法
        =====

        1. 差分：``|生成图 − 中性基准图|``（灰阶，通道取最大）；
        2. 大核低通（21×21 / σ=7）；
        3. 低阈值取候选 → **开运算**（9×9）去掉零碎的细结构，只留嘴部那块；
        4. 阈值化 + 羽化当 alpha 传给合成器 —— **只有嘴部被替换**，脸的
           边缘、头发、衣领、唇周皮肤全部保留背景原图。

        代价：每帧一次 256×256×3 的差分 + 低通 + 开运算 + 羽化（~1.5 ms）。
        """
        cv2 = self.cv2
        np = self.np
        base = self.neu_tex[bg_id]
        d = np.abs(mouth_rgb.astype(np.int16) - base.astype(np.int16)).max(axis=2)
        d = d.astype(np.float32)
        if self.mouth_mode == "thr":
            # 直接在原始差分上阈值（老方案，仅作 A/B 对照）
            lp = d
        else:
            # 大核低通：成片亮区保幅、细线压低
            lp = cv2.GaussianBlur(d, (self.mouth_preblur, self.mouth_preblur),
                                  self.mouth_preblur_sigma)
        w = np.clip((lp - self.mouth_diff_lo)
                    / float(self.mouth_diff_hi - self.mouth_diff_lo), 0.0, 1.0)
        if self.mouth_mode == "blob":
            # 开运算：把脸缘那条细弧抹掉，只留嘴部的块
            b = (lp > self.mouth_diff_lo).astype(np.uint8)
            k = np.ones((self.mouth_blob_open, self.mouth_blob_open), np.uint8)
            b = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
            b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)
            soft = cv2.GaussianBlur(b.astype(np.float32),
                                    (self.mouth_blur, self.mouth_blur), self.mouth_sigma)
            w = w * soft
        else:
            w = cv2.GaussianBlur(w, (self.mouth_blur, self.mouth_blur),
                                 self.mouth_sigma)
        alpha = (np.clip(w, 0.0, 1.0) * 255.0).astype(np.uint8)
        # **嘴部 ROI 约束** —— 蒙版不许越出嘴部区域。
        #
        # 优先用**逐帧的口腔 ROI**(decoder 自己刚张开的口腔)—— 同源、精确,
        # 不含下颌位移 ⇒ 不会把下巴贴上去,也不会把张开的嘴剪掉。
        # 嘴没张开时回落静态 ROI(官方 ref − bg 的差异块)。
        #
        # ⚠️ **用羽化版,别用二值版** —— 二值 ROI 直接相乘等于在嘴缘
        # **一刀切** ⇒ 成片上留一条阶梯状硬边 ⇒ 用户说的「嘴唇有贴图错误」。
        # 见 ``MOUTH_ROI_FEATHER``。
        roi_soft = None
        if self.mouth_cavity_on:
            roi_soft = self._cavity_roi(mouth_rgb, bg_id)
        if roi_soft is None:
            roi_soft = self.mouth_roi_soft
        if roi_soft is not None:
            alpha = (alpha.astype(np.float32)
                     * (roi_soft.astype(np.float32) / 255.0)).astype(np.uint8)
        if self.mouth_min_area > 0:
            alpha = self._drop_small_blobs(alpha)
        return alpha

    def _drop_small_blobs(self, alpha):
        """去掉蒙版里**孤立的小连通块**（耳朵、鼻孔那种零碎响应）。

        这种小块被贴回画面就是一个小方块（用户会看成"脸上多了个亮斑"）。
        嘴部主体动辄几千像素，所以按面积一刀切掉小块是安全的。
        """
        cv2 = self.cv2
        np = self.np
        binary = (alpha > 16).astype(np.uint8)
        ncc, lab, st, _ = cv2.connectedComponentsWithStats(binary, 8)
        if ncc <= 1:
            return alpha
        keep = np.zeros(ncc, dtype=bool)
        for k in range(1, ncc):
            if int(st[k, cv2.CC_STAT_AREA]) >= self.mouth_min_area:
                keep[k] = True
        if not keep.any() or keep[1:].all():
            return alpha
        return alpha * keep[lab].astype(np.uint8)

    def _decode(self, latents, param256, npu=None):
        """跑一次 decoder，返回 ``(1,3,H,W)`` float32。

        ``latents`` 是 NHWC 的 numpy 列表（``[s0,s1,s2,s3]``），
        ``param256`` 是 AdaIN 调制信号 ``(1,256)``。

        ``npu`` 指定用哪个上下文 —— 并行解码时每个线程用自己的上下文
        （= 一个 NPU 核）；不给就用主上下文。

        ⚠️ **只有 NPU 一条路** —— 推理失败直接抛异常，不回退 CPU。
        """
        np = self.np
        npu = npu if npu is not None else self.npu
        return npu.infer({
            "input": latents[3], "param": param256,
            "skip": latents[2], "skip2": latents[1], "skip3": latents[0],
        })

    def _emit_progress(self, payload: dict) -> None:
        """把渲染进度交给回调（没有回调就丢掉）。"""
        cb = self.on_progress
        if cb is None:
            return
        try:
            cb(payload)
        except Exception:  # noqa: BLE001 —— 进度回调不该影响渲染
            log("进度回调异常", exc_info=True)

    def _compose(self, bg_id: int, mouth):
        """嘴部贴图 → 贴回背景帧的整幅画面 ``(H, W, 3)`` uint8 BGR。

        单独拎出来是因为它现在是渲染流水线里**唯一的 CPU 重活**
        （调色 + 蒙版 + 合成 ~22 ms/帧）—— 要挪到另一条线程跟 NPU 解码重叠。
        """
        cv2 = self.cv2
        np = self.np

        # 嘴部蒙版：只贴"真的变了"的嘴部，其余保留背景原图。
        # （整张脸贴回去会把背景里清晰的脸换成 decoder 重绘的糊脸，
        #   脸缘轮廓变成硬边 —— 那就是"人头右侧有条缝"。）
        #
        # ⚠️ **必须在色彩校正之前算**。校正的增益图 ``gain = ref/neu``
        # 本身是有结构的（|cc(neutral) − neutral| 能覆盖 15% 的画面、最大
        # 113 级），拿校正后的图去和中性基准比，等于把增益图的结构也算进
        # 差分里 —— 实测蒙版响应面积从 25% 涨到 35%，多出来的全是假响应。
        alpha = self._mouth_alpha(mouth, bg_id) if self.mouth_mask else None

        # 照片色彩校正：把 decoder 的画法换成实拍的画法（嘴型不动）。
        # 不做这一步，贴回的就是模型重绘的"假牙 + 涂抹感"嘴唇。
        mouth = self._color_correct(mouth, bg_id)

        if self.compositor is not None:
            # GPU 离屏合成：缩放贴图（Catmull-Rom 重建）+ 羽化叠加一步做完，
            # CPU 不再碰 resize / 加权混合。
            # 合成画布只取 face_box 那一块 —— DMA-BUF 回读是设备内存，
            # 整幅画布回读要 24 ms/帧，脸这一块只要 ~1.7 ms。
            full = self.bg_frames[bg_id].copy()
            full[self.y1:self.y2, self.x1:self.x2] = self.compositor.composite(
                self.bg_frames[bg_id][self.y1:self.y2, self.x1:self.x2],
                mouth, alpha)
            return full

        up = cv2.resize(mouth, (self.x2 - self.x1, self.y2 - self.y1))
        up = up[:, :, ::-1]                 # RGB → BGR
        full = self.bg_frames[bg_id].copy()
        region = full[self.y1:self.y2, self.x1:self.x2, :]
        if alpha is None:
            w = 1.0 - self.merge_mask
        else:
            w = cv2.resize(alpha, (self.x2 - self.x1, self.y2 - self.y1),
                           interpolation=cv2.INTER_LINEAR
                           ).astype(np.float32)[:, :, None] / 255.0
        full[self.y1:self.y2, self.x1:self.x2, :] = (
            up.astype(np.float32) * w
            + region.astype(np.float32) * (1.0 - w)).astype(np.uint8)
        return full

    def _encode_jpeg(self, full) -> bytes:
        """整幅画面 → JPEG 字节。

        跟 ``_write_frame`` 分开是为了让**编码**这一步能并行：并行解码
        出来的帧是乱序的，编好的 JPEG 只有 ~20 KB，交给一个**按序写出器**
        落盘就行（整幅画面 4 MB 穿队列太浪费带宽）。
        """
        cv2 = self.cv2
        ok, buf = cv2.imencode(".jpg", full, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return buf.tobytes()

    def _write_jpeg(self, index: int, blob: bytes) -> None:
        """把 JPEG 字节写进 ``out_dir``。

        **先写临时名再 rename** —— 写文件的过程中文件是半截的，而调用方
        （数字人卡片）会在渲染过程中**轮询这个目录**数帧数。半截的 JPEG
        被当成完整帧读走 ⇒ 浏览器拿到一张坏图。``os.replace`` 在同一
        文件系统上是原子的 ⇒ 目录里出现的永远是完整帧。

        ⚠️ 临时名保留 ``.jpg`` 后缀 —— 调用方按 ``.jpg`` 后缀数帧。
        """
        final = self._out_dir / "{:05d}.jpg".format(index)
        tmp = self._out_dir / "{:05d}.part.jpg".format(index)
        with open(str(tmp), "wb") as fh:
            fh.write(blob)
        os.replace(str(tmp), str(final))

    def _write_frame(self, index: int, full) -> None:
        """把一帧写进 ``out_dir``（编码 + 落盘一步做完）。"""
        self._write_jpeg(index, self._encode_jpeg(full))

    def _parallel_decoders(self) -> list:
        """这个渲染器能用上几个并行解码上下文。

        ⚠️ **GPU 离屏合成器不能用并发** —— EGL 上下文绑在创建它的线程上，
        而且 ``_bg_buf`` / ``_fg_buf`` 是共享缓冲，并发调用会串画面。
        那种情况下退回单上下文串行路径。
        """
        if getattr(self, "compositor", None) is not None:
            return [self.npu]
        return list(getattr(self, "decoders", None) or [self.npu])

    def _render_parallel(self, decoders, params256, total, start_index,
                         progress_every, step: float = 1.0):
        """多上下文并行解码 + 并行后处理 + **按序**写出。

        流水线
        ======
        ``N`` 个解码线程（各持一个 RKNN 上下文 = 一个 NPU 核）
            → 解码队列
        ``M`` 个后处理线程（CPU 合成 + JPEG 编码）
            → 写出队列
        1 个写出线程（**按帧号顺序**落盘）

        ⚠️ **为什么必须按序写**：前端是按 ``/frame/{index}`` 取帧的，
        目录里的帧数就是进度 —— 并行解码出来的帧是乱序的，直接落盘会
        出现「目录里数到 7 帧、但第 6 帧还没写」的空洞，前端请求 6 号帧
        就 404 了。写出器按帧号排序再落盘（缓冲通常只有 2~3 帧）。

        ⚠️ 后处理只读共享状态（背景帧 / latent / merge_mask），不写 ——
        并发安全。
        """
        n_dec = len(decoders)
        n_post = 2 if n_dec >= 2 else 1

        dec_q: "Queue" = Queue(maxsize=POST_QUEUE_DEPTH * 2)
        out_q: "Queue" = Queue(maxsize=POST_QUEUE_DEPTH * 2)

        plan_lock = threading.Lock()
        cursor = [0]
        state = {"written": 0, "error": None}
        lock = threading.Lock()

        def take_index():
            with plan_lock:
                i = cursor[0]
                if i >= total:
                    return None
                cursor[0] = i + 1
                return i

        def decode_worker(slot):
            npu = decoders[slot]
            try:
                while True:
                    with lock:
                        if state["error"] is not None:
                            break
                    i = take_index()
                    if i is None:
                        break
                    bg_id = self._bg_frame_id(self._bg_index(i + start_index, step))
                    mouth = self._decode(self.ref_latents[bg_id],
                                         params256[i:i + 1], npu=npu)
                    mouth = np.clip(np.asarray(mouth) / 2 + 0.5, 0, 1)
                    mouth = (mouth[0].transpose(1, 2, 0) * 255).astype(np.uint8)
                    dec_q.put((i, bg_id, mouth))
            except Exception as exc:  # noqa: BLE001
                with lock:
                    state["error"] = exc

        def post_worker():
            try:
                while True:
                    with lock:
                        if state["error"] is not None:
                            break
                    item = dec_q.get()
                    if item is None:
                        break
                    i, bg_id, mouth = item
                    blob = self._encode_jpeg(self._compose(bg_id, mouth))
                    out_q.put((i, blob))
            except Exception as exc:  # noqa: BLE001
                with lock:
                    state["error"] = exc

        def writer():
            pending = {}
            nxt = 0
            try:
                while True:
                    item = out_q.get()
                    if item is None:
                        break
                    i, blob = item
                    pending[i] = blob
                    while nxt in pending:
                        self._write_jpeg(nxt + start_index, pending.pop(nxt))
                        with lock:
                            state["written"] += 1
                            written = state["written"]
                        if progress_every and written % progress_every == 0:
                            self._emit_progress({"count": written,
                                                 "total": total})
                        nxt += 1
                for k in sorted(pending):
                    self._write_jpeg(k + start_index, pending[k])
                    with lock:
                        state["written"] += 1
            except Exception as exc:  # noqa: BLE001
                with lock:
                    state["error"] = exc

        posts = [threading.Thread(target=post_worker, name="avatar-post",
                                  daemon=True) for _ in range(n_post)]
        decs = [threading.Thread(target=decode_worker, args=(i,),
                                 name="avatar-dec", daemon=True)
                for i in range(n_dec)]
        wr = threading.Thread(target=writer, name="avatar-write", daemon=True)

        for t in posts:
            t.start()
        wr.start()
        for t in decs:
            t.start()
        for t in decs:
            t.join()
        # 解码全部结束 → 通知后处理收尾
        for _ in range(n_post):
            dec_q.put(None)
        for t in posts:
            t.join()
        # 后处理全部结束 → 队列里的帧已经都在里面了，这时才通知写出器收尾
        out_q.put(None)
        wr.join()

        with lock:
            err = state["error"]
            written = state["written"]
        if err is not None:
            raise err
        if progress_every:
            self._emit_progress({"count": written, "total": total})
        return written

    def render(self, params, out_dir: Path, progress_every: int = 5,
               start_index: int = 0, step: float = 1.0) -> int:
        """嘴型参数 ``[T, 32]`` → 逐帧 JPEG。返回帧数。

        ``start_index``
            **帧号偏移** —— 分段渲染时用（见 ``AvatarBackend.run_audio`` 的
            ``frame_offset``）。它同时影响两件事：

            * 写出去的文件名（``00000.jpg`` → ``00135.jpg``…）—— 调用方按帧号
              取帧，帧号在整个作业里必须连续；
            * 背景帧的挑选（``_bg_frame_id``）—— 段与段之间背景帧要**接着
              上一段**继续乒乓循环，不能每段都从头开始（否则段边界画面会跳）。

            帧号和背景帧都用**全局**序号算，段内的嘴型参数索引不变。

        ``step``
            **抽帧步长**（源帧数 / 输出帧数）：``1`` = 不抽帧、``1.25`` =
            24 fps、``2`` = 15 fps。

            ⚠️ 它决定**背景帧怎么推进**：嘴型参数是「每 ``step`` 个源帧取
            一个」，所以背景（头的摆动）也必须按**源帧单位**推进
            （``_bg_index``）—— 否则背景会相对嘴型慢放 ``step`` 倍
            （官方是 param 索引 ii 配背景帧 ii，见官方 ``lite_avatar.py``）。
            ``step == 1`` 时与不传等价。

        流水线
        ======
        逐帧要干三件事：**NPU 解码**（~60 ms）、**CPU 后处理**（调色 + 蒙版 +
        合成，~22 ms）、**JPEG 编码**（~10 ms）。串行叠起来 ~92 ms/帧。

        * **CPU 后处理整体挪到一条专用线程** —— 与 NPU 解码重叠；
        * JPEG 编码在后处理线程里就地做（OpenCV 的 ``imwrite`` 释放 GIL，
          所以它自己又能和下一次解码重叠）。

        为什么能重叠：NPU 解码走 ``ctypes.CDLL``（不是 PyDLL）⇒
        ``rknn_run`` 期间**释放 GIL**；后处理全是 numpy / OpenCV 的重活，
        也都释放 GIL。两边各跑各的，单帧从 ~92 ms 压到 ~62 ms。

        ⚠️ **GPU 离屏合成不能流水线** —— EGL 上下文绑在创建它的线程上，
        换线程用不了。所以有 ``compositor`` 时退回串行（只靠 JPEG 线程池
        重叠）。

        ⚠️ 后处理线程**只读**渲染器的共享状态（背景帧 / 增益图 / 中性图），
        不写 —— 那些在渲染开始前就全准备好了。
        """
        cv2 = self.cv2
        np = self.np
        out_dir.mkdir(parents=True, exist_ok=True)
        self._out_dir = out_dir
        count = 0
        total = int(params.shape[0])

        # AdaIN 调制信号（32 维嘴型参数 → 256 维 gamma/beta）**整段一次算完**。
        # 逐帧调用的话，光调度就要 ~6 ms —— 比 NPU 推理本身还贵，而且完全
        # 与帧数成正比。
        #
        # ⚠️ ``mouth_gain`` —— 嘴型幅度的**补偿倍数**。
        #
        # 换用同源 latent 之后（几何对齐优先，见上面的参考帧来源说明），
        # decoder 的嘴型先验会跟着形象自己的素材变（多数形象偏「闭嘴」）
        # ⇒ 同样大小的嘴型参数推出来的嘴张得**不一样**了。
        # 这个倍数把参数放大，调回想要的幅度 —— 几何不受影响（几何来自 latent）。
        #
        # 实测（形象 P1CgOolwJwkGaZLu3BDN6S_w，口腔暗像素）：k=1.0 → 498、
        # 1.3 → 881、1.6 → 1179、2.0 → 1522（线性）。
        #
        # ⚠️ **默认 1.0，别开全局倍数** —— 18 形象受控 A/B（同参数、同背景帧，
        # 只换 latent 源）实测：幅度比 old/new 是 **0.33 ~ 5.74**（17 倍），
        # 中位 1.47，而且**方向是双向的**（11/18 变小、7/18 变大）。
        #
        # 原因：旧代码的嘴张开幅度其实由**每个形象官方参考照的嘴状态**决定
        #（那张照嘴是张开的）⇒ 旧幅度本身就是个**偶然值**，不是标定目标。
        # ⇒ 想开补偿只能**逐形象**给倍数（查表），这里只提供手动能力。
        params_in = np.asarray(params, dtype=np.float32)
        if self.mouth_gain != 1.0:
            params_in = params_in * float(self.mouth_gain)
        params256 = self.bs_proj(params_in)

        if total <= 0:
            return 0

        # ---- GPU 合成路径：上下文不能跨线程，保持串行 ---- #
        if self.compositor is not None:
            for index in range(total):
                bg_id = self._bg_frame_id(self._bg_index(index + start_index, step))
                mouth = self._decode(self.ref_latents[bg_id],
                                     params256[index:index + 1])
                mouth = np.clip(np.asarray(mouth) / 2 + 0.5, 0, 1)
                mouth = (mouth[0].transpose(1, 2, 0) * 255).astype(np.uint8)
                self._write_frame(index + start_index,
                                  self._compose(bg_id, mouth))
                count += 1
                if progress_every and count % progress_every == 0:
                    self._emit_progress({"count": count, "total": total})
            if progress_every:
                self._emit_progress({"count": count, "total": total})
            return count

        # ---- parallel decode path: several RKNN contexts = several NPU cores ---- #
        decoders = self._parallel_decoders()
        if len(decoders) > 1:
            return self._render_parallel(decoders, params256, total,
                                         start_index, progress_every, step)

        # ---- CPU 合成路径：后处理线程跟 NPU 解码重叠 ---- #
        work: "Queue" = Queue(maxsize=POST_QUEUE_DEPTH)
        state = {"written": 0, "error": None}
        lock = threading.Lock()

        def _post_loop():
            while True:
                item = work.get()
                if item is None:
                    return
                if state["error"] is not None:
                    continue          # 已经在报错 —— 把剩下的丢掉，别让主线程堵死
                index, bg_id, mouth = item
                try:
                    self._write_frame(index, self._compose(bg_id, mouth))
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        state["error"] = exc
                    return
                with lock:
                    state["written"] += 1

        th = threading.Thread(target=_post_loop, name="avatar-post", daemon=True)
        th.start()
        try:
            for index in range(total):
                bg_id = self._bg_frame_id(self._bg_index(index + start_index, step))
                mouth = self._decode(self.ref_latents[bg_id],
                                     params256[index:index + 1])
                mouth = np.clip(np.asarray(mouth) / 2 + 0.5, 0, 1)
                mouth = (mouth[0].transpose(1, 2, 0) * 255).astype(np.uint8)
                work.put((index + start_index, bg_id, mouth))
                if progress_every and (index + 1) % progress_every == 0:
                    with lock:
                        written = state["written"]
                    self._emit_progress({"count": written, "total": total})
        finally:
            work.put(None)          # 收尾信号
            th.join()

        with lock:
            err = state["error"]
            written = state["written"]
        if err is not None:
            raise err
        if progress_every:
            self._emit_progress({"count": written, "total": total})
        return written


def load_renderer(avatar_dir: Path, size: int = 0,
                  on_progress: Optional[Any] = None):
    """按形象取渲染器（带 LRU 缓存）。

    ``avatar_dir`` 是**素材目录**（``<模型目录>/avatars/<id>/``），由调用方
    解析好传进来 —— SDK 不需要知道形象库怎么组织。
    """
    key = str(avatar_dir)
    renderer = _RENDERERS.get(key)
    if renderer is not None:
        _RENDERERS.move_to_end(key)
        return renderer
    # ⚠️ **素材就绪的判据是 decoder 的 RKNN**，不是 ``net_decode.pt`` ——
    # 后者只用来导出 ``bs_proj`` 权重（``bs_proj.npz``），运行时用不到。
    size = int(size or os.environ.get("WDNAI_AVATAR_RENDER_SIZE") or 384)
    npu_name = ("net_decode.rknn" if size == 256
                else "net_decode_{}.rknn".format(size))
    if not (avatar_dir / npu_name).is_file():
        raise RuntimeError(
            "形象素材缺失: {}（缺 {} —— 素材就绪的判据是 decoder 的 RKNN）".format(
                avatar_dir, npu_name))
    renderer = Renderer(avatar_dir, size=size, on_progress=on_progress)
    if RENDER_CACHE_SIZE <= 0:
        # ⚠️ **无缓存模式** —— 不留在内存里。调用方必须在用完后调
        # ``release_renderer``，否则 NPU 上下文 + 1.5 GB 素材就泄漏了。
        return renderer
    _RENDERERS[key] = renderer
    while len(_RENDERERS) > RENDER_CACHE_SIZE:
        old_key, old = _RENDERERS.popitem(last=False)
        # 淘汰也别销毁 NPU 上下文 —— 还回池子（嵌入式内存优化）。
        release_renderer(old)
        log("渲染器缓存淘汰: {}".format(old_key))
    return renderer


def _malloc_trim() -> None:
    """把 glibc 堆里**已释放但没还给 OS** 的内存还给系统。

    ⚠️ numpy 的大数组走 malloc ⇒ free 之后 glibc 常常**留在堆里**不还给
    OS（默认 trim 阈值 128 KB，但 arena 里的空洞未必触发 trim）⇒ 实测
    释放 1.1 GB 素材后 RSS 只掉了 838 MB,还有 ~270 MB 悬着。
    ``malloc_trim(0)`` 强制回收。
    """
    try:
        import ctypes  # noqa: PLC0415

        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:  # noqa: BLE001 —— 拿不到 libc 就算了,不影响正确性
        pass


def release_renderer(renderer: Any) -> None:
    """释放渲染器：**素材丢掉、NPU 上下文还回池子**。

    ⚠️ **嵌入式设备内存很贵** —— 真正占内存的是**素材**（latent 885 MB +
    背景帧 649 MB + 参考图 66 MB ≈ **1.6 GB**/形象），NPU 上下文只有
    ~37 MB/个 ⇒ **素材丢掉、上下文留着**：内存立刻还给系统，而下次作业
    还能直接复用上下文（省 ~1.6 s 的 ``rknn_init``）。

    ⚠️ 缓存开着（``WDNAI_AVATAR_RENDER_CACHE > 0``）时**不要**调这个 ——
    那样等于把缓存里的渲染器提前踢掉。
    """
    if renderer is None:
        return
    key = str(getattr(renderer, "avatar_dir", "") or "")
    if key and _RENDERERS.get(key) is renderer:
        _RENDERERS.pop(key, None)
    decoders = list(getattr(renderer, "decoders", None) or [])
    try:
        renderer.close(keep_decoders=True)
    except Exception:  # noqa: BLE001 —— 清理路径
        log("释放渲染器异常", exc_info=True)
    if decoders:
        _return_decoders(getattr(renderer, "avatar_dir", ""),
                         int(getattr(renderer, "size", 0) or 0), decoders)
    # glibc 可能把刚释放的内存留在堆里 ⇒ 强制还给 OS（嵌入式内存紧张）。
    _malloc_trim()
    log("释放渲染器: {}（素材已丢弃，NPU 上下文已还回池子）".format(
        key or getattr(renderer, "avatar_dir", "?")))


def release_all_renderers() -> int:
    """释放**所有**缓存里的渲染器（素材丢掉、NPU 上下文还回池子）。

    作业**正常结束**时用 ``release_after=True`` 就够了（就地释放，不用多
    走一次 RPC）；但**异常收尾**（用户按停、TTS 失败、RPC 超时）时那一段
    的 ``release_after`` 是 False ⇒ 渲染器会**留在缓存里**，1.6 GB 的素材
    一直占着 ⇒ 宿主在作业收尾时调这个，把素材全丢掉。

    ⚠️ NPU 上下文**不丢**（还回池子）—— 下次作业还能省 ~1.6 s 的
    ``rknn_init``，代价只有 ~37 MB/个。

    返回释放了几个渲染器。
    """
    n = 0
    for _key, renderer in list(_RENDERERS.items()):
        try:
            release_renderer(renderer)
            n += 1
        except Exception:  # noqa: BLE001 —— 清理路径
            log("批量释放渲染器异常", exc_info=True)
    _malloc_trim()
    if n:
        log("批量释放渲染器: {} 个".format(n))
    return n


__all__ = ["Renderer", "load_renderer", "release_renderer",
           "release_all_renderers", "close_all_renderers",
           "log", "RENDER_CACHE_SIZE"]
