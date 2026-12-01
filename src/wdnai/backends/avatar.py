"""数字人后端 —— 音频进、**视频帧**出。

这是 SDK 里第一个「输出不是文本」的模型后端。别的后端返回字符串（LLM）
或单张图（文生图），数字人返回的是**一整段帧序列**。

管线
====

.. code-block:: text

    音频 (PCM)
      → fbank 频谱      [NPU]  fbank_spec_b160000_fp16.rknn
      → mel + log + LFR [CPU]  numpy
      → encoder 隐状态  [NPU]  enc_b168_v4_fp16.rknn
      → 插值到 30 fps   [CPU]  numpy
      → 嘴型参数        [NPU]  model_1_w8a8_ah0.9999.rknn
      → 静音回中性 + 尾巴淡出 + 低通平滑 [CPU]  numpy / scipy
      → 逐帧解码        [NPU]  net_decode.rknn（每个形象一份）
      → 贴回背景 + 照片色彩校正 [CPU/GPU]  OpenCV / wdnav 离屏合成
      → 帧序列（VideoAttachment）
```

⚠️ **没有 CPU 兜底**：fbank / encoder / 嘴型 / decoder 全部只有 NPU 这一条
路，模型缺失或加载失败直接抛异常。

⚠️ **只用板载内置 NPU**（RK3588 自带，RKNN2 运行时），**不占 RK182x
EP 协卡** —— 所以在算力页上它是「本机 NPU only」实例。

零 torch
========

整条链路**不需要 PyTorch**：参考帧编码器与 AdaIN 调制投影都已改写成
numpy / OpenCV 等价实现（见 :mod:`wdnai.avatar.encoder` 与
:mod:`wdnai.avatar.bs_proj`）。SDK 依赖里也没有 torch。
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..attachment import Attachment, VideoAttachment
from ..model import ModelSpec

#: 嘴型模型推理的窗口长度（30 帧 = 1 秒）。
WINDOW_FRAMES = 30
#: 相邻窗口的交叉淡化帧数（原版 ``FRAG``）。
FRAG = 6
#: 窗口每次前进的帧数（12 帧 = 0.4 秒）。
STEP_FRAMES = 12
#: 尾巴淡出到中性表情的帧数。
TAIL_PAD = 5
#: 低通平滑：4 阶 Butterworth，cutoff 10 Hz，采样率 30 Hz（与原版一致）。
SMOOTH_ORDER = 4
SMOOTH_CUTOFF_HZ = 10.0
SMOOTH_FS = 30.0


def _pcm_to_float32_mono(pcm: bytes, n_channels: int, sample_width: int) -> np.ndarray:
    """裸 PCM → float32 单声道，幅度归一化到 [-1, 1]。

    与 ASR 后端的同名工具同构（见 ``backends/asr.py``）—— 音频在 RPC 通道上
    是**裸 PCM**，没有容器头，所以解码由这里做。
    """
    if sample_width == 2:
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 1:
        arr = np.frombuffer(pcm, dtype=np.uint8).astype(np.float32)
        arr = (arr - 128.0) / 128.0
    elif sample_width == 4:
        arr = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError("不支持的 sample_width: {}".format(sample_width))
    if n_channels > 1:
        usable = (len(arr) // n_channels) * n_channels
        arr = arr[:usable].reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _subsample_params(params: np.ndarray, step: float) -> np.ndarray:
    """按步长抽嘴型参数（``step = 源帧率 / 输出帧率``）。

    * ``step == 1`` ⇒ 原样返回；
    * **整数**步长 ⇒ ``params[::step]``（老路，零拷贝视图）；
    * **小数**步长 ⇒ 分数抽帧：第 ``i`` 个输出帧取源帧
      ``round(i * step)``。

    ⚠️ **为什么需要小数步长** —— 源是 30 fps，输出帧率要能取 15 / 24 / 30：
    15 ⇒ step 2（整数），**24 ⇒ step 1.25（不是整数）**。取整规则用
    「四舍五入」⇒ 输出帧 ``i`` 的时间是 ``i / 24`` 秒，源帧索引
    ``round(i * 1.25)`` ⇒ 两者严格对齐（误差 < 半帧 = 17 ms）。

    代价：30 → 24 不是整数比 ⇒ 帧间距不均匀（1、2、1、1、1、2…），
    平均 1.25 帧 ⇒ 观感上是稳定的 24 fps。
    """
    step = float(step)
    if step <= 1.0 + 1e-9 or params.shape[0] == 0:
        return params
    if abs(step - round(step)) < 1e-9:
        return params[::int(round(step))]
    n = int(params.shape[0])
    idx: List[int] = []
    i = 0
    while True:
        j = int(i * step + 0.5)
        if j >= n:
            break
        idx.append(j)
        i += 1
    return params[np.asarray(idx, dtype=np.intp)]


def smooth_mouth_params(params: np.ndarray) -> np.ndarray:
    """嘴型参数低通平滑。

    与原版 ``Audio2Mouth.mouth_smooth`` 一致：4 阶 Butterworth 低通
    （cutoff 10 Hz，采样率 30 Hz）+ ``filtfilt`` 双向滤波。
    """
    if params.ndim != 2 or params.shape[0] < 3:
        return params
    from scipy.signal import butter, filtfilt  # noqa: PLC0415 —— 重依赖，懒加载

    b, a = butter(SMOOTH_ORDER, SMOOTH_CUTOFF_HZ, fs=SMOOTH_FS, btype="low")
    return filtfilt(b, a, params, padtype=None, axis=0).astype(np.float32)


class AvatarBackend:
    """数字人后端 —— 音频 → 逐帧视频。

    由 :func:`wdnai.backends.build_backend` 按 ``spec.kind == "avatar"``
    构造；也���直接 ``AvatarBackend(spec)`` 用。
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        npu: Optional[int] = None,
        device_id: Optional[Any] = None,
        **options: Any,
    ) -> None:
        self.spec = spec
        self.npu = npu
        self.device_id = device_id
        self._options = options
        self._model_dir = Path(spec.avatar_model_dir) if spec.avatar_model_dir else None
        if self._model_dir is None:
            raise ValueError(
                "avatar 后端需要 spec.avatar_model_dir —— 用 "
                "SystemLanguageModel.lite_avatar() 造 spec")
        self._mouth = None  # 嘴型模型 NPU（懒加载）
        #: **渲染中标志** —— ``release()`` 不能在渲染跑着的时候释放素材
        #: （worker 正在读那些 latent / 背景帧 ⇒ 踩已释放的内存）。
        self._rendering = False

    # ------------------------------------------------------------------ #
    # 懒加载的部件
    # ------------------------------------------------------------------ #
    def warmup(self) -> None:
        """把 NPU 上下文和参考帧预热好（worker 启动期就跑）。

        ⭐ 为什么要单独一个钩子：嘴型模型、fbank 前端、encoder、decoder
        **全是懒加载**的 —— 第一次渲染要额外付：

        * 嘴型模型 RKNN 上下文 init（~400 ms）
        * fbank / encoder 的 RKNN 上下文 init（~2.2 s）
        * **decoder RKNN 上下文 + 150 张参考帧的隐特征编码**（~4.4 s）

        实测：worker 刚起来时的第一次渲染 **19.2 s**，热态只要 **11.1 s** ——
        差的 8 s 全是这些一次性 init。挪到 session 构造期（worker 的
        ``load`` 阶段，算力页显示「加载中」），用户点的第一次渲染就是热态。

        形象无关的部分（嘴型 / fbank / encoder）一定预热；decoder 需要一个
        具体形象才建得起来 —— 用 ``WDNAI_AVATAR_WARMUP_AVATAR`` 指定
        （worker manifest 的 ``env`` 里配）。不配就只预热形象无关的部分。

        幂等：各 loader 内部判空，重复调用不会重复 init。预热失败**不**
        该让模型起不来 —— 真正的初始化会在第一次渲染时再试一次。
        """
        import logging  # noqa: PLC0415

        log = logging.getLogger(__name__)

        def _try(label, fn):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 —— 预热失败不致命
                log.warning("avatar warmup: %s 失败（不影响首次渲染重试）: %s",
                            label, exc)

        # ---- 形象无关 ---- #
        _try("嘴型模型", self._mouth_npu)
        _try("scipy.signal", self._warm_scipy)

        def _warm_features():
            from ..avatar import features as feat_mod  # noqa: PLC0415

            feat_mod.set_model_dir(self._model_dir)
            feat_mod._load_fbank_npu()      # noqa: SLF001 —— 同一包内的私有加载器
            feat_mod._load_encoder_npu()    # noqa: SLF001

        _try("fbank/encoder", _warm_features)

        # ---- 形象相关：decoder + 参考帧 ---- #
        warm_id = (os.environ.get("WDNAI_AVATAR_WARMUP_AVATAR") or "").strip()
        if warm_id:
            avatar_dir = self._model_dir / "avatars" / warm_id
            if avatar_dir.is_dir():
                def _warm_decoder():
                    from ..avatar.renderer import release_renderer  # noqa: PLC0415

                    r = self._renderer(avatar_dir)
                    # ⚠️ 预热完**立刻释放素材** —— 嵌入式设备内存很贵，一个
                    # 渲染器的素材（latent + 背景帧 + 参考图）就要 **1.6 GB**，
                    # 不能为了预热就一直挂在 worker 里。
                    #
                    # NPU 上下文（~37 MB/个）**还回上下文池** ⇒ 预热仍然有效：
                    # 下次作业直接复用，省掉 rknn_init（3 个上下文 ~1.6 s）。
                    release_renderer(r)

                _try("decoder/参考帧({})".format(warm_id), _warm_decoder)
            else:
                log.warning("avatar warmup: 形象目录不存在 %s", avatar_dir)

    @staticmethod
    def _warm_scipy() -> None:
        """把 ``scipy.signal`` 预热起来（**省掉第一次渲染的 1 秒**）。

        ⚠️ ``smooth_mouth_params`` 里的
        ``from scipy.signal import butter, filtfilt`` 是**懒加载**的 ——
        第一次调用要 import scipy（实测 ~1 s），而它正好落在**第一次渲染**
        的关键路径上 ⇒ worker 刚起来时用户第一次点「开始说话」要多等 1 秒。

        这里 import 之外还**跑一次** filtfilt（scipy 的首次调用还要建缓存）。
        """
        import numpy as np
        from scipy.signal import butter, filtfilt  # noqa: PLC0415

        b, a = butter(SMOOTH_ORDER, SMOOTH_CUTOFF_HZ, fs=SMOOTH_FS, btype="low")
        filtfilt(b, a, np.zeros((30, 32), dtype=np.float32), padtype=None, axis=0)

    def _mouth_npu(self):
        if self._mouth is not None:
            return self._mouth
        from ..avatar.rknn2 import LiteAvatarNPU  # noqa: PLC0415

        path = self._model_dir / "model_1_w8a8_ah0.9999.rknn"
        if not path.is_file():
            raise RuntimeError("嘴型模型不存在: {}".format(path))
        npu = LiteAvatarNPU(str(path))
        npu.load()
        self._mouth = npu
        return npu

    def _renderer(self, avatar_dir: Path, on_progress=None):
        from ..avatar.renderer import load_renderer  # noqa: PLC0415

        return load_renderer(
            avatar_dir,
            size=int(self.spec.avatar_render_size or 384),
            on_progress=on_progress,
        )

    # ------------------------------------------------------------------ #
    # 嘴型参数推理
    # ------------------------------------------------------------------ #
    def _infer_mouth(self, au: np.ndarray) -> np.ndarray:
        """特征 ``[T, 50, 512]`` → 嘴型参数 ``[T', 32]``（NPU 上跑）。

        窗口化逻辑复刻原版（``audio2mouth_cpu.py``）：

        * 窗口每次前进 ``STEP_FRAMES``（12 帧 = 0.4 秒），窗口长 30 帧；
        * 第 0 窗给出前 24 帧（``tt ∈ [0, 24)``）；
        * 之后每窗用 ``tt ∈ [6, 24)`` 覆盖到**全局帧号**上：落在已有帧
          上的位置做交叉淡化，其余追加；
        * 最后一窗用 ``tt ∈ [6, 30)`` 把尾巴补齐。
        """
        npu = self._mouth_npu()
        total = int(au.shape[0])
        if total == 0:
            return np.zeros((0, 32), dtype=np.float32)

        res: List[np.ndarray] = []
        start_frame = 0
        while True:
            is_last = start_frame + WINDOW_FRAMES >= total
            if is_last:
                # 最后一窗取最后满 30 帧；不足 30 帧（音频太短）就在**前面**
                # 补第一帧，保证时间轴对齐。
                start_frame = max(0, total - WINDOW_FRAMES)
                chunk = au[start_frame:total]
                if chunk.shape[0] < WINDOW_FRAMES:
                    pad = np.repeat(chunk[:1], WINDOW_FRAMES - chunk.shape[0], axis=0)
                    chunk = np.concatenate([pad, chunk], axis=0)
            else:
                chunk = au[start_frame:start_frame + WINDOW_FRAMES]

            mouth = npu.infer(chunk)          # [30, 32]
            # 窗口内取哪几帧 —— 逐条对齐原版 ``audio2mouth_cpu.py``：
            #
            # * **第 0 窗**给前 24 帧（``tt ∈ [0, 24)``）—— 音频的头 6 帧
            #   归它管，没有"前一窗"可以交叉淡化；
            # * 之后的窗给 ``tt ∈ [6, 24)``（与前一窗交叉淡化 6 帧）；
            # * 最后一窗给 ``tt ∈ [6, 30)``（把尾巴补齐）。
            #
            # ⚠️ 第 0 窗**不能**也用 ``[6, 24)``：那样音频的头 6 帧（0.2 秒）
            # 永远没人写，而 ``res`` 是 list（append 从 frame_id=6 开始）⇒
            # ``res[j]`` 实际对应音频第 ``j+6`` 帧 ⇒ **嘴型整体早 200 ms**。
            # 分段渲染时每一段都独立推一遍 ⇒ 每段边界再跳一次 200 ms。
            if start_frame == 0:
                tt_range = (range(WINDOW_FRAMES) if is_last
                            else range(WINDOW_FRAMES - FRAG))
            else:
                tt_range = (range(FRAG, WINDOW_FRAMES) if is_last
                            else range(FRAG, WINDOW_FRAMES - FRAG))
            for tt in tt_range:
                frame_id = start_frame + tt
                val = mouth[tt]
                if frame_id < len(res):
                    scale = min((len(res) - frame_id) / FRAG, 1.0)
                    res[frame_id] = (1.0 - scale) * val + scale * res[frame_id]
                else:
                    res.append(val)
            if is_last:
                break
            start_frame += STEP_FRAMES
        return np.asarray(res, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 静音 / 尾巴
    # ------------------------------------------------------------------ #
    @staticmethod
    def _neutral_pose(avatar_dir: Path) -> Optional[np.ndarray]:
        """中性表情（32 维嘴型参数）—— **每个形象各有一份**。"""
        path = Path(avatar_dir) / "neutral_pose.npy"
        if not path.is_file():
            return None
        try:
            return np.load(str(path)).astype(np.float32)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _apply_silence(
        params: np.ndarray,
        neutral: Optional[np.ndarray],
        silence_scale: Optional[List[float]],
    ) -> np.ndarray:
        """静音段把嘴型参数拉回中性表情（原版 ``make_silence``）。

        原版用 pydub 的 ``detect_silence``；这里用等价的能量判据：
        帧能量低于「全段峰值 - 30 dB」即视为静音。
        """
        if neutral is None or params.size == 0 or not silence_scale:
            return params
        scale = np.asarray(silence_scale, dtype=np.float32)
        if scale.size == 0:
            return params
        # 与原版一致：前后各补 2 帧边缘值，再做 [0.1,0.2,0.4,0.2,0.1] 卷积
        scale = np.pad(scale, 2, mode="edge")
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
        scale = np.convolve(scale, kernel, mode="same")[2:-2]
        scale = scale[: params.shape[0]]
        neutral_vec = (neutral[: params.shape[1]] if neutral.shape[0] >= params.shape[1]
                       else np.resize(neutral, params.shape[1]))
        out = params.copy()
        out[: scale.shape[0]] = (
            params[: scale.shape[0]] * (1.0 - scale[:, None])
            + neutral_vec[None, :] * scale[:, None]
        )
        return out

    @staticmethod
    def _pad_tail(params: np.ndarray, neutral: Optional[np.ndarray]) -> np.ndarray:
        """尾巴淡出到中性表情（原版 ``padding_last``）。"""
        if neutral is None or params.size == 0:
            return params
        neutral_vec = (neutral[: params.shape[1]] if neutral.shape[0] >= params.shape[1]
                       else np.resize(neutral, params.shape[1]))
        pad = []
        for k in range(TAIL_PAD):
            scale = max((TAIL_PAD - k - 1) / TAIL_PAD, 0.0)
            pad.append((params[-1] - neutral_vec) * scale + neutral_vec)
        return np.concatenate([params, np.asarray(pad, dtype=np.float32)], axis=0)

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def run_audio(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        n_channels: int = 1,
        sample_width: int = 2,
        **overrides: Any,
    ) -> Tuple[str, List[Attachment]]:
        """音频 → 逐帧视频。

        返回 ``(text, attachments_out)`` —— 这是 wdnai 后端统一的返回形状：

        * ``text`` 是 **JSON 摘要**（帧数 / 帧率 / 时长 / 各段耗时）；
        * ``attachments_out[0]`` 是 :class:`~wdnai.attachment.VideoAttachment`
          —— 帧序列（每帧一段 JPEG）。

        ``overrides``
        ----------
        ``avatar_id``
            **必填** —— 用哪个形象的素材（``<模型目录>/avatars/<id>/``）。
        ``fps``
            **源**帧率（嘴型参数的时间分辨率，默认 30）。
        ``stride``
            抽帧步长 = ``源帧率 / 输出帧率``。默认 1（即 30 fps 输出）。

            ⚠️ **可以是小数** —— 输出帧率不是 30 的约数时用它做分数抽帧：
            ``1.25`` ⇒ 24 fps（每 1.25 个源帧取 1 个），
            ``2`` ⇒ 15 fps。整数步长仍然是 ``params[::stride]`` 那条老路。
        ``progress``
            可选的进度回调 ``callable(dict)``。
        ``tail_pad``
            尾巴要不要淡出到中性表情（默认要）。分段渲染时**只有最后一段**
            才传 ``False`` —— 每段都补尾巴会让帧号跟音频对不齐。
        """
        from ..avatar import features as feat_mod  # noqa: PLC0415
        from ..avatar.renderer import release_renderer  # noqa: PLC0415

        avatar_id = str(overrides.pop("avatar_id", "") or "").strip()
        if not avatar_id:
            raise ValueError(
                "avatar_render 需要 avatar_id —— 数字人没有默认形象，"
                "必须显式指定用哪个形象的素材")
        fps = int(overrides.pop("fps", 30) or 30)
        stride = max(1.0, float(overrides.pop("stride", 1) or 1))
        on_progress = overrides.pop("progress", None)
        #: 帧输出目录（可选）。给了的话**帧直接落在这个目录里**，
        #: 调用方可以在渲染**进行中**就去读 —— 首帧不用等整段渲完。
        out_dir = overrides.pop("out_dir", None)
        used_out_dir = bool(out_dir)
        #: **帧号偏移** —— 分段渲染时用。
        #:
        #: fbank 的桶是定长的（160000 采样 ≈ 10 秒 @16 kHz），所以超过 10 秒
        #: 的音频必须切成几段渲。分段时每段从 0 开始编号会互相覆盖 ⇒
        #: 靠这个偏移让**帧号在整个作业里连续**（调用方按帧号顺序拼帧、
        #: 按帧号取帧播放）。
        frame_offset = int(overrides.pop("frame_offset", 0) or 0)
        #: **尾巴淡出**要不要做（默认要）。
        #:
        #: 分段渲染时**只有最后一段**才补尾巴 —— 每段都补的话，每段会多出
        #: ``TAIL_PAD`` 帧，帧号就跟音频对不齐了（段与段之间会累积漂移）。
        tail_pad = bool(overrides.pop("tail_pad", True))
        #: **渲完这一段之后把渲染器释放掉**（默认否）。
        #:
        #: ⚠️ **嵌入式设备内存很贵** —— 一个渲染器要占 1.5 GB（latent
        #: 885 MB + 背景帧 649 MB + 参考图 66 MB）+ 3 个 NPU 上下文
        #: （~111 MB）⇒ 作业之间挂着它没法接受。
        #:
        #: ⇒ 宿主在**最后一段**传 ``release_after=True`` ⇒ 作业一结束
        #: 内存立刻还给系统。段与段之间**不**释放（同一作业要复用同一个
        #: 渲染器 —— 重建一次要 2.7 s,一个 20 s 的作业有 3 段,重建 3 次
        #: 就白扔 8 s）。
        release_after = bool(overrides.pop("release_after", False))

        model_dir = self._model_dir
        avatar_dir = model_dir / "avatars" / avatar_id
        if not avatar_dir.is_dir():
            raise RuntimeError("形象素材不存在: {}".format(avatar_dir))

        feat_mod.set_model_dir(model_dir)
        t_all = time.time()

        # ---- ① 特征（fbank + encoder 都在 NPU） ---- #
        self._rendering = True
        try:
            wav = _pcm_to_float32_mono(pcm_bytes, n_channels, sample_width)
            info = feat_mod.extract_features(wav, sample_rate)
            au = info["au"]
            silence_scale = info.get("silence_scale")

            # ---- ② 嘴型参数（NPU） ---- #
            t0 = time.time()
            params = self._infer_mouth(au)
            mouth_ms = int((time.time() - t0) * 1000)

            # ---- ③ 静音回中性 + 尾巴淡出 ---- #
            neutral = self._neutral_pose(avatar_dir)
            params = self._apply_silence(params, neutral, silence_scale)
            if tail_pad:
                params = self._pad_tail(params, neutral)

            # ---- ④ 低通平滑 ---- #
            t0 = time.time()
            params = smooth_mouth_params(params)
            smooth_ms = int((time.time() - t0) * 1000)
        except Exception:
            # 渲染没跑起来 ⇒ 别把「渲染中」标志挂住（否则之后永远不释放）。
            self._rendering = False
            raise

        # ---- ⑤ 渲染 ---- #
        t0 = time.time()
        renderer = self._renderer(avatar_dir, on_progress=on_progress)
        # stride 在**切参数**时做（渲染器只管按给定的参数出帧）——
        # 与原引擎的 op_render 一致。
        render_params = _subsample_params(params, stride)

        try:
            if out_dir:
                # 帧直接写进调用方给的目录 —— 调用方能在渲染过程中读到半截成果。
                # 这条路**不回收附件**：帧已经在盘上，再走一遍
                # /dev/shm 传回主进程纯属浪费（136 帧 ≈ 8 MB）。
                target = Path(out_dir)
                target.mkdir(parents=True, exist_ok=True)
                count = renderer.render(render_params, target,
                                        start_index=frame_offset, step=stride)
                frames: List[bytes] = []
            else:
                with tempfile.TemporaryDirectory(prefix="avatar-frames-") as td:
                    out_dir = Path(td)
                    count = renderer.render(render_params, out_dir, step=stride)
                    frames = []
                    for i in range(count):
                        p = out_dir / ("{:05d}.jpg".format(i))
                        if not p.is_file():
                            break
                        frames.append(p.read_bytes())
        finally:
            # 渲染结束（无论成功失败）⇒ 不再是「渲染中」。
            self._rendering = False
            # ⚠️ **无缓存模式**：渲染器不留在内存里 ⇒ 作业一结束就把
            # NPU 上下文和那 1.5 GB 的素材（latent / 背景帧）还给系统。
            # 嵌入式设备内存很贵，作业之间挂着 1.5 GB 没法接受。
            #
            # 宽度/高度/后端名**先取出来** —— 释放后渲染器就空了。
            width = int(getattr(renderer, "frame_width", 0) or 0)
            height = int(getattr(renderer, "frame_height", 0) or 0)
            decoder_backend = renderer.decoder_backend
            if release_after:
                release_renderer(renderer)
        render_ms = int((time.time() - t0) * 1000)

        # 帧数：走 out_dir 时帧在盘上（不在附件里），走附件时数附件。
        n_frames = len(frames) if frames else count

        summary: Dict[str, Any] = {
            "avatar_id": avatar_id,
            "frame_count": n_frames,
            "fps": int(round(fps / stride)) if stride else fps,
            "stride": stride,
            "duration_s": info.get("duration_s", 0.0),
            "width": width,
            "height": height,
            "decoder_backend": decoder_backend,
            "features_ms": int(info.get("features_ms", 0)),
            "mouth_ms": mouth_ms,
            "smooth_ms": smooth_ms,
            "render_ms": render_ms,
            "total_ms": int((time.time() - t_all) * 1000),
            #: 帧落在哪儿（走 out_dir 时有值）—— 调用方靠它知道去哪儿读帧。
            "out_dir": str(out_dir) if used_out_dir else "",
        }
        text = json.dumps(summary, ensure_ascii=False)
        if not frames:
            # out_dir 模式：帧已经在盘上，不走附件（省掉一次几 MB 的传输）。
            return text, []
        return text, [VideoAttachment(
            frames,
            fps=float(summary["fps"]),
            width=width,
            height=height,
        )]

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def release(self) -> Dict[str, Any]:
        """把缓存里的**渲染器素材**全丢掉（作业收尾时调用）。

        为什么需要它：作业**正常结束**时宿主在最后一段传
        ``release_after=True``，渲染器就地释放；但**异常收尾**（用户按停、
        TTS 失败、RPC 超时）时那一段并没有 ``release_after`` ⇒ 渲染器会留在
        缓存里，**1.6 GB 的素材**（latent 885 MB + 背景帧 649 MB + 参考图
        66 MB）一直占着 ⇒ 嵌入式设备上这没法接受。

        嵌入式设备内存很贵 ⇒ 作业之间不该常驻素材。NPU 上下文**不丢**
        （还回池子，~37 MB/个），下次作业还能省 ~1.6 s 的 ``rknn_init``。
        """
        from ..avatar.renderer import release_all_renderers  # noqa: PLC0415

        if self._rendering:
            # ⚠️ 渲染正在跑 —— 现在释放会让 worker 读到**已释放**的内存
            # （latent / 背景帧）⇒ 段错误 / 画面花。跳过，让调用方稍后再试。
            return {"released": 0, "skipped": "渲染中"}
        n = release_all_renderers()
        return {"released": n}

    def run_text(self, prompt: str, **overrides: Any) -> Tuple[str, List[Attachment]]:
        """**不支持** —— 数字人后端只吃音频。

        wdnai 的 ``_dispatch_sync`` 在「没有附件」的请求上会调
        ``backend.run_text(...)``（退而求其次调 ``backend.run``）。数字人
        没有 ``run()`` ⇒ 以前这种请求会炸成
        「AttributeError: 'AvatarBackend' object has no attribute 'run'」，
        在 worker 日志里完全看不出「是发错请求了」。这里显式报一句话。
        """
        raise RuntimeError(
            "数字人后端只接受音频附件（audio/pcm）—— 文本请求请走 "
            "avatar_render 动词（带 avatar_id）。收到的是纯文本请求。")

    def close(self) -> None:
        from ..avatar.renderer import close_all_renderers  # noqa: PLC0415

        close_all_renderers()
        if self._mouth is not None:
            try:
                self._mouth.close()
            except Exception:  # noqa: BLE001 —— 清理路径尽力而为
                pass
            self._mouth = None


__all__ = [
    "AvatarBackend",
    "smooth_mouth_params",
    "WINDOW_FRAMES",
    "FRAG",
    "STEP_FRAMES",
    "TAIL_PAD",
]
