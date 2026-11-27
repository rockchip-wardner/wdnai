"""Paraformer 特征提取 —— fbank / encoder 都在 RK3588 内置 NPU 上。

流程：音频 → fbank 频谱（**NPU**）→ mel+log（LFR，CPU numpy）→ encoder
（**NPU**）→ 插值到 30 fps（CPU numpy）。

这段代码原本住在数字人卡片的 ``engine_main.py`` 里（跑在带 torch 的独立
venv 的子进程里）。现在它搬进了 SDK：算力 worker 直接调用它，
**不再需要独立进程、不再需要 torch**。

⚠️ **没有 CPU 兜底**：fbank 与 encoder 都只有 NPU 这一条路，
模型加载失败 / 推理失败直接抛异常。
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

#: encoder NPU 模型文件名（放在**模型目录**下，不在形象目录里）。
ENCODER_NPU_FILE = "enc_b168_v4_fp16.rknn"
#: fbank 前端 NPU 模型文件名（定长桶 160000 采样 ≈ 10 秒音频）+ fp16。
FBANK_NPU_FILE = "fbank_spec_b160000_fp16.rknn"
#: encoder 模型里折进去的缩放系数 c（输出需乘回 1/c）。
ENCODER_NPU_SCALE = 0.02
#: LFR 参数（funasr frontend_conf：lfr_m=7, lfr_n=6 → 80 维 fbank 拼成 560 维）。
LFR_M = 7
LFR_N = 6

#: 目标采样率（Paraformer 前端）。
TARGET_SAMPLE_RATE = 16000
#: 目标帧率（嘴型参数是 30 fps）。
TARGET_FPS = 30

#: 懒加载的 NPU 模型（模块级缓存，进程常驻）。
_ENCODER_NPU: Any = None
_FBANK_NPU: Any = None

#: 模型目录（RKNN 权重所在处）。由 :func:`set_model_dir` 设置 ——
#: AvatarBackend 构造时从 ``spec.avatar_model_dir`` 传进来。
_MODEL_DIR: Optional[Path] = None


def set_model_dir(path: Any) -> None:
    """告诉本模块模型目录（fbank / encoder 的 RKNN 权重所在处）。

    必须在**第一次**调用 :func:`extract_features` 之前设置。
    """
    global _MODEL_DIR
    _MODEL_DIR = Path(path)


def log(msg: str) -> None:
    """往 stderr 写一行日志（stdout 是协议通道，不能占用）。"""
    import sys
    sys.stderr.write("[avatar.features] {}\n".format(msg))
    sys.stderr.flush()


def _load_encoder_npu():
    """加载 encoder 的 RKNN 模型（RK3588 内置 NPU），只做一次。

    模型 ``enc_b168_v4_fp16.rknn``：**定长桶**（L_max=168 帧，约 10 秒音频）
    的 Paraformer SANM encoder，**fp16**（不量化）。

    为什么是定长桶
    ==============
    encoder 帧数 ``L`` = kaldi.fbank 帧数 ≈ 音频秒数 × 16.67（实测
    ``L = ⌊samples/960⌋ + 1``，60 ms 一帧），线上时长不固定。试过的两条路
    都不通：

    * **动态 shape**（ilens 长度可变）：ONNX 导出和 RKNN 构建都成功，但
      **RK3588 的 RKNN2 runtime 2.5.0 不支持** —— 板端 ``rknn_inputs_set``
      直接抛 ``std::out_of_range``（连 ``y = x*2`` 这样的最小例子也崩）；
      工具包的 PC 模拟器也只接受声明的那一个 shape。

    * **补零到桶长 B、mask 跟着 B 走**：padding 帧参与 attention，污染
      真实帧 —— 实测帧 0 的 cos 就掉到 0.77~0.97，尾部误差达 absmax 的
      76%~92%。

    本模型的做法：序列补零到桶长，但 **mask 按真实长度 L 判定 padding**，
    padding 帧的注意力权重**严格为 0**，完全不污染真实帧。

    为什么是 fp16 而不是 w8a8
    ========================
    w8a8 桶模型实测 **cos 最低 0.185**（深层隐状态幅值冲到 2.4e4，
    per-tensor int8 的 scale 把动态范围压扁了），而且 **415 ms 比 fp16 的
    静态模型还慢**（int8 的反量化开销）。fp16 没有 scale 问题，静态模型
    cos 高达 0.999998。

    ⚠️ **掩码是逐位置向量**（见 rknn2.py 的详细说明）：模型第二个输入是
    ``keep`` [1, L_max]（1=有效帧），由 ``ParaformerEncoderNPU`` 按真实帧长
    生成。让图里从 ilens 自己推导掩码（funasr 原版的 ``mask.eq(0)`` 或纯算术
    的 ``clamp(ilens-arange(L),0,1)``）都不行 —— fp16 下负偏移用 -1e9 会
    溢出成 -inf 让 softmax 产 NaN。

    ⚠️ **桶长与耗时是 O(L²)**（attention 全序列）：实测板端真 NPU
    L_max=93 → 83.6 ms（fp16）；256 → 780 ms；512 → 2542 ms（比 CPU 还慢）。
    L_max=168 约 600 ms。
    """
    global _ENCODER_NPU
    if _ENCODER_NPU is not None:
        return _ENCODER_NPU
    assert _MODEL_DIR is not None, "模型目录未设置（先调 set_model_dir）"
    path = _MODEL_DIR / ENCODER_NPU_FILE
    if not path.is_file():
        raise RuntimeError("encoder NPU 模型不存在: {}".format(path))
    from .rknn2 import ParaformerEncoderNPU  # noqa: PLC0415

    t0 = time.time()
    enc = ParaformerEncoderNPU(str(path), scale=ENCODER_NPU_SCALE)
    enc.load()
    _ENCODER_NPU = enc
    log("encoder NPU 就绪（桶长 {} 帧），用时 {:.1f}s".format(
        enc._lmax, time.time() - t0))
    return _ENCODER_NPU


def _mel_matrix_np():
    """kaldi ``get_mel_banks(80, n_fft=512)`` 的 numpy 复刻 → ``[257, 80]``。

    torchaudio.compliance.kaldi.get_mel_banks 的逐行等价实现：
    mel 刻度 ``1127·ln(1+f/700)``，每个滤波器是三角形，num_fft_bins=256，
    右侧补一列 0（对应 Nyquist）。
    """
    import math

    import numpy as np

    fs, n_fft, num_bins = 16000, 512, 80
    low_freq, high_freq = 20.0, 0.0
    num_fft_bins = n_fft // 2
    nyquist = 0.5 * fs
    high_freq = high_freq + nyquist if high_freq <= 0.0 else high_freq

    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    mel_low = mel(low_freq)
    mel_high = mel(high_freq)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)

    idx = np.arange(num_bins).reshape(-1, 1)
    left = mel_low + idx * mel_delta
    center = mel_low + (idx + 1.0) * mel_delta
    right = mel_low + (idx + 2.0) * mel_delta

    m = mel((fs / n_fft) * np.arange(num_fft_bins)).reshape(1, -1)
    up = (m - left) / (center - left)
    down = (right - m) / (right - center)
    bins = np.maximum(np.zeros((1,)), np.minimum(up, down))
    bins = np.concatenate([bins, np.zeros((bins.shape[0], 1))], axis=1)
    return np.ascontiguousarray(bins.T.astype(np.float32))    # [257, 80]


#: mel 滤波矩阵（进程级缓存，只算一次）
_MEL_T = None


def _mel_log_np(spec, t_real):
    """NPU 频谱 → fbank（log 域），**CPU fp32**。

    ``spec``: [T_max, 514]（前 257 列 Re，后 257 列 Im）。

    为什么 mel+log 不放 NPU：fp16 最小正规数 6.1e-5，而 ``re²+im²`` 在
    ``|X| < 2.4e-4`` 时直接下溢，弱 bin 误差 100%（详见 rknn2.py）。
    fp32 下没有这个问题，mel 滤波矩阵也是 fp32 累加（与 kaldi 一致）。

    kaldi 的定义是 ``log(max(mel·32768², eps))``，这里等价地先乘 2^30
    （= 32768²）再取 log。
    """
    global _MEL_T
    import numpy as np

    if _MEL_T is None:
        _MEL_T = _mel_matrix_np()
    n_bins = _MEL_T.shape[0]
    re = np.ascontiguousarray(spec[:t_real, :n_bins], dtype=np.float32)
    im = np.ascontiguousarray(spec[:t_real, n_bins:], dtype=np.float32)
    power = re * re + im * im                    # [T, 257] fp32
    mel = power @ _MEL_T                          # [T, 80] fp32
    np.maximum(mel, 0.0, out=mel)
    mel *= float(1 << 30)                         # = 32768²
    np.maximum(mel, float(np.finfo(np.float32).eps), out=mel)
    return np.log(mel)


def _load_fbank_npu():
    """加载 fbank 前端（频谱）的 RKNN 模型（RK3588 内置 NPU），只做一次。

    模型 ``fbank_spec_b160000_fp16.rknn``：**定长桶**（N_max=160000 采样，约 10
    秒音频）的 **DFT 频谱**，fp16。

    为什么能搬上 NPU
    ===============
    kaldi 的 fbank 前半段（分帧 → 逐帧去 dc offset → 逐帧 preemphasis →
    逐帧加窗 → 补零到 512 → rfft）都是**逐帧**的，所以：

    * 每帧只依赖自己窗口内的采样点 ⇒ 音频补零到定长桶后，**前 T_real 帧
      的输出与真实长度完全一致**（实测 max_abs=0）；
    * ``rfft`` 用 **DFT 矩阵乘**替代（实部/虚部分开），数学上完全等价。

    ⚠️ 与 CPU 版（funasr WavFrontend）的两处**有意差异**：
    * **dither 关闭**：funasr 用 ``dither=1.0``，会在分帧后加随机高斯噪声
      —— 同一段音频每次推理结果都不同。本模型是确定性的。
    * **mel 滤波 + log 在 CPU**（fp32）：fp16 的平方会下溢，见
      rknn2.py::ParaformerSpecNPU。耗时约 4 ms。
    * **LFR 仍在 CPU**：LFR 的边界重复填充依赖真实帧数 T_real。CPU 上按真实
      帧数做，零误差，耗时 0.9 ms。
    """
    global _FBANK_NPU
    if _FBANK_NPU is not None:
        return _FBANK_NPU
    assert _MODEL_DIR is not None, "模型目录未设置（先调 set_model_dir）"
    path = _MODEL_DIR / FBANK_NPU_FILE
    if not path.is_file():
        raise RuntimeError("fbank NPU 模型不存在: {}".format(path))
    from .rknn2 import ParaformerSpecNPU  # noqa: PLC0415

    t0 = time.time()
    fb = ParaformerSpecNPU(str(path))
    fb.load()
    _FBANK_NPU = fb
    log("fbank NPU 就绪（桶长 {} 采样 / {} 帧），用时 {:.1f}s".format(
        fb.n_max, fb.t_max, time.time() - t0))
    return _FBANK_NPU


def _interp_stack_np(stack, output_len):
    """把 ``[1,50,L,512]`` 的隐状态逐层线性插值到 ``[T,50,512]``。

    复刻 torch 的 ``F.interpolate(mode='linear', align_corners=True)``：
    目标位置 i 映射到源坐标 ``src = i*(L-1)/(out_len-1)``，再在 src 两侧
    做线性插值。numpy 版 ``transpose`` 是「新轴顺序」语义，交换 0/1 要写
    ``transpose(1, 0)``。
    """
    import numpy as np

    st = np.asarray(stack, dtype=np.float32)
    L = st.shape[2]
    if output_len == L:
        return st[0].transpose(1, 0, 2).copy()
    src = np.arange(output_len, dtype=np.float64) * (L - 1) / (output_len - 1)
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, L - 1)
    lo = np.clip(lo, 0, L - 1)
    w = (src - lo).astype(np.float32)

    out = np.empty((output_len, st.shape[1], st.shape[3]), dtype=np.float32)
    for i in range(st.shape[1]):
        layer = st[0, i]                       # [L, 512]
        out[:, i, :] = (layer[lo] * (1.0 - w)[:, None]
                        + layer[hi] * w[:, None]).astype(np.float32)
    return out


def _apply_lfr_np(inputs, lfr_m=7, lfr_n=6):
    """funasr ``apply_lfr`` 的 numpy 复刻（逐 6 帧取 7 帧拼 560 维）。

    语义与 funasr.models.frontend.wav_frontend.apply_lfr **完全一致**
    （119 上比对 max_abs=0）：左边补 ``(lfr_m-1)//2`` 帧（复制第 0 帧），
    第 i 个输出取 ``inputs[i*lfr_n : i*lfr_n + lfr_m]``，右边界不足时
    **重复最后一帧**。

    为什么 LFR 留 CPU：fbank 在 NPU 上是**定长桶**（T_max 帧），而 LFR 的
    边界重复填充依赖**真实**帧数 T_real —— 若在图里按桶长算，短音频的
    最后一个 LFR 帧会取到 padding 帧的值而不是「重复真实末帧」。在 CPU
    上按真实帧数做，零误差，耗时只有 0.9 ms。
    """
    import numpy as np

    inputs = np.asarray(inputs, dtype=np.float32)
    if inputs.ndim != 2:
        raise ValueError("inputs 应为 [T, D]，收到 {}".format(inputs.shape))
    if lfr_m == 1 and lfr_n == 1:
        return inputs
    T = inputs.shape[0]
    T_lfr = int(np.ceil(T / lfr_n))
    left = np.repeat(inputs[0:1], (lfr_m - 1) // 2, axis=0)
    padded = np.concatenate([left, inputs], axis=0)
    T_pad = padded.shape[0]
    out = np.empty((T_lfr, inputs.shape[1] * lfr_m), dtype=np.float32)
    for i in range(T_lfr):
        start = i * lfr_n
        if lfr_m <= T_pad - start:
            chunk = padded[start:start + lfr_m]
        else:
            avail = padded[start:]
            num_pad = lfr_m - avail.shape[0]
            chunk = np.concatenate(
                [avail, np.repeat(avail[-1:], num_pad, axis=0)], axis=0)
        out[i] = chunk.reshape(-1)
    return out




def extract_features(
    wav: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> dict:
    """音频（float32 单声道）→ Paraformer 特征 ``[T, 50, 512]``。

    参数
    ----
    wav:
        float32 单声道波形。**调用方负责解码与重采样到 16 k** ——
        RPC 通道上音频是裸 PCM（``AudioAttachment``），没有容器头。
    sample_rate:
        输入采样率。不是 16 k 时在这里线性重采样到 16 k。

    返回
    ----
    dict，含 ``au``（``[T, 50, 512]`` float32）、``silence_scale``
    （逐帧 0/1 的静音尺度）以及各段耗时。
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        n_out = int(round(len(wav) * float(TARGET_SAMPLE_RATE) / float(sample_rate)))
        x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=True)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=True)
        wav = np.interp(x_new, x_old, wav).astype(np.float32)
        sample_rate = TARGET_SAMPLE_RATE

    if len(wav) < 1600:      # 0.1 s 以下没有意义
        raise RuntimeError("音频太短（{} 采样）".format(len(wav)))

    frame_cnt = int(len(wav) / float(sample_rate) * TARGET_FPS)
    t0 = time.time()

    # ---- 1) frontend：音频 → NPU 频谱 → CPU fp32 mel+log → LFR → [L, 560] ----
    fb = _load_fbank_npu()
    if len(wav) > fb.n_max:
        raise RuntimeError(
            "音频太长：{} 采样超过 fbank 桶长 {}（约 {:.1f} 秒）".format(
                len(wav), fb.n_max, fb.n_max / float(sample_rate)))
    t1 = time.time()
    try:
        spec = fb.infer(wav)               # [T_max, 514]（内部补零到桶长）
    except ValueError as exc:
        raise RuntimeError(
            "fbank NPU 拒绝该音频：{}（模型桶长 {} 采样，约 {:.1f} 秒）".format(
                exc, fb.n_max, fb.n_max / float(sample_rate))) from exc
    t_spec = time.time() - t1

    # 真实 fbank 帧数（snip_edges：m = 1 + (N - 400) // 160）
    t_real = 1 + (len(wav) - 400) // 160
    if t_real < 1:
        raise RuntimeError("音频太短，无法提取 fbank（{} 采样）".format(len(wav)))

    t1 = time.time()
    fbank = _mel_log_np(spec, t_real)        # [T_real, 80]（CPU fp32）
    t_mel = time.time() - t1

    feats_np = _apply_lfr_np(fbank, LFR_M, LFR_N)      # [L, 560]
    t_frontend = time.time() - t0

    # ---- 2) encoder（RK3588 NPU）：feats → 50 层隐状态 ----
    # 模型是定长桶（长度 L_max），返回 [1,50,L_max,512]，只有前 L 帧有效。
    enc = _load_encoder_npu()
    t1 = time.time()
    try:
        # ⚠️ encoder 封装要求 **3D** 输入 [1, L, 560]（桶模型要自己补零）
        hidden = enc.infer(feats_np[None, :, :])   # [1, 50, L_max, 512]
    except ValueError as exc:
        raise RuntimeError(
            "encoder NPU 拒绝该音频：{}（模型桶长 {} 帧，约 {:.1f} 秒）".format(
                exc, enc._lmax, enc._lmax / 16.67)) from exc
    t_encoder = time.time() - t1
    L_real = feats_np.shape[0]          # feats_np 是 [L, 560]，L 在第 0 维
    hidden = hidden[:, :, :L_real, :]     # 去掉 padding 帧

    # ---- 3) 插值到 30 fps（CPU，numpy）----
    t2 = time.time()
    au = _interp_stack_np(hidden, frame_cnt)
    t_interp = time.time() - t2
    au = np.asarray(au, dtype=np.float32)

    # 静音尺度（逐帧 0/1）—— 宿主用它把静音段的嘴型拉回中性表情。
    silence_scale = []
    per = TARGET_SAMPLE_RATE // TARGET_FPS
    n = min(len(wav) // per, frame_cnt)
    if n > 0:
        energy = np.sqrt((wav[: n * per].reshape(n, per) ** 2).mean(axis=1))
        peak = float(energy.max())
        if peak > 0:
            thr = peak * 10 ** (-30.0 / 20.0)      # 峰值 - 30 dB
            silence_scale = (energy < thr).astype(np.float32).tolist()

    return {
        "au": au,
        "silence_scale": silence_scale,
        "shape": list(au.shape),
        "frames": int(au.shape[0]),
        "duration_s": round(len(wav) / float(sample_rate), 3),
        "encoder_backend": "npu",
        "encoder_ms": int(t_encoder * 1000),
        "frontend_backend": "npu",
        "frontend_ms": int(t_frontend * 1000),
        "fbank_ms": int((t_spec + t_mel) * 1000),
        "spec_ms": int(t_spec * 1000),
        "mel_ms": int(t_mel * 1000),
        "fbank_frames": int(t_real),
        "lfr_frames": int(feats_np.shape[0]),
        "interp_ms": int(t_interp * 1000),
        "features_ms": int((time.time() - t0) * 1000),
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


__all__ = [
    "extract_features",
    "set_model_dir",
    "ENCODER_NPU_FILE",
    "FBANK_NPU_FILE",
    "ENCODER_NPU_SCALE",
    "LFR_M",
    "LFR_N",
    "TARGET_SAMPLE_RATE",
    "TARGET_FPS",
]
