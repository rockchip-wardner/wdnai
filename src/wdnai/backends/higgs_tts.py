"""Higgs Audio v3（higgs-tts-3-4b）板端 TTS backend —— 文本进，24 kHz 音频出。

目录布局（缺省 ``/userdata/models/Higgs_TTS/``）::

    扁平布局（无子目录，与 /userdata/models/ 下其它模型目录一致）::

        ar_body.rknn / ar_body.weight                LLM 主干（RK1828，4B）
        ar_body.llm_runtime_controls.npz             RoPE 表 / attention 控制量
        codec_encoder.rknn / .weight                 参考音频编码器（RK1828）
        codec_decoder.rknn / .weight                 音频解码器（RK1828）
        higgs_board.py                               板端运行时（paged KV cache / rope / ar_guard）
        text_embedding.bf16.bin                      文本 embedding（CPU，约 778 MB）
        modality_embedding.bf16.bin                  音频模态 embedding / head（CPU，约 42 MB）
        rvq.npz                                      RVQ 量化器（CPU）
        tokenizer.json                               tokenizer
        manifest.json                                CPU 权重清单（sha256 + 形状）

协议（与宿主 higgs-tts-3-4b 逐项对齐）::

    prompt        <|tts|> [<|ref_text|> tok(ref)] [<|ref_audio|> 帧×L] <|text|> tok(text) <|audio|>
    帧 embedding  8 个 codebook 查表 index = code + cb*1026，求和
    logits        hidden @ modality_embedding.T -> [8, 1026]（head 与 embedding 共享权重）
    delay pattern codebook c 延迟 c 步，前填 BOC=1024 / 尾填 EOC=1025
    采样/停止     前 8 步把未到位 codebook 强制为 BOC；cb0 出 EOC 后再走 6 步收尾

板端 AR 循环（2026-12-14 实测定论）::

    * ar_body 只有 seq=128 / seq=1 两个形状组 ⇒ prompt 长度 P>=128 走
      「reset prefill(128) + 逐 token decode」，P<128 走「reset prefill(1) + 逐 token decode」。
    * decode 控制量必须按 paged KV cache 的 32 token 分组给::

          pos >= 32 : [pos,1,0,0,0, pos//32*32, pos%32, pos, 1]
          pos <  32 : [pos,1,0,0,-1, 0,         pos,   pos, 1]

      早期用的 ``[pos,1,0,0,0,pos,0,pos,1]`` 会把 residual 缓冲里的 token 当成
      页内 token 读，奇数/分组边界位置 cos 掉到 0.969（正确公式 0.9993）。
    * 未绑定 paged KV cache 页面表就跑 seq>1 会破坏设备 —— 运行时 ``ar_guard``
      已硬性拒绝，本模块不提供任何绕过入口。

    * prefill(128) 之后的第一个 decode 步精度偏低（cos 0.995，后续步 0.9993）。
      已确认是确定性的（重复 4 次逐位相同），不是首次调用或缓存可见性问题。

    * 长文本（A+ 方案，2026-12-14 实测定参）：单次前向 250 帧（10 s）与单页
      KV cache 512 token 是两道**互相独立**的硬上限 —— 任一条都足以截断长文本。
      因此长文本走「按句分段 + 逐段合成 + 段间静音拼接」，段内超过 250 帧再由
      ``_decode_chunked`` 交叉淡变分块解码。分段预算按**真实 token 数**算
      （实测生成帧/token 在 5.0 ~ 14.4 之间，预算取 10），而不是按字数 ——
      中文约 0.82 token/字、英文约 0.30，按字数会把英文切碎。
      这两道上限都不是模型能力限制，而是编译产物形状组 / 单页绑定的产物。
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

LOG = logging.getLogger(__name__)


def encode_wav_f32(samples, sample_rate: int) -> bytes:
    """mono float32 采样 -> RIFF/WAVE（IEEE float, format tag 3）。"""
    audio = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    data = audio.astype("<f4", copy=False).tobytes()
    out = io.BytesIO()
    out.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE")
    out.write(b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, sample_rate,
                                    sample_rate * 4, 4, 32))
    out.write(b"data" + struct.pack("<I", len(data)) + data)
    return out.getvalue()


HIGGS_SAMPLE_RATE = 24000
HOP_LENGTH = 960
N_CB = 8
V_CB = 1026
BOC = 1024
EOC = 1025
PLACEHOLDER = -100

_KV_GROUP = 32            # paged KV cache 分组（kvcache_group_size）
_PREFILL = 128            # ar_body 唯一的 seq>1 形状组
_MIN_FRAMES = 16          # delay ramp 8 步 + EOC 收尾 6 步 + 至少 2 帧真实音频
_ENC_SAMPLES = (96000, 240000)   # codec_encoder 支持的输入长度（4 s / 10 s）
_DEC_FRAMES = (25, 125, 250)     # codec_decoder 支持的帧数

# ---- 长文本（A+ 方案）相关 ----
_DEC_MAX_FRAMES = max(_DEC_FRAMES)   # 单次前向最大帧数（250 帧 = 10 s）
_DEC_DEFAULT_OVERLAP = 16            # 分块解码交叉淡变宽度（帧）→ 640 ms
# 生成帧 / 文本 token 的实测区间是 5.0 ~ 14.4（英文密、中文疏，且含停顿差异）。
# 取 10 作预算估计：偏保守但不会把本可单段完成的文本切碎；真打满预算时
# run_text 会「对半重切」兜底。
_FRAMES_PER_TOKEN_EST = 10.0
# 实测最慢/最长场景可到 ~14.4 帧/token；单段风险预估用这个上界，
# 接近 KV 上限的多句文本提前切段，避免先跑满 851 帧再整段重来。
_FRAMES_PER_TOKEN_WORST = 14.4
_SEG_MIN_CHARS = 12                  # 再小就没有合成意义了
_SEG_MAX_RETRY = 64                  # 段对半重切的总次数上限（防跑飞）
_PROMPT_FIXED_TOKENS = 3             # <|tts|> + <|text|> + <|audio|>
_SILENCE_GAP_MS = 200.0              # 段间固定静音（拼接时插入）
_TRIM_KEEP_MS = 200.0                # 每段首尾各保留的静音（0 = 不裁）
_MAX_PAUSE_MS = 400.0                # 单处静音上限（0 = 不封顶）
_PEAK_CEILING = 0.99                  # 峰值天花板（纯增益缩放，非限幅）


_RUNTIME_FILE = "higgs_board.py"     # 扁平布局：就在模型根目录下

_TOK_TTS = "<|tts|>"
_TOK_REF_TEXT = "<|ref_text|>"
_TOK_REF_AUDIO = "<|ref_audio|>"
_TOK_TEXT = "<|text|>"
_TOK_AUDIO = "<|audio|>"


# --------------------------------------------------------------------------- #
# 目录 / 运行时
# --------------------------------------------------------------------------- #
def _resolve_higgs_model_dir(spec, model_dir) -> Path:
    """解析模型根目录（优先级与 ``tts._resolve_tts_model_dir`` 一致）。"""
    if model_dir:
        return Path(model_dir)
    explicit = getattr(spec, "tts_model_dir", None) if spec is not None else None
    if explicit:
        return Path(explicit)
    opts = (getattr(spec, "options", None) or {}) if spec is not None else {}
    if opts.get("model_dir"):
        return Path(opts["model_dir"])
    env = os.environ.get("WDNAI_HIGGS_TTS_DIR")
    if env:
        return Path(env)
    root = os.environ.get("WDNAI_MODELS_DIR", "/userdata/models")
    return Path(root) / "Higgs_TTS"


def _load_runtime(runtime_dir: Path):
    """按文件路径导入板端运行时（它不是包）。

    运行时与部署产物同目录 ⇒ 跑的就是被审计过的那份字节。
    """
    runtime_dir = Path(runtime_dir)
    module_path = runtime_dir / _RUNTIME_FILE
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Higgs 运行时不存在: {module_path}"
            "（模型目录里应有 higgs_board.py）")
    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    spec = importlib.util.spec_from_file_location("higgs_board", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法从 {module_path} 加载 Higgs 运行时")
    module = importlib.util.module_from_spec(spec)
    sys.modules["higgs_board"] = module
    # 模型目录按只读部署对待：导入运行时不要生成 __pycache__/
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_dont_write
    # 覆盖 higgs_board.py 默认硬编码的模型目录路径
    rt_str = str(runtime_dir.resolve())
    module.ROOT = rt_str
    module.REF_NPZ = os.path.join(rt_str, "board_ref.npz")
    module.BUNDLE = os.path.join(rt_str, "ar_body.llm_runtime_controls.npz")
    return module


def _resolve_device_id(hb, npu, device_id) -> str:
    """把「要哪张卡」换算成 PCIe BDF（运行时 ``select_device`` 只认 BDF）。"""
    if device_id is not None:
        return (device_id.decode(errors="replace") if isinstance(device_id, bytes)
                else str(device_id))
    from .._librknn import RKNN3Lite
    devs = list(RKNN3Lite().get_devices_id() or [])
    names = [d.decode(errors="replace") if isinstance(d, bytes) else str(d)
             for d in devs]
    pci = [n for n in names if hb.PCI_RE.match(n)]
    if not pci:
        raise RuntimeError(
            f"未发现可用的 RK1828（PCI BDF 形式）；设备列表 {names!r}")
    if npu is None:
        return pci[0]
    if not (0 <= int(npu) < len(pci)):
        raise IndexError(f"npu={npu} 越界；可用 PCIe 设备 {pci!r}")
    return pci[int(npu)]


# --------------------------------------------------------------------------- #
# 情绪/指令前缀（纯函数，便于单测）
# --------------------------------------------------------------------------- #
def _emotion_prefix(instruct) -> str:
    """把 ``instruct`` 归一成内联控制 token 前缀文本。

    - 空 → ``""``（不注入任何前缀）
    - 完整标签 ``<|...|>`` → 原样
    - 裸名字 ``elation`` → ``<|emotion:elation|>``
    - 其他自然语言 → 原文 + 一个尾空格（纯文本兜底）
    """
    raw = str(instruct or "").strip()
    if not raw:
        return ""
    if re.fullmatch(r"<\|[^|\s]+\|>", raw):
        return raw
    if re.fullmatch(r"[A-Za-z0-9_]+", raw):
        return f"<|emotion:{raw}|>"
    return raw + " "


def _apply_emotion_prefix(text: str, prefix: str) -> str:
    """把情绪/指令前缀插到每个句子句首（官方 PROMPTING.md：sentence-level）。

    - 空前缀 / 空文本 → 原样
    - ``<|...|>`` 控制标签 → 按官方用法在每句句首各插一份
      （句末标点后；保留原空白，不重排正文）
    - 其他自然语言兜底 → 只加在整段最前（避免把一句话重复很多遍）
    """
    if not prefix or not text:
        return text
    if not (prefix.startswith("<|") and prefix.endswith("|>")):
        return prefix + text
    parts = re.split(r"(?<=[。！？!?；;\n])", text)
    return "".join((prefix + p) if p.strip() else p for p in parts if p)


# --------------------------------------------------------------------------- #
# WAV 读取 / 重采样（参考音频用）
# --------------------------------------------------------------------------- #
def _read_wav(path) -> Tuple[np.ndarray, int]:
    """读 RIFF/WAVE -> (mono float32 采样, 采样率)。"""
    with open(str(path), "rb") as f:
        blob = f.read()
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"不是 RIFF/WAVE 文件: {path}")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(blob):
        cid = blob[pos:pos + 4]
        csz = struct.unpack("<I", blob[pos + 4:pos + 8])[0]
        body = blob[pos + 8:pos + 8 + csz]
        if cid == b"fmt ":
            tag, nch, rate, _br, _al, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]   # WAVE_FORMAT_EXTENSIBLE
            fmt = {"tag": tag, "channels": nch, "rate": rate, "bits": bits}
        elif cid == b"data":
            data = body
        pos += 8 + csz + (csz & 1)
    if fmt is None or data is None:
        raise ValueError(f"wav 缺少 fmt/data chunk: {path}")
    tag, bits, nch = fmt["tag"], fmt["bits"], fmt["channels"]
    if tag == 3 and bits == 32:
        x = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        x = np.frombuffer(data, dtype="<f8").astype(np.float32)
    elif tag == 1 and bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 32:
        x = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif tag == 1 and bits == 24:
        raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        v = (raw[:, 0].astype(np.int32)
             | (raw[:, 1].astype(np.int32) << 8)
             | (raw[:, 2].astype(np.int8).astype(np.int32) << 16))
        x = v.astype(np.float32) / 8388608.0
    elif tag == 1 and bits == 8:
        x = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"不支持的 wav 格式 tag={tag} bits={bits}: {path}")
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(fmt["rate"])


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr_in), int(sr_out))
        return np.asarray(resample_poly(x, sr_out // g, sr_in // g), dtype=np.float32)
    except ImportError:
        LOG.warning("scipy 不可用，参考音频退回线性插值重采样（质量较差）")
        n_out = int(round(len(x) * sr_out / float(sr_in)))
        idx = np.linspace(0, len(x) - 1, n_out)
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def _select_ref_window(x: np.ndarray, n: int) -> np.ndarray:
    """从整段音频中挑出「最清晰连续」的 ``n`` 采样窗口（末端不足时补零）。

    以 20 ms 短时 RMS 为帧能量，窗口得分 = 平均能量 × 活跃帧占比，
    优先响亮且少停顿的连续语音段；等长窗口能量相同则取靠前者。
    """
    if len(x) <= n:
        out = np.zeros(n, dtype=np.float32)
        if len(x):
            out[:len(x)] = x
        return out
    hop = 480  # 20 ms @ 24 kHz
    n_frames = max(1, len(x) // hop)
    frames = x[:n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    # 活跃帧阈值：相对高分位，避免绝对幅度受录音音量影响
    p90 = float(np.percentile(rms, 90))
    if p90 <= 1e-6:
        active = np.ones(n_frames, dtype=np.float32)
        rms = np.ones(n_frames, dtype=np.float64)
    else:
        active = (rms >= p90 * 0.15).astype(np.float32)
    win = max(1, int(round(n / float(hop))))
    # 滑窗平均能量 × 活跃帧占比（用前缀和，避免大数组卷积开销）
    c_rms = np.concatenate([[0.0], np.cumsum(rms)])
    c_act = np.concatenate([[0.0], np.cumsum(active)])
    starts = np.arange(0, max(1, n_frames - win + 1))
    ends = np.minimum(starts + win, n_frames)
    cnt = np.maximum(1, ends - starts)
    score = ((c_rms[ends] - c_rms[starts]) / cnt) * \
            ((c_act[ends] - c_act[starts]) / cnt)
    best_frame = int(starts[int(np.argmax(score))])
    start = best_frame * hop
    seg = np.array(x[start:start + n], dtype=np.float32, copy=True)
    if len(seg) < n:
        pad = np.zeros(n, dtype=np.float32)
        pad[:len(seg)] = seg
        seg = pad
    peak = float(np.max(np.abs(seg))) if seg.size else 0.0
    if peak > 1e-6:
        seg = (seg / peak * 0.95).astype(np.float32)
    return seg


def _load_ref_wav(path, ref_seconds: int) -> np.ndarray:
    """参考音频 -> ``[1, S]`` float32（24 kHz，S 必须是 codec_encoder 支持的长度）。

    ⚠️ 长度必须是 960 的整数倍，否则 encoder 走 ``F.pad(480,480)`` 分支，
    声学特征相对语义特征错位 480 采样（20 ms）。96000 / 240000 都满足。
    长于目标长度的音频不再简单截取开头，而是滑窗挑最清晰的连续语音段。
    """
    x, sr = _read_wav(path)
    if sr != HIGGS_SAMPLE_RATE:
        x = _resample(x, sr, HIGGS_SAMPLE_RATE)
    n = _ENC_SAMPLES[0] if int(ref_seconds) <= 4 else _ENC_SAMPLES[1]
    if len(x) > n:
        out = _select_ref_window(x, n)
    else:
        out = np.zeros(n, dtype=np.float32)
        if len(x):
            out[:len(x)] = x
    return out.reshape(1, n)


# --------------------------------------------------------------------------- #
# delay pattern / RVQ / 采样状态机（numpy 复刻，与宿主逐项对齐）
# --------------------------------------------------------------------------- #
def apply_delay(codes_TN: np.ndarray) -> np.ndarray:
    """``[T, N]`` 原始码 -> ``[T+N-1, N]`` delayed（BOC 前填 / EOC 尾填）。"""
    T, N = codes_TN.shape
    out = np.full((T + N - 1, N), EOC, dtype=np.int64)
    t_idx = np.arange(T + N - 1)
    for c in range(N):
        out[t_idx < c, c] = BOC
        out[c:c + T, c] = codes_TN[:, c]
    return out


def reverse_delay(delayed_LN: np.ndarray) -> np.ndarray:
    """``[L, N]`` delayed -> ``[L-N+1, N]`` 原始码。"""
    L, N = delayed_LN.shape
    T = L - N + 1
    if T <= 0:
        raise ValueError(f"delay 行数不足：L={L} N={N}")
    return np.stack([delayed_LN[c:c + T, c] for c in range(N)], axis=1)



# --------------------------------------------------------------------------- #
# 长文本切分（按 token 预算装段）
# --------------------------------------------------------------------------- #
_SENT_END = "。！？!?；;…\n"
_SENT_CLOSERS = "”’」』\"')）]】"
_SOFT_TRIM = "，、,：:；;。！？!?… "
_PAUSE_TAGS = ("<|prosody:long_pause|>", "<|prosody:pause|>")
_TRAILING_PAUSE_RE = re.compile(r"(?:<\|prosody:(?:long_)?pause\|>)+$")


def _pause_extra_frames(s: str) -> int:
    return 32 * s.count("<|prosody:long_pause|>") + 14 * s.count("<|prosody:pause|>")


def _split_sentences(text: str) -> List[str]:
    """按句末标点切句（保留尾随引号与停顿标签）。"""
    out: List[str] = []
    buf = ""
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf += ch
        i += 1
        if ch in _SENT_END:
            while i < n and text[i] in _SENT_CLOSERS:
                buf += text[i]
                i += 1
            for tag in _PAUSE_TAGS:
                while text.startswith(tag, i):
                    buf += tag
                    i += len(tag)
            t = buf.strip()
            if t:
                out.append(t)
            buf = ""
        elif ch == ">" and any(buf.endswith(tag) for tag in _PAUSE_TAGS):
            t = buf.strip()
            if t:
                out.append(t)
            buf = ""
    t = buf.strip()
    if t:
        out.append(t)
    return out


_TAG_RE = re.compile(r"<\|[^|<>]+\|>")


def _split_tagged(s: str, target: int, search_right_soft: bool) -> Tuple[str, str]:
    """按目标位置切分含 <|...|> 控制标签的文本：优先软标点，绝不切在标签内。"""
    m_lead = re.match(r"^(?:<\|[^|<>]+\|>)+", s)
    prefix = m_lead.group(0) if m_lead else ""
    body = s[len(prefix):]
    if len(_TAG_RE.sub("", body).strip()) < 2:
        return s, ""
    n = len(body)
    forbidden = set()
    for tm in _TAG_RE.finditer(body):
        for k in range(tm.start(), tm.end() - 1):
            forbidden.add(k)
    lim = max(1, min(n - 1, target - len(prefix)))
    best = -1
    for i in range(lim, -1, -1):
        if i < n - 1 and i not in forbidden and body[i] in _SOFT_TRIM:
            best = i
            break
    if best <= 0 and search_right_soft:
        for i in range(lim + 1, n - 1):
            if i not in forbidden and body[i] in _SOFT_TRIM:
                best = i
                break
    if best <= 0:
        for d in range(n):
            for cand in (lim - d, lim + d):
                if 0 < cand < n - 1 and cand not in forbidden:
                    best = cand
                    break
            if best > 0:
                break
    if best <= 0 or best >= n - 1:
        return s, ""
    head = (prefix + body[:best + 1]).strip()
    tail_body = body[best + 1:].strip()
    if not tail_body:
        return s, ""
    tail = tail_body if tail_body.startswith("<|emotion:") else (prefix + tail_body)
    return head, tail


def _cut_soft(s: str, n: int) -> Tuple[str, str]:
    """把 s 切成 <= n 的前半段，优先落在逗号一类的软标点上。"""
    if len(s) <= n:
        return s, ""
    return _split_tagged(s, n, search_right_soft=False)


def _cut_half(s: str) -> Tuple[str, str]:
    """把一段对半切（优先软标点，不切碎控制标签）；用于 KV 重切。"""
    if len(s) < 2:
        return s, ""
    return _split_tagged(s, len(s) // 2, search_right_soft=True)


def _trim_edges(wav: np.ndarray, keep_ms: float,
                rate: int = HIGGS_SAMPLE_RATE,
                rel_thr: float = 0.02,
                abs_thr: float = 0.003) -> np.ndarray:
    """裁掉首尾静音，两端各保留 keep_ms 毫秒（保留呼吸与尾音衰减）。

    判定用 10 ms 帧 RMS：阈值取「绝对下限 0.003」与「最大帧能量的 2%」的较大者，
    只夹住第一个/最后一个越过阈值的帧。段内停顿一概不动 —— 这里只处理分段
    拼接带来的首尾冗余，避免把句内自然停顿也削掉。
    """
    n = int(wav.size)
    hop = max(1, int(rate * 0.01))
    if n < hop * 4 or keep_ms < 0:
        return wav
    nf = n // hop
    fr = np.asarray(wav[:nf * hop], dtype=np.float64).reshape(nf, hop)
    e = np.sqrt((fr ** 2).mean(axis=1))
    thr = max(abs_thr, rel_thr * float(e.max()))
    loud = np.nonzero(e >= thr)[0]
    if loud.size == 0:
        return wav
    keep = int(keep_ms * rate / 1000.0)
    start = max(0, int(loud[0]) * hop - keep)
    end = min(n, (int(loud[-1]) + 1) * hop + keep)
    if end - start < hop * 2:
        return wav
    return np.ascontiguousarray(wav[start:end], dtype=np.float32)



def _cap_pauses(wav: np.ndarray, cap_ms: float,
                rate: int = HIGGS_SAMPLE_RATE,
                rel_thr: float = 0.01,
                abs_thr: float = 0.002,
                fade_ms: float = 10.0) -> Tuple[np.ndarray, int]:
    """把超过 cap_ms 的静音段压到 cap_ms，返回 (音频, 被裁剪处数)。

    段内停顿是模型自己停顿（实测 3000 字里最长 2.35 s，且全部在段内部、
    不在拼接缝上），所以裁剪必须作用在**拼接后的整条波形**上：按段裁会留下
    段尾静音 + 段间 gap + 下段段首静音合并出来的长停顿。

    判定用 10 ms 帧 RMS，阈值取 max(0.002, 1% × 最大帧能量)：只削掉确认是
    静音的帧，段内确认的语音一律不动。切口加 fade_ms 线性淡入淡出，避免台阶
    造成爆音。
    """
    n = int(wav.size)
    hop = max(1, int(rate * 0.01))
    if cap_ms <= 0 or n < hop * 4:
        return wav, 0
    nf = n // hop
    fr = np.asarray(wav[:nf * hop], dtype=np.float64).reshape(nf, hop)
    e = np.sqrt((fr ** 2).mean(axis=1))
    thr = max(abs_thr, rel_thr * float(e.max()))
    sil = e < thr
    keep_frames = max(1, int(round(cap_ms / 10.0)))
    fade_n = max(1, int(rate * fade_ms / 1000.0))

    pieces: List[np.ndarray] = []
    last = 0
    cuts = 0
    i = 0
    while i < nf:
        if not sil[i]:
            i += 1
            continue
        j = i
        while j < nf and sil[j]:
            j += 1
        if j - i > keep_frames:
            cut_a = (i + keep_frames) * hop
            cut_b = j * hop
            if cut_a > last:
                seg = np.array(wav[last:cut_a], dtype=np.float32, copy=True)
                k = min(fade_n, seg.size)
                if k > 0:
                    seg[seg.size - k:] *= np.linspace(1.0, 0.0, k,
                                                      dtype=np.float32)
                pieces.append(seg)
            last = min(cut_b, n)
            cuts += 1
        i = j
    if last < n:
        seg = np.array(wav[last:], dtype=np.float32, copy=True)
        k = min(fade_n, seg.size)
        if k > 0:
            seg[:k] *= np.linspace(0.0, 1.0, k, dtype=np.float32)
        pieces.append(seg)
    if not pieces:
        return wav, 0
    return np.ascontiguousarray(np.concatenate(pieces)), cuts



def _normalize_peak(wav: np.ndarray, ceiling: float) -> Tuple[np.ndarray, float]:
    """峰值归一化：只有超过 ceiling 才整体乘一个常数增益。

    这是**纯增益**（线性缩放），不改变任何采样之间的相对关系 —— 所以不会引入
    削波失真或软限幅的谐波，只是把整体电平压到 ceiling。encode_wav_f32 会硬钳
    到 ±1.0，未经缩放的 >1.0 采样会被削平（TTS 输出峰值实测可达 1.14）。
    低于 ceiling 的音频原样返回（增益 1.0），保证既有逐位可复现产物不变。
    返回 (波形, 增益)。
    """
    if wav.size == 0 or not ceiling or ceiling <= 0:
        return wav, 1.0
    peak = float(np.abs(wav).max())
    if peak <= ceiling:
        return wav, 1.0
    g = float(ceiling) / peak
    return np.ascontiguousarray(wav * np.float32(g)), g



def _pack_segments(text: str, tok_count, budget: int,
                   frames_per_token: float = _FRAMES_PER_TOKEN_EST,
                   sentence_prefix_tokens: int = 0) -> List[str]:
    """按句装段，使「段内 token + 预计生成帧」不超过 budget。

    budget 是 KV 里可用的 token 数；每段成本按
    tokens * (1 + frames_per_token) 估算（token 本身 + 它生成的帧）。
    必须用真实 token 数而不是字数：中文约 0.82 token/字、英文约 0.30，
    按字数估算会把英文文本过度切碎。

    ``sentence_prefix_tokens``：逐句控制标签每个句子会额外占用控制 token，
    计入每个句子的成本，避免切段后撑爆 KV 预算。
    """
    def cost(s: str) -> int:
        n_tok = int(tok_count(s)) + int(sentence_prefix_tokens or 0)
        return int(n_tok * (1.0 + frames_per_token)) + _pause_extra_frames(s) + 1

    pieces: List[str] = []
    for s in _split_sentences(text):
        while cost(s) > budget and len(s) > _SEG_MIN_CHARS:
            head, rest = _cut_soft(s, max(_SEG_MIN_CHARS, len(s) // 2))
            if not rest or head == s:
                break
            if head:
                pieces.append(head)
            s = rest
        if s:
            pieces.append(s)

    segs: List[str] = []
    cur, cur_cost = "", 0
    for p in pieces:
        c = cost(p)
        if not cur:
            cur, cur_cost = p, c
        elif cur_cost + c <= budget:
            cur += p
            cur_cost += c
        else:
            segs.append(cur)
            cur, cur_cost = p, c
    if cur:
        segs.append(cur)
    return segs



def _rvq_encode(lat_bct: np.ndarray, q: Dict[str, np.ndarray]) -> np.ndarray:
    """``[B,1024,T]`` latent -> ``[8,B,T]`` codes（逐量化器残差量化）。"""
    res = np.array(lat_bct, dtype=np.float32, copy=True)
    codes = []
    for i in range(N_CB):
        h = res.transpose(0, 2, 1) @ q["cb%d_pin_w" % i].T + q["cb%d_pin_b" % i]
        e = q["cb%d_embed" % i]
        d = (h ** 2).sum(-1, keepdims=True) - 2.0 * (h @ e.T) + (e ** 2).sum(-1)
        idx = d.argmin(-1)
        codes.append(idx)
        qz = e[idx] @ q["cb%d_pout_w" % i].T + q["cb%d_pout_b" % i]
        res = res - qz.transpose(0, 2, 1)
    return np.stack(codes, axis=0)


def _rvq_decode(codes_nbt: np.ndarray, q: Dict[str, np.ndarray]) -> np.ndarray:
    """``[8,B,T]`` codes -> ``[B,1024,T]`` latent（codec_decoder 的输入）。"""
    n, b, t = codes_nbt.shape
    out = np.zeros((b, q["cb0_pout_b"].shape[0], t), dtype=np.float32)
    for i in range(n):
        e = q["cb%d_embed" % i]
        qz = e[codes_nbt[i]] @ q["cb%d_pout_w" % i].T + q["cb%d_pout_b" % i]
        out += qz.transpose(0, 2, 1)
    return out


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _sample_codes(logits_NV: np.ndarray, temperature: float, top_k, top_p, rng) -> np.ndarray:
    """``[N, V]`` logits -> ``[N]`` codes（temperature / top-k / top-p）。"""
    if temperature <= 1e-5 or (top_k is not None and int(top_k) == 1):
        return logits_NV.argmax(axis=-1).astype(np.int64)
    lg = logits_NV.astype(np.float64) / float(temperature)
    V = lg.shape[-1]
    if top_k is not None and 0 < int(top_k) < V:
        k = int(top_k)
        kth = np.partition(lg, V - k, axis=-1)[:, V - k:V - k + 1]
        lg = np.where(lg < kth, -np.inf, lg)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        order = np.argsort(-lg, axis=-1)
        srt = np.take_along_axis(lg, order, axis=-1)
        cum = _softmax_rows(srt).cumsum(axis=-1)
        remove = cum > float(top_p)
        remove[:, 1:] = remove[:, :-1].copy()
        remove[:, 0] = False
        srt = np.where(remove, -np.inf, srt)
        lg = np.full_like(lg, -np.inf)
        np.put_along_axis(lg, order, srt, axis=-1)
    probs = _softmax_rows(lg)
    out = np.empty(lg.shape[0], dtype=np.int64)
    for i in range(lg.shape[0]):
        c = np.cumsum(probs[i])
        c[-1] = 1.0
        idx = int(np.searchsorted(c, float(rng.random()), side="right"))
        out[i] = min(idx, V - 1)
    return out


class _SamplerState(object):
    """delay ramp + EOC 收尾状态机（与宿主 mlx/sglang 参考实现一致）。"""

    __slots__ = ("delay_count", "eoc_countdown", "done")

    def __init__(self):
        self.delay_count = 0
        self.eoc_countdown = None
        self.done = False


def _sampler_step(logits_NV, state: _SamplerState, temperature, top_k, top_p, rng):
    codes = _sample_codes(logits_NV, temperature, top_k, top_p, rng).copy()
    N = int(logits_NV.shape[0])
    if state.delay_count < N:
        next_cb = state.delay_count + 1
        if next_cb < N:
            codes[next_cb:] = BOC
        state.delay_count += 1
    elif state.eoc_countdown is not None:
        state.eoc_countdown -= 1
        if state.eoc_countdown <= 0:
            state.done = True
    elif int(codes[0]) == EOC:
        if N <= 2:
            state.done = True
        else:
            state.eoc_countdown = N - 2
    return codes


def _decode_ctrl(pos: int) -> List[int]:
    """paged KV cache 的 decode 控制量（``pos`` = cache 里已有 token 数）。"""
    if pos < _KV_GROUP:
        return [pos, 1, 0, 0, -1, 0, pos, pos, 1]
    return [pos, 1, 0, 0, 0, (pos // _KV_GROUP) * _KV_GROUP, pos % _KV_GROUP, pos, 1]


# --------------------------------------------------------------------------- #
# CPU 侧权重包
# --------------------------------------------------------------------------- #
def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16).astype(np.uint32) << 16).view(np.float32)


class _SharedWeights(object):
    """``shared/`` 权重包：bf16 原始字节用 numpy mmap 查表。"""

    def __init__(self, shared_dir: Path):
        shared_dir = Path(shared_dir)
        with open(shared_dir / "manifest.json") as f:
            self.manifest = json.load(f)
        te = tuple(self.manifest["files"]["text_embedding.bf16.bin"]["shape"])
        me = tuple(self.manifest["files"]["modality_embedding.bf16.bin"]["shape"])
        self._te = np.memmap(shared_dir / "text_embedding.bf16.bin",
                             dtype=np.uint16, mode="r", shape=te)
        self._me = np.memmap(shared_dir / "modality_embedding.bf16.bin",
                             dtype=np.uint16, mode="r", shape=me)
        with np.load(shared_dir / "rvq.npz") as z:
            self.rvq = {k: np.array(z[k]) for k in z.files}
        self._me_f32: Optional[np.ndarray] = None

    @property
    def modality_f32(self) -> np.ndarray:
        """``[8208, 2560]`` fp32 —— 既是帧 embedding 查表也是音频 head。

        整表转一次（约 84 MB），之后每步的 logits / 帧 embedding 都直接用它，
        避免每步对 84 MB 做 bf16->fp32 转换。
        """
        if self._me_f32 is None:
            self._me_f32 = _bf16_to_f32(self._me)
        return self._me_f32

    def text_embed(self, ids) -> np.ndarray:
        return _bf16_to_f32(self._te[np.asarray(ids, dtype=np.int64)])

    def frame_embed(self, codes) -> np.ndarray:
        """``[T, 8]`` codes -> ``[T, 2560]``（8 个 codebook 求和）。"""
        codes = np.asarray(codes, dtype=np.int64)
        if codes.ndim == 1:
            codes = codes[None, :]
        fused = codes + (np.arange(N_CB, dtype=np.int64) * V_CB)[None, :]
        rows = self.modality_f32[fused.reshape(-1)]
        return rows.reshape(codes.shape[0], N_CB, -1).sum(axis=1)


# --------------------------------------------------------------------------- #
# 板端引擎：ar_body + codec_encoder/decoder + CPU 侧权重
# --------------------------------------------------------------------------- #
class _HiggsEngine(object):
    """三段 RKNN + CPU 权重的会话管理。

    ``resident=False``（缺省）时每段用完即释放：单次请求多花约 20 s 加载，
    但不会让三个上下文同时驻留在同一张卡上。
    """

    def __init__(self, root: Path, device_id: Optional[str], npu: Optional[int],
                 core_mask: int, kvcache_tokens: int, resident: bool,
                 resident_codec: bool = False):
        self.root = Path(root)
        self.hb = _load_runtime(self.root)
        self.core_mask = int(core_mask)
        self.kvcache_tokens = int(kvcache_tokens)
        self.resident = bool(resident)
        # codec_encoder 与 ar_body 不能同时驻留，默认用完即释放；
        # codec_decoder 仅约 45 MB 且本就与 ar_body 共存，resident=True 时一并常驻。
        self.resident_codec = bool(resident_codec)
        self.resident_decoder = bool(resident or resident_codec)
        self._raw_device_id = self.hb.select_device(
            0, _resolve_device_id(self.hb, npu, device_id))[0]
        self._sw: Optional[_SharedWeights] = None
        self._tok = None
        self._ids: Optional[Dict[str, int]] = None
        self._ar = None
        self._ar_kvc = None
        self._enc = None
        self._dec = None
        self._bundle = None
        self._rope: Dict[int, Any] = {}
        self._sid: Optional[int] = None
        self._shape_io: Optional[Tuple[int, int, int]] = None
        self._hidden_idx = 0
        self._codec_shapes: Dict[str, Dict[int, int]] = {}
        self._codec_sid: Dict[str, Optional[int]] = {}

    # ---- CPU 侧 ----
    @property
    def shared(self) -> _SharedWeights:
        if self._sw is None:
            self._sw = _SharedWeights(self.root)
        return self._sw

    @property
    def tokenizer(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(
                str(self.root / "tokenizer.json"))
        return self._tok

    @property
    def special_ids(self) -> Dict[str, int]:
        if self._ids is None:
            out = {}
            for name in (_TOK_TTS, _TOK_REF_TEXT, _TOK_REF_AUDIO, _TOK_TEXT, _TOK_AUDIO):
                tid = self.tokenizer.token_to_id(name)
                if tid is None:
                    raise RuntimeError(f"tokenizer.json 缺少特殊 token {name}")
                out[name] = int(tid)
            self._ids = out
        return self._ids

    # ---- ar_body ----
    def _load_segment(self, seg: str):
        """加载单个 RKNN 段（跳过 higgs_board.load_segment 里对 2 GB 权重的 sha256）。"""
        from .._librknn import RKNN3Lite
        base = self.root / self.hb.SEG_FILES[seg]
        rknn = str(base) + ".rknn"
        weight = str(base) + ".weight"
        lit = RKNN3Lite(llm_mode=False)
        setattr(lit, "_higgs_requires_kvcache", bool(seg == "ar_body"))
        rc = lit.load_rknn(rknn, weight)
        if rc != 0:
            raise RuntimeError(f"[{seg}] load_rknn rc={rc}")
        t0 = time.perf_counter()
        rc = lit.init_runtime(target="rk1828", core_mask=self.core_mask,
                              device_id=self._raw_device_id)
        init_s = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"[{seg}] init_runtime rc={rc}")
        return lit, init_s

    def _ensure_ar(self) -> None:
        if self._ar is not None:
            return
        hb = self.hb
        lit, init_s = self._load_segment("ar_body")
        kvc = hb.PagedKvCache(lit, tokens=self.kvcache_tokens)
        try:
            rep = kvc.setup()
        except Exception:
            try:
                lit.release()
            except Exception:  # noqa: BLE001
                pass
            raise
        self._ar, self._ar_kvc = lit, kvc
        self._bundle = hb.load_bundle()
        self._rope = {}
        self._sid = None
        self._shape_io = None
        LOG.info("Higgs ar_body 就绪: %d 页 / %.1f MiB, init %.1fs",
                 rep["n_page_mems"], rep["total_mib"], init_s)

    def _release_ar(self) -> None:
        if self._ar is None:
            return
        kvc, lit = self._ar_kvc, self._ar
        self._ar = self._ar_kvc = None
        self._bundle = None
        self._rope = {}
        self._sid = None
        self._shape_io = None
        try:
            if kvc is not None:
                kvc.teardown()
        finally:
            try:
                lit.release()
            except Exception:  # noqa: BLE001
                pass

    def _set_shape(self, sid: int) -> None:
        sid = int(sid)
        if self._sid == sid:
            return
        self._ar.set_shape(sid)
        self._sid = sid
        attrs = self.hb.in_attrs(self._ar)
        self._hidden_idx = self.hb.pick_output(self.hb.out_attrs(self._ar), "hidden")
        self._shape_io = None
        rt = getattr(self._ar, "rknn_runtime", None)
        if rt is None or not hasattr(rt, "run_selected"):
            return
        by_name = {a["name"]: a for a in attrs}
        need = ("input_embeds", "attention_mask", "num_logits_to_keep",
                "rope_cos_cache", "rope_sin_cache", "control_variables")
        if any(k not in by_name for k in need):
            return
        idx_emb = int(by_name["input_embeds"]["index"])
        idx_ctrl = int(by_name["control_variables"]["index"])
        n_seq = int(by_name["input_embeds"]["shape"][1])
        cos, sin = self._rope_for(sid, attrs)
        const_vals = {
            "attention_mask": np.ones((1, n_seq), dtype=np.float32),
            "num_logits_to_keep": np.array([n_seq - 1], dtype=np.int32),
            "rope_cos_cache": cos,
            "rope_sin_cache": sin,
        }
        # 常量输入在切形状时写入并 sync 一次，避免每步重复搬运 4.2 MB RoPE。
        for name, arr in const_vals.items():
            a = by_name[name]
            want = [int(x) for x in a["shape"]]
            got = [int(x) for x in np.asarray(arr).shape]
            if all(x > 0 for x in want) and want != got:
                raise RuntimeError(
                    f"输入 {name} 形状 {got!r} 与模型 attr {want!r} 不一致")
            idx = int(a["index"])
            rt.set_input_data(idx, arr, None)
            rt.sync_input(idx)
        self._shape_io = (idx_emb, idx_ctrl, n_seq)

    def _rope_for(self, sid: int, attrs=None):
        if sid not in self._rope:
            if attrs is None:
                attrs = self.hb.in_attrs(self._ar)
            self._rope[sid] = self.hb.rope_for_model(
                attrs, self._bundle["rope"])
        return self._rope[sid]

    def _hidden(self, out) -> np.ndarray:
        return np.asarray(out[self._hidden_idx], dtype=np.float32).reshape(-1)

    def _ar_step(self, emb: np.ndarray, ctrl: np.ndarray, *,
                 read_hidden: bool = True, pos_hint: int = -1) -> Optional[np.ndarray]:
        """执行一次 ar_body 前向（快速路径仅写入并同步 input_embeds 与 control_variables）。"""
        hb, lit = self.hb, self._ar
        if self._shape_io is not None:
            hb.ar_guard(lit)
            idx_emb, idx_ctrl, n_seq = self._shape_io
            if int(emb.shape[1]) != n_seq:
                raise RuntimeError(
                    f"input_embeds seq={emb.shape[1]} 与当前形状组 n_seq={n_seq} 不一致")
            rt = lit.rknn_runtime
            rt.set_input_data(idx_emb, emb, None)
            rt.set_input_data(idx_ctrl, ctrl, None)
            rc = rt.run_selected(
                sync_inputs=(idx_emb, idx_ctrl),
                sync_outputs=(self._hidden_idx,) if read_hidden else (),
            )
            if rc != 0:
                raise RuntimeError(f"ar_body run_selected 返回 rc={rc} pos={pos_hint}")
            if not read_hidden:
                return None
            h = np.asarray(rt.get_output(self._hidden_idx), dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(h)):
                raise RuntimeError(f"ar_body pos={pos_hint} 输出含非有限值")
            return h
        # 兜底路径（兼容无 rknn_runtime 的 mock 对象）
        n_seq = int(emb.shape[1])
        inputs, _order = hb.build_ar_inputs(
            lit, np.ascontiguousarray(emb, dtype=np.float32), n_seq - 1,
            self._rope_for(self._sid), ctrl)
        out = hb.guarded_inference(lit, inputs)
        if out is None:
            raise RuntimeError(f"ar_body inference() 返回 None pos={pos_hint}")
        if not read_hidden:
            return None
        h = self._hidden(out)
        if not np.all(np.isfinite(h)):
            raise RuntimeError(f"ar_body pos={pos_hint} 输出含非有限值")
        return h

    def _decode_step(self, emb_1_1_d: np.ndarray, pos: int, rope1=None, *,
                     read_hidden: bool = True) -> Optional[np.ndarray]:
        ctrl = np.array([_decode_ctrl(pos)], dtype=np.int32)
        return self._ar_step(emb_1_1_d, ctrl, read_hidden=read_hidden, pos_hint=pos)

    def _run_prompt(self, emb: np.ndarray) -> Tuple[np.ndarray, int]:
        """把 prompt 写进 KV cache，返回最后一个位置的 hidden 与 prompt 长度。"""
        b = self._bundle
        P = int(emb.shape[1])
        ent128, ent1 = b["entries"][_PREFILL], b["entries"][1]
        h: Optional[np.ndarray] = None
        if P >= _PREFILL:
            sid = int(ent128["dynamic_idx"])
            self._set_shape(sid)
            n_chunks = P // _PREFILL
            start = n_chunks * _PREFILL
            for c in range(n_chunks):
                pos = c * _PREFILL
                ctrl = (ent128["groups"][0][0] if pos == 0 else
                        np.array([[pos, _PREFILL, 0, 0, 0, pos, 0, pos, 1]],
                                 dtype=np.int32))
                need_h = (c == n_chunks - 1 and start == P)
                h = self._ar_step(
                    emb[:, pos:pos + _PREFILL, :], ctrl,
                    read_hidden=need_h, pos_hint=pos)
        else:
            sid = int(ent1["dynamic_idx"])
            self._set_shape(sid)
            h = self._ar_step(
                emb[:, 0:1, :], ent1["groups"][0][0],
                read_hidden=(P == 1), pos_hint=0)
            start = 1
        if start < P:
            sid1 = int(ent1["dynamic_idx"])
            self._set_shape(sid1)
            for pos in range(start, P):
                h = self._decode_step(
                    emb[:, pos:pos + 1, :], pos, read_hidden=(pos == P - 1))
        assert h is not None
        return h, P

    def generate(self, prompt_emb: np.ndarray, max_frames: int, temperature: float,
                 top_k, top_p, seed: int, on_step=None):
        """自回归生成 -> (delay 行 ``[L, 8]``, info)。"""
        self._ensure_ar()
        try:
            return self._generate(prompt_emb, max_frames, temperature, top_k,
                                  top_p, seed, on_step)
        finally:
            if not self.resident:
                self._release_ar()

    def _generate(self, prompt_emb, max_frames, temperature, top_k, top_p, seed,
                  on_step=None):
        rng = np.random.default_rng(int(seed))
        t0 = time.perf_counter()
        h, cur = self._run_prompt(prompt_emb)
        prefill_s = time.perf_counter() - t0

        state = _SamplerState()
        rows: List[np.ndarray] = []
        sid1 = int(self._bundle["entries"][1]["dynamic_idx"])
        self._set_shape(sid1)
        rope1 = self._rope_for(sid1)
        me = self.shared.modality_f32
        step_s: List[float] = []
        stopped = False
        for i in range(int(max_frames)):
            ts = time.perf_counter()
            logits = (me @ h).reshape(N_CB, V_CB)
            codes = _sampler_step(logits, state, temperature, top_k, top_p, rng)
            rows.append(codes)
            if on_step is not None:
                try:
                    on_step(i + 1, int(max_frames))
                except Exception:  # noqa: BLE001 — 回调不该拖垮合成
                    pass
            if state.done:
                stopped = True
                break
            emb = self.shared.frame_embed(codes).reshape(1, 1, -1)
            h = self._decode_step(emb, cur, rope1)
            cur += 1
            step_s.append(time.perf_counter() - ts)

        info = {
            "rows": len(rows),
            "prompt_len": int(prompt_emb.shape[1]),
            "prefill_s": round(prefill_s, 4),
            "step_median_s": (round(sorted(step_s)[len(step_s) // 2], 6)
                              if step_s else None),
            "gen_s": round(sum(step_s), 3),
            "stopped": stopped,
            "kv_used": cur,
        }
        return np.stack(rows, axis=0), info

    # ---- codec ----
    def _set_codec_shape(self, seg: str, lit, want: int) -> None:
        shapes = self._codec_shapes.get(seg)
        if shapes is None:
            shapes = {}
            last_g: Optional[int] = None
            n_expect = len(_ENC_SAMPLES) if seg == "codec_encoder" else len(_DEC_FRAMES)
            for rng in (range(n_expect), range(n_expect, 4)):
                for g in rng:
                    try:
                        lit.set_shape(g)
                    except Exception:  # noqa: BLE001
                        break
                    last_g = g
                    sh = self.hb.in_attrs(lit)[0]["shape"]
                    if len(sh) >= 2:
                        shapes[int(sh[-1])] = g
                if int(want) in shapes:
                    break
            self._codec_shapes[seg] = shapes
            self._codec_sid[seg] = last_g
        sid = shapes.get(int(want))
        if sid is None:
            raise RuntimeError(f"{seg} 没有长度={want} 的形状组（支持 {sorted(shapes)}）")
        if self._codec_sid.get(seg) != sid:
            lit.set_shape(sid)
            self._codec_sid[seg] = sid

    def _ensure_codec(self, seg: str):
        attr = "_enc" if seg == "codec_encoder" else "_dec"
        lit = getattr(self, attr)
        if lit is None:
            lit, _init_s = self._load_segment(seg)
            setattr(self, attr, lit)
            self._codec_shapes.pop(seg, None)
            self._codec_sid.pop(seg, None)
        return lit

    def _release_codec(self, seg: str) -> None:
        attr = "_enc" if seg == "codec_encoder" else "_dec"
        lit = getattr(self, attr)
        if lit is None:
            return
        setattr(self, attr, None)
        self._codec_shapes.pop(seg, None)
        self._codec_sid.pop(seg, None)
        try:
            lit.release()
        except Exception:  # noqa: BLE001
            pass

    def encode_ref(self, wav: np.ndarray) -> np.ndarray:
        """参考音频 ``[1, S]`` -> delay 后的参考码 ``[L, 8]``。"""
        lit = self._ensure_codec("codec_encoder")
        try:
            S = int(wav.shape[1])
            self._set_codec_shape("codec_encoder", lit, S)
            out = self.hb.guarded_inference(
                lit, [np.ascontiguousarray(wav, dtype=np.float32)])
            if out is None:
                raise RuntimeError("codec_encoder inference() 返回 None")
            lat = np.asarray(out[0], dtype=np.float32)
            codes = _rvq_encode(lat, self.shared.rvq)[:, 0, :].T   # [T, 8]
            return apply_delay(np.ascontiguousarray(codes, dtype=np.int64))
        finally:
            if not self.resident_codec:
                self._release_codec("codec_encoder")

    def _decode_once(self, lat_bct: np.ndarray) -> np.ndarray:
        """单次前向：latent [1,1024,T] -> 波形（T 已补齐到形状组）。"""
        lit = self._ensure_codec("codec_decoder")
        T = int(lat_bct.shape[2])
        F = next((f for f in _DEC_FRAMES if f >= T), None)
        if F is None:
            raise RuntimeError(
                f"生成 {T} 帧，超过 codec_decoder 支持的上限 {_DEC_MAX_FRAMES}")
        if F != T:
            # 边缘复制而不是补零：decoder 是卷积结构，补零会让尾部真实帧
            # 吃到「突然归零」的上下文。
            lat_bct = np.pad(lat_bct, ((0, 0), (0, 0), (0, F - T)), mode="edge")
        self._set_codec_shape("codec_decoder", lit, F)
        out = self.hb.guarded_inference(
            lit, [np.ascontiguousarray(lat_bct, dtype=np.float32)])
        if out is None:
            raise RuntimeError("codec_decoder inference() 返回 None")
        wav = np.asarray(out[0], dtype=np.float32).reshape(-1)
        return np.ascontiguousarray(wav[: T * HOP_LENGTH])

    def _decode_chunked(self, lat: np.ndarray, overlap_frames: int) -> np.ndarray:
        """长 latent 分块解码 + 交叉淡变拼接（绕过 250 帧单次上限）。

        块窗口固定 250 帧（= 10 s，codec_decoder 最大形状组），相邻块重叠
        ``overlap_frames`` 帧做线性交叉淡变；最后一块起点对齐到 T-250，
        使音频尾部不留边缘补齐的痕迹。每个位置的权重和恰好为 1。
        """
        T = int(lat.shape[2])
        win = _DEC_MAX_FRAMES
        ov = max(1, min(int(overlap_frames), win // 4))
        stride = win - ov
        starts: List[int] = []
        s = 0
        while s + win < T:
            starts.append(s)
            s += stride
        starts.append(max(0, T - win))
        if len(starts) > 1 and starts[-1] <= starts[-2]:
            starts.pop()

        total = T * HOP_LENGTH
        acc = np.zeros(total, dtype=np.float64)
        wacc = np.zeros(total, dtype=np.float64)
        for k, st in enumerate(starts):
            seg_frames = min(win, T - st)
            block = np.ascontiguousarray(lat[:, :, st:st + seg_frames])
            wav = self._decode_once(block)
            n = seg_frames * HOP_LENGTH
            off = st * HOP_LENGTH
            w = np.ones(n, dtype=np.float64)
            if k > 0:
                fin = min((starts[k - 1] + win - st) * HOP_LENGTH, n)
                if fin > 0:
                    w[:fin] = np.linspace(0.0, 1.0, fin)
            if k < len(starts) - 1:
                fout = min((st + win - starts[k + 1]) * HOP_LENGTH, n)
                if fout > 0:
                    w[n - fout:] = np.linspace(1.0, 0.0, fout)
            acc[off:off + n] += wav[:n].astype(np.float64) * w
            wacc[off:off + n] += w
        out = acc / np.maximum(wacc, 1e-8)
        return np.ascontiguousarray(out[:total].astype(np.float32))

    def decode(self, codes_TN: np.ndarray,
               overlap_frames: int = _DEC_DEFAULT_OVERLAP) -> np.ndarray:
        """``[T, 8]`` 原始码 -> 24 kHz mono float32 波形。

        T <= 250 走单次前向（与旧版逐位一致）；T > 250 自动分块解码，
        上限从「250 帧 = 10 s」放开到「KV cache 装得下多少就多少」。
        """
        lat = _rvq_decode(np.ascontiguousarray(codes_TN.T)[:, None, :],
                          self.shared.rvq)
        T = int(lat.shape[2])
        lit = self._ensure_codec("codec_decoder")
        try:
            if T <= _DEC_MAX_FRAMES:
                return self._decode_once(lat)
            return self._decode_chunked(lat, int(overlap_frames))
        finally:
            if not self.resident_decoder:
                self._release_codec("codec_decoder")


    def close(self) -> None:
        self._release_ar()
        self._release_codec("codec_encoder")
        self._release_codec("codec_decoder")


# --------------------------------------------------------------------------- #
# SDK backend
# --------------------------------------------------------------------------- #
class HiggsTTSBackend:
    """Higgs Audio v3 TTS backend —— 文本进，24 kHz 音频出。

    ``run_text(prompt)`` 返回 ``(prompt_str, [AudioAttachment])``，里面装的是
    24 kHz mono 32-bit IEEE float 的 WAV 字节。

    参考音频（``ref_wav``）是**可选**的：给了就是音色克隆（``ref_text`` 可选，
    给了会一并写进 prompt），不给就是零样本合成。

    ⚠️ 板端 paged KV cache 一页 512 token，模型支持最多 8 页（4096 token）⇒
    ``prompt 长度 + 生成长度`` 必须 <= ``kvcache_tokens``（缺省 1024；
    可显式传 512/1024/2048/4096，已验证多页绑定与跨页一致性）。
    超出时自动压缩 ``max_frames``；连最小帧数都不够则直接报错。
    """

    def __init__(
        self,
        spec=None,
        *,
        npu: Optional[int] = None,
        device_id: Optional[Union[bytes, str]] = None,
        model_dir=None,
        core_mask: Optional[int] = None,
        kvcache_tokens: Optional[int] = None,
        resident: bool = False,
    ):
        self.spec = spec
        self.last_info: Optional[Dict[str, Any]] = None   # 最近一次合成的分段报告
        self._ref_cache: Dict[tuple, Any] = {}            # 参考码缓存（见 _ref_code）
        self.model_dir = _resolve_higgs_model_dir(spec, model_dir)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Higgs 模型目录不存在: {self.model_dir}")
        if not (self.model_dir / _RUNTIME_FILE).is_file():
            raise FileNotFoundError(
                f"Higgs 板端运行时不存在: {self.model_dir / _RUNTIME_FILE}")
        if not (self.model_dir / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Higgs CPU 侧权重包不存在: {self.model_dir / 'manifest.json'}"
                "（需要 text_embedding/modality_embedding/rvq/tokenizer 四个文件）")

        opts = (getattr(spec, "options", None) or {}) if spec is not None else {}
        if kvcache_tokens is None:
            kvcache_tokens = int(opts.get("higgs_kvcache_tokens", 1024))
        if int(kvcache_tokens) > 4096:
            raise ValueError(
                f"kvcache_tokens={kvcache_tokens} 超过模型支持的上下文上限（8 页 × 512 = 4096 token）")
        if core_mask is None:
            core_mask = int(getattr(spec, "core_mask", 0xFF) or 0xFF) if spec is not None else 0xFF
        self.core_mask = int(core_mask)
        self.kvcache_tokens = int(kvcache_tokens)
        self.resident = bool(opts.get("higgs_resident", resident))
        self.resident_codec = bool(opts.get("higgs_resident_codec", False))
        self.eager_load = bool(opts.get("higgs_eager_load", self.resident))

        t0 = time.perf_counter()
        self._engine = _HiggsEngine(self.model_dir, device_id, npu, self.core_mask,
                                    self.kvcache_tokens, self.resident,
                                    self.resident_codec)
        self._device_id = self._engine._raw_device_id
        if self.resident and self.eager_load:
            try:
                _ = self._engine.shared.modality_f32
                _ = self._engine.special_ids
                self._engine._ensure_ar()
                self._engine._ensure_codec("codec_decoder")
            except Exception:
                self._engine.close()
                raise
        LOG.info(
            "HiggsTTSBackend 已就绪: model_dir=%s device=%s kv=%d resident=%s "
            "resident_decoder=%s 启动 %.1f s",
            self.model_dir,
            (self._device_id.decode(errors="replace")
             if isinstance(self._device_id, bytes) else str(self._device_id)),
            self.kvcache_tokens, self.resident, self._engine.resident_decoder,
            time.perf_counter() - t0)

    # ------------------------------------------------------------------ #
    def _ref_cache_dir(self) -> Optional[Path]:
        env = os.environ.get("WDNAI_HIGGS_REF_CACHE_DIR")
        if env is not None:
            v = env.strip()
            if not v or v.lower() in ("0", "off", "false", "none"):
                return None
            return Path(v)
        voices_env = os.environ.get("WDNAI_TTS_USER_VOICES_DIR")
        if voices_env:
            return Path(voices_env) / ".higgs_ref_cache"
        return Path.home() / ".cache" / "wdnai" / "higgs_ref_cache"

    def _ref_disk_path(self, ref_wav, ref_seconds: int) -> Optional[Path]:
        cdir = self._ref_cache_dir()
        if cdir is None:
            return None
        try:
            h = hashlib.sha256()
            h.update(f"higgs_ref_v1:{int(ref_seconds)}:".encode())
            with open(str(ref_wav), "rb") as f:
                for blk in iter(lambda: f.read(1 << 18), b""):
                    h.update(blk)
            for fn in ("codec_encoder.rknn", "codec_encoder.weight", "rvq.npz"):
                st = (self.model_dir / fn).stat()
                h.update(f":{fn}:{st.st_size}:{int(st.st_mtime)}".encode())
            return cdir / f"{h.hexdigest()[:24]}.npy"
        except Exception:  # noqa: BLE001
            return None

    def _ref_mem_key(self, ref_wav, ref_seconds: int) -> Optional[tuple]:
        try:
            p = Path(str(ref_wav))
            st = p.stat()
            return (str(p), int(st.st_size), int(st.st_mtime), int(ref_seconds))
        except Exception:  # noqa: BLE001
            return None

    def _ref_cache_put(self, key: Optional[tuple], arr: np.ndarray) -> None:
        if key is None:
            return
        if len(self._ref_cache) >= 32:
            self._ref_cache.clear()
        self._ref_cache[key] = arr.copy()

    @staticmethod
    def _ref_disk_load(dp: Optional[Path]) -> Optional[np.ndarray]:
        if dp is None or not dp.is_file():
            return None
        try:
            arr = np.load(dp, allow_pickle=False)
            if (isinstance(arr, np.ndarray) and arr.ndim == 2
                    and arr.shape[1] == N_CB and arr.dtype == np.int64):
                return arr
        except Exception:  # noqa: BLE001
            pass
        return None

    @staticmethod
    def _ref_disk_save(dp: Optional[Path], code: np.ndarray) -> None:
        if dp is None:
            return
        try:
            dp.parent.mkdir(parents=True, exist_ok=True)
            tmp = dp.with_name(f"{dp.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, code)
            os.replace(tmp, dp)
            try:
                os.chmod(dp, 0o644)
            except OSError:
                pass
        except Exception:  # noqa: BLE001
            pass

    def _preencode_refs(self, refs) -> int:
        """批量预编码未命中的参考音色，避免逐音色反复卸载/重载 ar_body。"""
        eng = self._engine
        seen: set = set()
        missing: List[Tuple[str, int, tuple, Optional[Path]]] = []
        for item in refs or ():
            try:
                rw, rs = item[0], int(item[1] or 4)
            except Exception:  # noqa: BLE001
                continue
            key = self._ref_mem_key(rw, rs) if rw else None
            if key is None or key in seen or key in self._ref_cache:
                continue
            seen.add(key)
            dp = self._ref_disk_path(rw, rs)
            arr = self._ref_disk_load(dp)
            if arr is not None:
                self._ref_cache_put(key, arr)
                continue
            missing.append((str(rw), rs, key, dp))
        if not missing:
            return 0

        t0 = time.perf_counter()
        if eng._dec is not None:
            eng._release_codec("codec_decoder")
        if eng._ar is not None:
            eng._release_ar()
        was_rc = eng.resident_codec
        eng.resident_codec = True
        encoded = 0
        try:
            for rw, rs, key, dp in missing:
                code = eng.encode_ref(_load_ref_wav(rw, rs))
                encoded += 1
                self._ref_cache_put(key, code)
                self._ref_disk_save(dp, code)
        finally:
            eng.resident_codec = was_rc
            if not was_rc:
                eng._release_codec("codec_encoder")
        LOG.info("Higgs 批量预编码参考音色: %d 个（耗时 %.1f s）",
                 encoded, time.perf_counter() - t0)
        return encoded

    def _ref_code(self, ref_wav, ref_seconds: int):
        """参考音频 -> delay 后的参考码（内存 + 磁盘二级缓存）。"""
        eng = self._engine
        key = self._ref_mem_key(ref_wav, ref_seconds)
        if key is not None:
            hit = self._ref_cache.get(key)
            if hit is not None:
                return hit.copy()
        disk_path = self._ref_disk_path(ref_wav, ref_seconds)
        arr = self._ref_disk_load(disk_path)
        if arr is not None:
            self._ref_cache_put(key, arr)
            return arr.copy()
        if eng._dec is not None:
            eng._release_codec("codec_decoder")
        if eng._ar is not None:
            eng._release_ar()
        code = eng.encode_ref(_load_ref_wav(ref_wav, ref_seconds))
        self._ref_cache_put(key, code)
        self._ref_disk_save(disk_path, code)
        return code

    def _build_prompt_emb(self, eng, text_ids, ref_text_ids, ref_delayed):
        """prompt token 序列 -> ``[1, P, 2560]`` embedding（音频段用帧 embedding 替换）。"""
        ids = eng.special_ids
        sw = eng.shared
        seq: List[int] = [ids[_TOK_TTS]]
        segs: List[Tuple[int, np.ndarray]] = []
        if ref_delayed is not None:
            if ref_text_ids:
                seq.append(ids[_TOK_REF_TEXT])
                seq.extend(int(t) for t in ref_text_ids)
            seq.append(ids[_TOK_REF_AUDIO])
            start = len(seq)
            seq.extend([PLACEHOLDER] * int(ref_delayed.shape[0]))
            segs.append((start, ref_delayed))
        seq.append(ids[_TOK_TEXT])
        seq.extend(int(t) for t in text_ids)
        seq.append(ids[_TOK_AUDIO])

        pieces: List[np.ndarray] = []
        cursor = 0
        for start, codes in segs:
            if start > cursor:
                pieces.append(sw.text_embed(seq[cursor:start]))
            pieces.append(sw.frame_embed(codes))
            cursor = start + int(codes.shape[0])
        if cursor < len(seq):
            pieces.append(sw.text_embed(seq[cursor:]))
        emb = np.concatenate(pieces, axis=0)[None]
        return np.ascontiguousarray(emb, dtype=np.float32), int(emb.shape[1])

    # ------------------------------------------------------------------ #
    def run_text(self, prompt: str, **overrides: Any) -> Tuple[str, List[Any]]:
        """``LLMSession._dispatch`` 调用的公开入口（24 kHz mono float32 WAV）。

        短文本走与旧版完全相同的单段路径（逐位可复现）；长文本自动按句分段、
        逐段合成后拼接 —— 这是绕过「单次前向 250 帧」与「单页 KV 512 token」
        两道硬上限的唯一办法。

        覆盖参数：ref_wav / ref_text / ref_seconds / seed / temperature /
        top_k / top_p / max_frames（None = 每段按 KV 预算自动）/ volume /
        no_play / on_audio_chunk / on_step / segment_tokens / gap_ms /
        decode_overlap_frames / instruct。

        ``instruct``：情绪/风格指令。Higgs 官方协议把控制标签作为
        **句子级**标签放在每句句首（``<|emotion:elation|>``，tokenizer
        编成单个特殊 id 151681）；这里接受完整标签、裸情绪名（自动补成
        ``<|emotion:NAME|>``）或普通自然语言前缀。控制标签按官方要求逐句
        注入（自然语言兜底只放整段最前），正文分段/重切仍按原正文计算。
        """
        from ..attachment import AudioAttachment

        text = str(prompt or "").strip()
        if not text:
            raise ValueError("TTS: empty text")

        eng = self._engine
        if eng is None:
            raise RuntimeError("HiggsTTSBackend 已 close()，需要重新构造才能再合成")
        tok = eng.tokenizer

        ref_wav = overrides.get("ref_wav")
        ref_text = overrides.get("ref_text") or None
        ref_seconds = int(overrides.get("ref_seconds", 4) or 4)
        seed = int(overrides.get("seed", 1234) or 0)
        temperature = float(overrides.get("temperature", 0.8))
        top_k = overrides.get("top_k", 50)
        top_p = overrides.get("top_p", 0.0) or None
        raw_max_frames = overrides.get("max_frames")
        volume = float(overrides.get("volume", 1.0))
        no_play = bool(overrides.get("no_play", False))
        on_audio_chunk = overrides.get("on_audio_chunk", None)
        on_step = overrides.get("on_step", None)
        gap_ms = float(overrides.get("gap_ms", _SILENCE_GAP_MS))
        para_gap_ms = float(overrides.get("para_gap_ms", max(gap_ms, 550.0)))
        dec_ov = int(overrides.get("decode_overlap_frames", _DEC_DEFAULT_OVERLAP))

        # 情绪/风格指令 → 内联控制 token 前缀（官方写法：<|emotion:elation|>
        # 写在正文最前；tokenizer 会把它编成单个特殊 id）。
        raw_instruct = str(overrides.get("instruct") or "").strip()
        prefix = _emotion_prefix(raw_instruct)
        prefix_tok = (len(tok.encode(prefix, add_special_tokens=False).ids)
                      if prefix else 0)
        if prefix:
            LOG.info("Higgs 情绪/指令前缀：%r（%d token）", prefix, prefix_tok)

        ref_delayed = None
        ref_text_ids = None
        preencode_refs = overrides.get("preencode_refs")
        if preencode_refs:
            batch = []
            if ref_wav:
                batch.append((ref_wav, ref_seconds))
            batch.extend(preencode_refs)
            self._preencode_refs(batch)
        if ref_wav:
            ref_delayed = self._ref_code(ref_wav, ref_seconds)
            if ref_text:
                ref_text_ids = tok.encode(str(ref_text),
                                          add_special_tokens=False).ids

        # ---- 分段预算：段内「token + 预计生成帧」必须装进 KV 页 ----
        ref_tokens = 0
        if ref_delayed is not None:
            ref_tokens = (1 + len(ref_text_ids or []) + 1
                          + int(ref_delayed.shape[0]))
        kv_budget = self.kvcache_tokens - _PROMPT_FIXED_TOKENS - ref_tokens

        def _tok_count(s: str) -> int:
            return len(tok.encode(s, add_special_tokens=False).ids)

        seg_budget = int(overrides.get("segment_tokens") or kv_budget)
        seg_budget = max(_SEG_MIN_CHARS, min(seg_budget, kv_budget))
        # 官方 emotion/style 标签是 sentence-level：每句句首各带一份 ⇒
        # 预算按「每句一条前缀」计入（自然语言兜底仍只在段首加一次）。
        _prefix_is_tag = bool(prefix) and prefix.startswith("<|") and prefix.endswith("|>")
        if prefix_tok and not _prefix_is_tag:
            seg_budget = max(_SEG_MIN_CHARS, seg_budget - prefix_tok)
        segments = _pack_segments(
            text, _tok_count, seg_budget,
            sentence_prefix_tokens=(prefix_tok if _prefix_is_tag else 0),
        )
        # 慢语速/情绪下实际帧数可能超过 10 帧/token 的均值估计；若单段按
        # 最坏上界已逼近 KV 预算，提前按句重切，避免打满后整段重生成。
        if len(segments) == 1:
            _n_sent = len(_split_sentences(text))
            _extra_prefix = (prefix_tok * max(1, _n_sent)
                             if _prefix_is_tag else prefix_tok)
            _eff_tokens = _tok_count(text) + _extra_prefix
            if _eff_tokens * (1.0 + _FRAMES_PER_TOKEN_WORST) + _pause_extra_frames(text) > kv_budget:
                seg_budget = max(_SEG_MIN_CHARS, (seg_budget * 2) // 3)
                segments = _pack_segments(
                    text, _tok_count, seg_budget,
                    sentence_prefix_tokens=(prefix_tok if _prefix_is_tag else 0),
                )
        long_form = len(segments) > 1
        _trim_req = overrides.get("trim_silence")
        trim_keep_ms = float(overrides.get("trim_keep_ms", _TRIM_KEEP_MS))
        apply_trim = (long_form if _trim_req is None else bool(_trim_req)) and trim_keep_ms >= 0
        _mp = overrides.get("max_pause_ms")
        max_pause_ms = (_MAX_PAUSE_MS if long_form else 0.0) if _mp is None else float(_mp)
        if long_form:
            LOG.info("Higgs 长文本分段：%d 字 -> %d 段（每段 token 预算 %d / "
                     "KV 上限 %d，参考音频占 %d token）",
                     len(text), len(segments), seg_budget, kv_budget, ref_tokens)
        else:
            # 单段走原文，保证与旧行为逐位一致
            segments = [text]
            LOG.info("Higgs 单段合成：%d 字（token 预算 %d，参考音频占 %d）",
                     len(text), seg_budget, ref_tokens)

        _pc = overrides.get("peak_ceiling", _PEAK_CEILING)
        non_streaming = bool(overrides.get("non_streaming_mode", False))
        stream_segments = bool(overrides.get("stream_segments", not non_streaming))
        t0 = time.perf_counter()
        was_resident = eng.resident
        was_resident_decoder = eng.resident_decoder
        if long_form and not was_resident:
            # 不常驻时每段都要重载 ar_body（约 13 s）：60 段 = 13 分钟纯加载，
            # 而合成本身约 8 分钟。合成结束后恢复原状并释放。
            eng.resident = True
            eng.resident_decoder = True
            LOG.info("长文本分段：临时启用段常驻（避免每段重载 ~13 s）")

        audios: List[np.ndarray] = []
        seg_gaps_ms: List[float] = []
        seg_info: List[Dict[str, Any]] = []
        tmp_resident = False
        try:
            queue: List[str] = list(segments)
            retries = 0
            idx = 0
            while queue:
                seg = queue.pop(0)
                seg_after_ms = gap_ms
                _tail_tag = ""
                _pm = _TRAILING_PAUSE_RE.search(seg)
                if _pm is not None:
                    _tail_tag = _pm.group(0)
                    if "long_pause" in _tail_tag:
                        seg_after_ms = para_gap_ms
                    seg = seg[:_pm.start()].strip()
                if not seg:
                    continue
                seg_full = _apply_emotion_prefix(seg, prefix) if prefix else seg
                text_ids = tok.encode(seg_full, add_special_tokens=False).ids
                if not text_ids:
                    continue
                emb, prompt_len = self._build_prompt_emb(
                    eng, text_ids, ref_text_ids, ref_delayed)
                budget = self.kvcache_tokens - prompt_len
                if raw_max_frames is None:
                    # 动态帧上限，避免失控不吐 EOC 跑满 KV
                    cap = min(budget, max(160, int(len(text_ids) * 18.0)))
                else:
                    cap = min(int(raw_max_frames), budget)
                if cap < _MIN_FRAMES:
                    head, tail = _cut_half(seg)
                    retries += 1
                    if not head or not tail or retries > _SEG_MAX_RETRY:
                        raise ValueError(
                            f"prompt 长度 {prompt_len} 太大：paged KV cache 只有 "
                            f"{self.kvcache_tokens} token，剩不下 {_MIN_FRAMES} "
                            f"帧生成空间（该段 {len(seg)} 字）。")
                    if not eng.resident:
                        eng.resident = True
                        eng.resident_decoder = True
                        tmp_resident = True
                    queue.insert(0, tail + _tail_tag)
                    queue.insert(0, head)
                    continue

                seg_seed = (seed + idx if long_form else seed) + retries * 97
                rows, sinfo = eng.generate(
                    emb, cap, temperature, top_k, top_p, seg_seed, on_step)
                if not sinfo["stopped"] and len(seg) > _SEG_MIN_CHARS:
                    # 打满预算 ⇒ 这段被截断在句子中间，对半重切重来。
                    head, tail = _cut_half(seg)
                    retries += 1
                    if head and tail and retries <= _SEG_MAX_RETRY:
                        LOG.warning(
                            "段打满 KV 预算（%d 行 / prompt %d token / cap %d），"
                            "对半重切：%r",
                            sinfo["rows"], prompt_len, cap, seg[:24])
                        if not eng.resident:
                            eng.resident = True
                            tmp_resident = True
                        queue.insert(0, tail + _tail_tag)
                        queue.insert(0, head)
                        continue

                codes = reverse_delay(rows)
                wav_seg = eng.decode(codes, dec_ov)
                raw_s = wav_seg.size / float(HIGGS_SAMPLE_RATE)
                if apply_trim:
                    wav_seg = _trim_edges(wav_seg, trim_keep_ms)
                audios.append(wav_seg)
                seg_gaps_ms.append(seg_after_ms)
                seg_info.append({
                    "index": idx,
                    "chars": sum(1 for c in seg if not c.isspace()),
                    "prompt_len": int(prompt_len),
                    "rows": int(sinfo["rows"]),
                    "frames": int(codes.shape[0]),
                    "audio_s_raw": round(raw_s, 3),
                    "audio_s": round(wav_seg.size / float(HIGGS_SAMPLE_RATE), 3),
                    "stopped": bool(sinfo["stopped"]),
                    "gen_s": sinfo["gen_s"],
                })
                if long_form:
                    LOG.info("段 %d/%d：%d 字 / prompt %d token -> %d 帧 / %.2f s%s%s",
                             idx + 1, len(segments),
                             seg_info[-1]["chars"], seg_info[-1]["prompt_len"],
                             seg_info[-1]["frames"], seg_info[-1]["audio_s"],
                             ("(裁剪 -%.2fs)" % (raw_s - seg_info[-1]["audio_s"])
                              if apply_trim and raw_s - seg_info[-1]["audio_s"] > 0.005 else ""),
                             "" if seg_info[-1]["stopped"] else "(打满预算)")
                    if on_audio_chunk is not None and stream_segments:
                        try:
                            chunk_out = wav_seg
                            if max_pause_ms > 0:
                                chunk_out, _ = _cap_pauses(chunk_out, max_pause_ms)
                            chunk_out, _ = _normalize_peak(chunk_out, float(_pc))
                            if idx > 0 and gap_ms > 0:
                                _g = np.zeros(int(gap_ms * HIGGS_SAMPLE_RATE / 1000.0),
                                              dtype=np.float32)
                                chunk_out = np.concatenate([_g, chunk_out])
                            on_audio_chunk(chunk_out, HIGGS_SAMPLE_RATE)
                        except Exception:  # noqa: BLE001
                            pass
                idx += 1
        finally:
            if (long_form or tmp_resident) and not was_resident:
                eng.resident = False
                eng.resident_decoder = was_resident_decoder
                eng.close()

        if not audios:
            raise RuntimeError("TTS produced no audio")
        # 单段可能因打满 KV 预算被重切成多段（audios>1）；必须把所有段
        # 拼回去，否则会静默丢掉后半段正文（2026-12-16 实测）。
        _multi_out = long_form or len(audios) > 1
        if _multi_out:
            parts: List[np.ndarray] = []
            for k, a in enumerate(audios):
                if k:
                    g_ms = seg_gaps_ms[k - 1] if k - 1 < len(seg_gaps_ms) else gap_ms
                    if g_ms > 0:
                        parts.append(np.zeros(int(g_ms * HIGGS_SAMPLE_RATE / 1000.0),
                                              dtype=np.float32))
                parts.append(a)
            wav = np.concatenate(parts)
        else:
            wav = audios[0]

        if max_pause_ms > 0:
            _pre_cap_s = wav.size / float(HIGGS_SAMPLE_RATE)
            wav, n_cuts = _cap_pauses(wav, max_pause_ms)
            if n_cuts:
                LOG.info("静音封顶：%d 处 <= %.0f ms，%.2f s -> %.2f s（去掉 %.2f s）",
                         n_cuts, max_pause_ms, _pre_cap_s,
                         wav.size / float(HIGGS_SAMPLE_RATE),
                         _pre_cap_s - wav.size / float(HIGGS_SAMPLE_RATE))

        wav = np.ascontiguousarray(wav, dtype=np.float32)
        wav, _peak_gain = _normalize_peak(wav, float(_pc))
        if _peak_gain != 1.0:
            LOG.info("峰值归一化：增益 %.4f（%.2f dB），峰值 -> %.4f",
                     _peak_gain, 20.0 * float(np.log10(_peak_gain)),
                     float(np.abs(wav).max()))
        elapsed = time.perf_counter() - t0
        duration = wav.size / float(HIGGS_SAMPLE_RATE)
        self.last_info = {
            "mode": "longform" if _multi_out else "single",
            "text_chars": len(text),
            "segments": seg_info,
            "seg_budget_tokens": seg_budget,
            "kv_budget_tokens": kv_budget,
            "gap_ms": gap_ms if long_form else 0.0,
            "decode_overlap_frames": dec_ov,
            "instruct": raw_instruct,
            "prefix": prefix,
            "seed": seed,
            "audio_s": round(duration, 3),
            "peak_gain": round(float(_peak_gain), 6),
            "elapsed_s": round(elapsed, 3),
        }
        LOG.info(
            "Higgs 合成完成: %.2f s 音频 / %.2f s 墙钟（RTF %.3f），%s，段数 %d",
            duration, elapsed, elapsed / max(duration, 1e-6),
            "长文本分段" if _multi_out else "单段", len(seg_info))

        if on_audio_chunk is not None and (not long_form or not stream_segments):
            try:
                # 按 <=10 s 切片推送，兼容 UDS/DDS 单包上限
                _step = HIGGS_SAMPLE_RATE * 10
                for _k in range(0, wav.size, _step):
                    on_audio_chunk(wav[_k:_k + _step], HIGGS_SAMPLE_RATE)
            except Exception:  # noqa: BLE001
                pass
        if not no_play:
            self._play(wav, volume)

        return prompt, [
            AudioAttachment(
                encode_wav_f32(wav, HIGGS_SAMPLE_RATE),
                mime_type="audio/wav",
            ),
        ]

    # ------------------------------------------------------------------ #
    def run_images(self, prompt: str, images: list, **overrides: Any) -> str:
        """Higgs 不吃图片 —— 退回纯文本合成。"""
        return self.run_text(prompt, **overrides)[0]

    def run_video(self, prompt: str, frames: list, **overrides: Any) -> str:
        """Higgs 不吃视频帧 —— 退回纯文本合成。"""
        return self.run_text(prompt, **overrides)[0]

    # ------------------------------------------------------------------ #
    def _play(self, wav, volume: float) -> None:
        """在本机声卡上播放（尽力而为，失败不影响合成结果）。"""
        try:
            from .tts import AudioPlayer
        except Exception as exc:  # noqa: BLE001
            LOG.warning("Higgs 播放失败（AudioPlayer 不可用）: %s", exc)
            return
        player = AudioPlayer(HIGGS_SAMPLE_RATE, device=None, volume=volume)
        try:
            player.play_chunk(wav)
        finally:
            player.close()

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """释放三段 RKNN 上下文与 paged KV cache 页面。"""
        eng = getattr(self, "_engine", None)
        if eng is None:
            return
        try:
            eng.close()
        finally:
            self._engine = None


__all__ = [
    "HiggsTTSBackend",
    "HIGGS_SAMPLE_RATE",
    "encode_wav_f32",
    "apply_delay",
    "reverse_delay",
]
