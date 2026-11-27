#!/usr/bin/env python3
"""板端冒烟：wdnai 的数字人后端（``AvatarBackend``）端到端跑一次。

跑在 **webui 的 venv** 里（没有 torch）—— 这正是要验证的：数字人整条
链路不再需要 PyTorch。

用法::

    python smoke_avatar_backend.py --avatar <形象 id> [--wav /tmp/asr_example.wav]
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path


def read_wav(path: Path):
    """读 wav → (pcm bytes, sample_rate, n_channels, sample_width)。

    用 **stdlib** 的 ``wave`` 模块 —— 不引入 soundfile（引擎 venv 里有，
    webui venv 里没有；现在音频在 RPC 上是裸 PCM，容器解析归调用方）。
    """
    with wave.open(str(path), "rb") as w:
        n_ch = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        pcm = w.readframes(w.getnframes())
    return pcm, rate, n_ch, width


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", required=True, help="形象 id")
    ap.add_argument("--wav", default="/tmp/asr_example.wav")
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args(argv)

    from wdnai.backends.avatar import AvatarBackend
    from wdnai.model import SystemLanguageModel

    pcm, rate, n_ch, width = read_wav(Path(args.wav))
    print("音频: {} 字节, {} Hz, {} ch, {} byte/样本".format(
        len(pcm), rate, n_ch, width))

    spec = SystemLanguageModel.lite_avatar()
    print("spec: kind={} variant={} model_dir={} size={}".format(
        spec.kind, spec.variant, spec.avatar_model_dir, spec.avatar_render_size))

    backend = AvatarBackend(spec)
    t0 = time.time()
    text, atts = backend.run_audio(
        pcm, sample_rate=rate, n_channels=n_ch, sample_width=width,
        avatar_id=args.avatar, fps=30, stride=args.stride,
    )
    elapsed = time.time() - t0

    print("\n摘要: {}".format(text))
    print("附件: {} 个, 第一个 = {}".format(
        len(atts), type(atts[0]).__name__ if atts else "-"))
    if atts:
        va = atts[0]
        print("  帧数={}  {}x{}  {:.0f} fps  总字节={}".format(
            len(va.frames), va.width, va.height, va.fps,
            sum(len(f) for f in va.frames)))
    print("总耗时 {:.1f}s".format(elapsed))

    backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
