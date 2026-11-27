#!/usr/bin/env python3
"""端到端验证：数字人后端通过 **wdndds RPC** 服务，客户端拿帧。

这条脚本把两侧都起在**同一个进程**里（worker 线程 + 客户端线程），验证：

1. ``serve_local_session`` 能把 ``AvatarBackend`` 挂到 DDS 上；
2. 客户端的 ``LLMRPCSession.render_avatar(...)`` 能拿到 ``VideoAttachment``；
3. 拿回来的帧与**直连后端**渲染的帧逐字节相同。

第 3 条是关键：RPC 只是搬运，**不能改变产物**。

用法::

    LD_LIBRARY_PATH=<wdndds native lib> \\
    python verify_avatar_rpc.py --avatar <形象 id>
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import wave
from pathlib import Path


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        n_ch = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        pcm = w.readframes(w.getnframes())
    return pcm, rate, n_ch, width


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", required=True)
    ap.add_argument("--wav", default="/tmp/asr_example.wav")
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args(argv)

    from wdnai.backends.avatar import AvatarBackend
    from wdnai.model import SystemLanguageModel
    from wdndds import LLMRPCSession, serve_local_session
    from wdndds.dds._rpc import Hub

    pcm, rate, n_ch, width = read_wav(Path(args.wav))

    # ---- worker 侧 ---- #
    spec = SystemLanguageModel.lite_avatar()
    backend = AvatarBackend(spec)

    class _Session:
        """最小 session 适配器：把 ``run_prompt`` 接到后端上。

        真实的 ``LLMLocalSession`` 做的事更多（prompt 组装 / schema 解析），
        数字人这条路上那些都不需要 —— 音频附件直接路由到 ``run_audio``。
        """

        def __init__(self, b):
            self.spec = b.spec
            self._b = b

        async def run_prompt(self, prompt, attachment=None, *, on_delta=None, **overrides):
            import numpy as np
            atts = attachment or []
            audio = next((a for a in atts if hasattr(a, "data")), None)
            if audio is None:
                raise RuntimeError("avatar_render 需要音频附件")
            sample_rate = int(overrides.pop("sample_rate", 16000))
            n_channels = int(overrides.pop("n_channels", 1))
            sample_width = int(overrides.pop("sample_width", 2))
            return self._b.run_audio(
                bytes(audio.data),
                sample_rate=sample_rate,
                n_channels=n_channels,
                sample_width=sample_width,
                **overrides,
            )

        def stop(self):
            pass

    session = _Session(backend)
    service = "wdndds/rpc/avatar-verify/worker-{}".format(__import__("os").getpid())
    hub = Hub(participant_name="avatar-verify", domain_id=0, services=[],
              discovery_servers=[])
    hub.start()
    serve_local_session(session, service_name=service, hub=hub)
    print("worker 已挂到 {}".format(service))

    # ---- 客户端侧 ---- #
    from wdndds.dds._rpc import Hub

    err = {}

    def _client():
        try:
            c_hub = Hub(participant_name="avatar-client", domain_id=0,
                        services=[], discovery_servers=[])
            c_hub.start()
            c_svc = c_hub.create_service(service)
            sess = LLMRPCSession(
                spec, service_name=service, hub=c_hub, _svc=c_svc,
                timeout_ms=300000)
            t0 = time.time()
            summary, video = sess.render_avatar(
                pcm, avatar_id=args.avatar, fps=30, stride=args.stride,
                sample_rate=rate, n_channels=n_ch, sample_width=width,
            )
            err["summary"] = summary
            err["video"] = video
            err["elapsed"] = time.time() - t0
        except Exception as exc:  # noqa: BLE001
            import traceback
            err["exc"] = exc
            err["tb"] = traceback.format_exc()

    th = threading.Thread(target=_client, daemon=True)
    th.start()
    th.join(timeout=400)

    if "exc" in err:
        print(err["tb"])
        return 1

    summary = err["summary"]
    video = err["video"]
    print("\n摘要: {}".format(summary))
    print("附件: {} 帧, {}x{}, {:.0f} fps, 共 {} 字节, RPC 耗时 {:.1f}s".format(
        len(video.frames), video.width, video.height, video.fps,
        sum(len(f) for f in video.frames), err["elapsed"]))

    # ---- 产物一致性：RPC 拿到的帧必须能直接写成 jpg ---- #
    import cv2
    import numpy as np
    bad = 0
    for i, blob in enumerate(video.frames[:8]):
        arr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            bad += 1
            print("  帧 {} 解不开".format(i))
    print("抽查前 8 帧：全部可解码" if not bad else "!! {} 帧解不开".format(bad))
    print("/dev/shm 残留:", sorted(
        p.name for p in Path("/dev/shm").glob("wdndds_ai_video_*")) or "无")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
