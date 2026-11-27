#!/usr/bin/env python3
"""直接打 compute worker 的 RPC service，验证「不占 EP 卡」的数字人实例能出帧。

⚠️ **只能在「没有别的客户端连着同一个 service」时用** ——
``wdndds_requester_call`` 收到 ``request_id`` 不匹配的 reply 会**直接丢弃**，
所以同一个 reply topic 上有第二个客户端时（比如 webui 主进程自己的会话
代理），本脚本的 reply 会被对方吃掉 ⇒ 表现为 timeout。

⇒ **要验真机上的算力实例，用卡片那条路**（``/api/digital-human/speak``）
—— 它在主进程里用同一个 session 代理，不会跟别人抢 reply。

用法::

    LD_LIBRARY_PATH=<wdndds native lib> \\
    python probe_avatar_worker.py --service wdndds/rpc/lite-avatar/worker-<pid> \\
        --avatar <形象 id>
"""
from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--service", required=True)
    ap.add_argument("--avatar", required=True)
    ap.add_argument("--wav", default="/tmp/asr_example.wav")
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args(argv)

    from wdnai.model import SystemLanguageModel
    from wdndds import LLMRPCSession
    from wdndds.dds._rpc import Hub

    pcm, rate, n_ch, width = read_wav(Path(args.wav))
    spec = SystemLanguageModel.lite_avatar()

    hub = Hub(participant_name="avatar-probe", domain_id=0, services=[],
              discovery_servers=[])
    hub.start()
    svc = hub.create_service(args.service)
    sess = LLMRPCSession(spec, service_name=args.service, hub=hub, _svc=svc,
                         timeout_ms=600000)
    t0 = time.time()
    summary, video = sess.render_avatar(
        pcm, avatar_id=args.avatar, fps=30, stride=args.stride,
        sample_rate=rate, n_channels=n_ch, sample_width=width,
    )
    elapsed = time.time() - t0
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("帧数 {} / {}x{} / 共 {} 字节 / RPC 耗时 {:.1f}s".format(
        len(video.frames), video.width, video.height,
        sum(len(f) for f in video.frames), elapsed))

    import cv2
    import numpy as np
    bad = 0
    for i, blob in enumerate(video.frames[:8]):
        arr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            bad += 1
            print("  帧 {} 解不开".format(i))
    print("抽查前 8 帧：{}".format("全部可解码" if not bad else "{} 帧解不开".format(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
