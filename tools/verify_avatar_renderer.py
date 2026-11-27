#!/usr/bin/env python3
"""板端验证：新的 numpy 渲染器 vs 旧的 torch 引擎，**同一份 params** 逐像素比。

用法::

    python verify_avatar_renderer.py --avatar <形象目录> --params <params.npy> \
        --out /tmp/render_new

流程：

1. 用**新**的 ``wdnai.avatar.renderer``（零 torch）渲染 → ``--out`` 目录；
2. 打印帧数与耗时。

旧引擎那一路由 :mod:`scripts.verify_avatar_renderer` 的配套命令跑
（``engine/.venv/bin/python engine_main.py`` 的 ``render`` op），两边帧目录
再由 ``compare_render_dirs.py`` 比对。

⚠️ 这条脚本跑在 **webui 的 venv** 里（没有 torch）—— 这正是要验证的：
数字人渲染不再需要 PyTorch。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", required=True, help="形象素材目录")
    ap.add_argument("--params", required=True, help="嘴型参数 .npy（[T, 32]）")
    ap.add_argument("--out", required=True, help="输出帧目录")
    ap.add_argument("--size", type=int, default=384, help="渲染档位 256/384/512")
    args = ap.parse_args(argv)

    import numpy as np
    from wdnai.avatar.renderer import load_renderer

    avatar_dir = Path(args.avatar).resolve()
    params = np.load(args.params).astype(np.float32)
    out_dir = Path(args.out)

    t0 = time.time()
    renderer = load_renderer(avatar_dir, size=args.size)
    t_load = time.time() - t0

    t1 = time.time()
    count = renderer.render(params, out_dir)
    t_render = time.time() - t1

    print("新渲染器（numpy，零 torch）: {} 帧, 加载 {:.1f}s, 渲染 {:.1f}s, decoder={}".format(
        count, t_load, t_render, renderer.decoder_backend))
    return 0


if __name__ == "__main__":
    sys.exit(main())
