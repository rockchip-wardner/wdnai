#!/usr/bin/env python3
"""验证 numpy 版参考帧编码器 / AdaIN 投影与 TorchScript 原版**数值等价**。

这是「数字人去 torch 化」的关键一步 —— 板端运行时不再装 torch，所以
numpy 实现必须**逐层**对得上原版。

在**有 torch 的构建机**上跑（本项目的惯例：119，不是部署板）::

    python verify_avatar_numpy_equiv.py --avatar <形象目录> [--n 20]

脚本会：

1. 用 ``tools/export_avatar_weights.py`` 的逻辑导出 ``.npz``（临时目录）；
2. 对参考帧逐张跑 torch 原版与 numpy 新版，比较 4 级金字塔；
3. 对随机 + 真实嘴型参数比较 ``bs_proj`` 输出。

退出码 0 = 通过（阈值见 ``MAX_ABS`` / ``MIN_COS``）。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np

_HERE = Path(__file__).resolve().parent
_AVATAR_PKG = _HERE.parent / "src" / "wdnai" / "avatar"

#: 逐元素最大绝对差上限。float32 卷积的累加顺序与 PyTorch 不同，误差在
#: 舍入量级；1e-3 对 float32 来说已经很宽松了（特征幅值 ~1）。
MAX_ABS = 1e-3

#: 各层余弦相似度下限。
MIN_COS = 0.99999


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 {}".format(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    den = (np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0.0:
        return 1.0
    return float(np.dot(a, b) / den)


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", required=True, help="形象目录（含 net_encode.pt / net_decode.pt / ref_frames_bg/）")
    ap.add_argument("--n", type=int, default=20, help="取前 N 张参考帧（0 = 全部）")
    ap.add_argument("--size", type=int, default=384, help="decoder 档位（256 / 384 / 512）")
    args = ap.parse_args(argv)

    import cv2  # noqa: PLC0415
    import torch  # noqa: PLC0415

    avatar_dir = Path(args.avatar).resolve()
    encoder_mod = _load_module("_avatar_encoder", _AVATAR_PKG / "encoder.py")
    bsproj_mod = _load_module("_avatar_bsproj", _AVATAR_PKG / "bs_proj.py")
    RefFrameEncoder = encoder_mod.RefFrameEncoder
    BsProj = bsproj_mod.BsProj

    # ---- 1) 导出 .npz 到临时目录 -------------------------------------- #
    export_mod = _load_module("_export_avatar", _HERE / "export_avatar_weights.py")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        enc_npz = td_path / "net_encode.npz"
        bs_npz = td_path / "bs_proj.npz"
        enc_t = torch.jit.load(str(avatar_dir / "net_encode.pt")).eval()
        export_mod.export_encoder(enc_t, enc_npz)
        dec_t = torch.jit.load(str(avatar_dir / "net_decode.pt")).eval()
        export_mod.export_bs_proj(dec_t, bs_npz)

        enc_np = RefFrameEncoder.from_npz(enc_npz)
        bs_np = BsProj.from_npz(bs_npz)

        # ---- 2) 参考帧逐张比对 ----------------------------------------- #
        ref_dir = avatar_dir / "ref_frames_bg"
        if not ref_dir.is_dir():
            ref_dir = avatar_dir / "ref_frames"
        files = sorted(ref_dir.glob("ref_*.jpg"))
        if not files:
            print("找不到参考帧：{}".format(ref_dir), file=sys.stderr)
            return 2
        if args.n > 0:
            files = files[:args.n]

        print("\n=== 参考帧编码器（{} 张，{} 档） ===".format(len(files), args.size))
        worst_abs = 0.0
        worst_cos = 1.0
        level_stats = [[0.0, 1.0] for _ in range(4)]
        for path in files:
            img = cv2.cvtColor(cv2.imread(str(path))[:, :, 0:3], cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_LINEAR)

            x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
            x = (x - 0.5) / 0.5
            with torch.no_grad():
                lat_t = enc_t(x.unsqueeze(0).float())
            lat_t = [t.permute(0, 2, 3, 1).contiguous().numpy() for t in lat_t]

            lat_n = enc_np.encode(img)

            for li, (a, b) in enumerate(zip(lat_t, lat_n)):
                d = float(np.abs(a - b).max())
                c = _cos(a, b)
                level_stats[li][0] = max(level_stats[li][0], d)
                level_stats[li][1] = min(level_stats[li][1], c)
                worst_abs = max(worst_abs, d)
                worst_cos = min(worst_cos, c)

        names = ("input", "block0", "block1", "block2")
        for li, (mx, cs) in enumerate(level_stats):
            print("  L{} {:<7} 最大绝对差 {:.3e}   余弦 {:.8f}".format(li, names[li], mx, cs))

        # ---- 3) bs_proj 比对 -------------------------------------------- #
        print("\n=== bs_proj ===")
        bs_worst_abs = 0.0
        bs_worst_cos = 1.0
        rng = np.random.RandomState(1234)
        vectors = [rng.randn(1, 32).astype(np.float32) for _ in range(64)]
        vectors.append(np.zeros((1, 32), dtype=np.float32))
        vectors.append(np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(1, 32))
        for v in vectors:
            with torch.no_grad():
                a = dec_t.bs_proj(torch.from_numpy(v).float()).numpy()
            b = bs_np(v)
            bs_worst_abs = max(bs_worst_abs, float(np.abs(a - b).max()))
            bs_worst_cos = min(bs_worst_cos, _cos(a, b))
        print("  {} 组输入   最大绝对差 {:.3e}   余弦 {:.8f}".format(
            len(vectors), bs_worst_abs, bs_worst_cos))

    # ---- 4) 判定 -------------------------------------------------------- #
    print("\n=== 判定 ===")
    ok = True
    if worst_abs > MAX_ABS:
        print("  ✗ 编码器最大绝对差 {:.3e} > {:.0e}".format(worst_abs, MAX_ABS))
        ok = False
    if worst_cos < MIN_COS:
        print("  ✗ 编码器余弦 {:.8f} < {:.5f}".format(worst_cos, MIN_COS))
        ok = False
    if bs_worst_abs > MAX_ABS:
        print("  ✗ bs_proj 最大绝对差 {:.3e} > {:.0e}".format(bs_worst_abs, MAX_ABS))
        ok = False
    if bs_worst_cos < MIN_COS:
        print("  ✗ bs_proj 余弦 {:.8f} < {:.5f}".format(bs_worst_cos, MIN_COS))
        ok = False
    if ok:
        print("  ✓ 通过（编码器 {:.3e} / {:.8f}，bs_proj {:.3e} / {:.8f}）".format(
            worst_abs, worst_cos, bs_worst_abs, bs_worst_cos))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
