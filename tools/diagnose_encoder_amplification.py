#!/usr/bin/env python3
"""诊断：numpy 编码器的 1e-5 扰动，被 w8a8 量化的 decoder 放大成多少？

在**引擎 venv**（同时有 torch 和 numpy）里跑：

1. 同一张参考帧，torch 版 encoder 与 numpy 版 encoder 各跑一遍 → latent 差；
2. torch 版 bs_proj 与 numpy 版各跑一遍 → 256 维调制信号差；
3. 把两组 latent 分别喂**同一个** decoder（板端 NPU）→ 解码图差。

第 3 步的结论决定「numpy 编码器能否直接替换 TorchScript」：
如果 1e-5 的输入扰动被量化 decoder 放大成肉眼可见的差异，那就说明
**编码器的输出必须与原版逐位一致**（或者两边都改用同一个实现）。

用法::

    python diagnose_encoder_amplification.py --avatar <形象目录> --size 384
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 {}".format(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--wdnai-src", default=None,
                    help="wdnai 源码目录（含 src/wdnai/avatar/）")
    args = ap.parse_args(argv)

    import cv2
    import numpy as np
    import torch

    avatar_dir = Path(args.avatar).resolve()
    src = Path(args.wdnai_src) if args.wdnai_src else (
        Path("/home/rockchip/.wardner/wdnwebui/.venv/src/wdnai/src/wdnai/avatar"))
    enc_mod = _load_module("_np_encoder", src / "encoder.py")
    bs_mod = _load_module("_np_bsproj", src / "bs_proj.py")

    # ---- numpy 权重（从 .npz） ---- #
    npz_dir = Path("/tmp/avatar_diag_npz")
    npz_dir.mkdir(parents=True, exist_ok=True)
    enc_npz = npz_dir / "net_encode.npz"
    bs_npz = npz_dir / "bs_proj.npz"
    if not enc_npz.is_file():
        export_mod = _load_module(
            "_export_avatar",
            src.parent.parent.parent / "tools" / "export_avatar_weights.py")
        enc_t = torch.jit.load(str(avatar_dir / "net_encode.pt")).eval()
        export_mod.export_encoder(enc_t, enc_npz)
        dec_t = torch.jit.load(str(avatar_dir / "net_decode.pt")).eval()
        export_mod.export_bs_proj(dec_t, bs_npz)

    enc_np = enc_mod.RefFrameEncoder.from_npz(enc_npz)
    bs_np = bs_mod.BsProj.from_npz(bs_npz)

    # ---- 1) encoder 差 ---- #
    enc_t = torch.jit.load(str(avatar_dir / "net_encode.pt")).eval()
    ref_dir = avatar_dir / "ref_frames_bg"
    if not ref_dir.is_dir():
        ref_dir = avatar_dir / "ref_frames"
    path = sorted(ref_dir.glob("ref_*.jpg"))[0]
    img = cv2.cvtColor(cv2.imread(str(path))[:, :, 0:3], cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_LINEAR)

    x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
    x = (x - 0.5) / 0.5
    with torch.no_grad():
        lat_t = enc_t(x.unsqueeze(0).float())
    lat_t = [t.permute(0, 2, 3, 1).contiguous().numpy() for t in lat_t]
    lat_n = enc_np.encode(img)

    print("=== 1) encoder 输出差 ===")
    for li, (a, b) in enumerate(zip(lat_t, lat_n)):
        d = np.abs(a - b)
        print("  L{}: 最大 {:.3e}  均值 {:.3e}  幅值 {:.3f}".format(
            li, d.max(), d.mean(), np.abs(a).max()))

    # ---- 2) bs_proj 差 ---- #
    dec_t = torch.jit.load(str(avatar_dir / "net_decode.pt")).eval()
    rng = np.random.RandomState(7)
    c = rng.randn(1, 32).astype(np.float32) * 0.2
    with torch.no_grad():
        p_t = dec_t.bs_proj(torch.from_numpy(c).float()).numpy()
    p_n = bs_np(c)
    print("\n=== 2) bs_proj 输出差 ===")
    d = np.abs(p_t - p_n)
    print("  最大 {:.3e}  均值 {:.3e}  幅值 {:.3f}".format(
        d.max(), d.mean(), np.abs(p_t).max()))

    # ---- 3) 同一 decoder 吃两组 latent ---- #
    print("\n=== 3) decoder 放大（板端 NPU） ===")
    sys.path.insert(0, "/home/rockchip/.wardner/wdnwebui/app/apps/digital_human")
    from decoder_npu import DecoderNPU  # noqa: E402

    name = ("net_decode.rknn" if args.size == 256
            else "net_decode_{}.rknn".format(args.size))
    dec = DecoderNPU(str(avatar_dir / name))
    dec.load()
    try:
        out_t = dec.infer({"input": lat_t[3], "param": p_t,
                           "skip": lat_t[2], "skip2": lat_t[1], "skip3": lat_t[0]})
        out_n = dec.infer({"input": lat_n[3], "param": p_n,
                           "skip": lat_n[2], "skip2": lat_n[1], "skip3": lat_n[0]})
        a = np.asarray(out_t, dtype=np.float32)
        b = np.asarray(out_n, dtype=np.float32)
        d = np.abs(a - b)
        print("  解码图 最大差 {:.6f}  均值 {:.6f}  幅值 {:.4f}".format(
            d.max(), d.mean(), np.abs(a).max()))
        # 换算成 8 位灰阶（渲染时 *255）
        print("  换算成 8 位：最大 {} 级".format(int(d.max() * 255)))
    finally:
        dec.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
