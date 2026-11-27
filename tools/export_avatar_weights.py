#!/usr/bin/env python3
"""从形象素材的 TorchScript 里导出数字人运行时需要的 ``.npz`` 权重。

背景
====

数字人渲染原本需要一整套 PyTorch，只为了两个网络：

* ``net_encode.pt`` —— 参考帧编码器（46 KB 小卷积网）
* ``net_decode.pt`` 里的 ``bs_proj`` —— AdaIN 调制投影（两层全连接）

两者都已被改写成 numpy / OpenCV 等价实现（``wdnai.avatar.encoder`` /
``wdnai.avatar.bs_proj``），本脚本把它们的权重从 TorchScript 里导出成
``.npz``，随形象素材一起分发 —— **板端运行时不再需要 torch**。

用法
====

在**有 torch 的构建机**上（本项目的惯例：119，不是部署板）::

    python export_avatar_weights.py <形象目录> [<形象目录> ...]
    python export_avatar_weights.py --all /datasets/tmp_decoder/avpack

每个形象目录会得到两个文件：

* ``net_encode.npz`` —— 参考帧编码器权重
* ``bs_proj.npz`` —— AdaIN 调制投影权重

权重键名
========

``net_encode.npz``（每个块 3 组键）::

    b{0,1,2}_dw_w   (Co, 1, 3, 3)   深度卷积核
    b{0,1,2}_dw_b   (Co,)           深度卷积 bias
    b{0,1,2}_pw_w   (Co2, Co, 1, 1) 逐点卷积核（无 bias）
    b{0,1,2}_bn_g   (Co2,)          BatchNorm gamma
    b{0,1,2}_bn_b   (Co2,)          BatchNorm beta
    b{0,1,2}_bn_m   (Co2,)          BatchNorm running_mean
    b{0,1,2}_bn_v   (Co2,)          BatchNorm running_var

``bs_proj.npz``::

    w0  (256, 32)   Linear(32 → 256)
    b0  (256,)
    w2  (256, 256)  Linear(256 → 256)
    b2  (256,)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

#: 三个下采样块的通道数（由权重形状推出，这里只做一致性断言）。
BLOCK_CHANNELS = (3, 16, 32, 64)


def _to_numpy(tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.float32))


def export_encoder(enc_mod, out_path: Path) -> None:
    """导出参考帧编码器权重。"""
    weights: Dict[str, np.ndarray] = {}
    for idx in range(3):
        blk = getattr(enc_mod.encoder.down_blocks, str(idx))
        dw = blk.dw_dbb.dbb_reparam
        pw = blk.pw
        norm = blk.norm

        weights["b{}_dw_w".format(idx)] = _to_numpy(dw.weight)
        weights["b{}_dw_b".format(idx)] = _to_numpy(dw.bias)
        weights["b{}_pw_w".format(idx)] = _to_numpy(pw.weight)
        weights["b{}_bn_g".format(idx)] = _to_numpy(norm.weight)
        weights["b{}_bn_b".format(idx)] = _to_numpy(norm.bias)
        weights["b{}_bn_m".format(idx)] = _to_numpy(norm.running_mean)
        weights["b{}_bn_v".format(idx)] = _to_numpy(norm.running_var)

        # 一致性断言：形状不能漂。
        # 深度卷积核是 (Co, 1, 3, 3) —— Co 是分组数（= 该块的通道数）；
        # 逐点卷积核是 (Co2, Co, 1, 1)。
        dw_shape = weights["b{}_dw_w".format(idx)].shape
        pw_shape = weights["b{}_pw_w".format(idx)].shape
        assert dw_shape[0] == BLOCK_CHANNELS[idx], (
            "block{} 的深度卷积分组数应为 {}，实际 {}".format(
                idx, BLOCK_CHANNELS[idx], dw_shape))
        assert pw_shape[0] == BLOCK_CHANNELS[idx + 1], (
            "block{} 的逐点卷积输出通道应为 {}，实际 {}".format(
                idx, BLOCK_CHANNELS[idx + 1], pw_shape[0]))
        assert pw_shape[1] == BLOCK_CHANNELS[idx], (
            "block{} 的逐点卷积输入通道应为 {}，实际 {}".format(
                idx, BLOCK_CHANNELS[idx], pw_shape[1]))

    np.savez(str(out_path), **weights)
    print("  -> {}  ({} 个张量, {:.1f} KB)".format(
        out_path.name, len(weights), out_path.stat().st_size / 1024.0))


def export_bs_proj(dec_mod, out_path: Path) -> None:
    """导出 AdaIN 调制投影权重。"""
    bp = dec_mod.bs_proj
    # TorchScript 里这三个子模块的名字就是 "0" / "1" / "2"（原始网络的
    # Sequential 索引名）—— 不是 "_0" / "_1" / "_2"。
    lin0 = getattr(bp, "0")   # Linear(32 → 256)
    lin2 = getattr(bp, "2")   # Linear(256 → 256)
    weights = {
        "w0": _to_numpy(lin0.weight),
        "b0": _to_numpy(lin0.bias),
        "w2": _to_numpy(lin2.weight),
        "b2": _to_numpy(lin2.bias),
    }
    assert weights["w0"].shape == (256, 32), weights["w0"].shape
    assert weights["w2"].shape == (256, 256), weights["w2"].shape
    np.savez(str(out_path), **weights)
    print("  -> {}  ({} 个张量, {:.1f} KB)".format(
        out_path.name, len(weights), out_path.stat().st_size / 1024.0))


def export_avatar(avatar_dir: Path) -> bool:
    """导出一个形象的权重。返回 True = 成功。"""
    import torch  # noqa: PLC0415

    enc_pt = avatar_dir / "net_encode.pt"
    dec_pt = avatar_dir / "net_decode.pt"
    for p in (enc_pt, dec_pt):
        if not p.is_file():
            print("  !! 缺少 {} —— 跳过".format(p.name), file=sys.stderr)
            return False

    print("{}:".format(avatar_dir.name))
    enc = torch.jit.load(str(enc_pt)).eval()
    export_encoder(enc, avatar_dir / "net_encode.npz")

    dec = torch.jit.load(str(dec_pt)).eval()
    export_bs_proj(dec, avatar_dir / "bs_proj.npz")
    return True


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="*", help="形象目录（每个目录含 net_encode.pt）")
    ap.add_argument("--all", metavar="ROOT",
                    help="批量处理 ROOT 下的所有子目录")
    args = ap.parse_args(argv)

    targets: List[Path] = [Path(d) for d in args.dirs]
    if args.all:
        root = Path(args.all)
        targets += sorted(p for p in root.iterdir() if p.is_dir())

    if not targets:
        ap.error("至少给一个形象目录，或用 --all 指定根目录")

    ok = 0
    fail = 0
    for d in targets:
        if export_avatar(d):
            ok += 1
        else:
            fail += 1
    print("\n完成：{} 个成功，{} 个失败".format(ok, fail))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
