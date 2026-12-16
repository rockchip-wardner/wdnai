"""Backend factory: build the right Backend from a ModelSpec."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Type, Union

from ..model import ModelSpec
from ._common import resolve_device_id
from .avatar import AvatarBackend
from .depth_anything import DepthAnythingBackend
from .embedding import EmbeddingBackend
from .image import ImageBackend
from .locate_anything import LocateAnythingBackend
from .text import TextBackend
from .tts import TTSBackend
from .vlm import VLMBackend

_REGISTRY: Dict[str, Type] = {
    "llm": TextBackend,
    "vlm": VLMBackend,
    "tts": TTSBackend,
    "embedding": EmbeddingBackend,
    "grounding": LocateAnythingBackend,
    "depth": DepthAnythingBackend,
    # 决策模型（Intern-Decision）。``backends/intern_decision.py`` import
    # librknn3 —— 与 asr / omni 一样在 factory 里按需 import，避免在
    # 非 RK 机器上 import wdnai 就 segfault。
    # 文生图（Qwen-Image-2.1）。``backends/image.py`` 不 import librknn3 ——
    # 它驱动 C++ 运行时子进程，因此在非 RK 机器上 import 也是安全的。
    "image": ImageBackend,
    # 数字人（LiteAvatar）。``backends/avatar.py`` import librknn2（RKNN2 的
    # ctypes 封装）—— 与 asr / omni 一样在 factory 里按需 import，避免在
    # 非 RK 机器上 import wdnai 就 segfault。
    "avatar": AvatarBackend,
}


def build_backend(
    spec: ModelSpec,
    *,
    npu: Optional[int] = None,
    device_id: Optional[Union[bytes, str]] = None,
    npu_indices: Optional[Sequence[int]] = None,
):
    """Pick the backend implementation based on ``spec.kind``.

    ``"asr"`` is loaded on demand — :mod:`wdnai.backends.asr` imports
    :mod:`wdnai._librknn` (which loads librknn3) at module load time,
    which segfaults on non-RK hosts.

    ``npu`` and ``device_id`` are NPU-selection hints forwarded to the
    backend constructor. They are mutually exclusive at the
    :class:`LLMSession` level; this factory just passes them through.
    Actual resolution against ``RKNN3Lite().get_devices_id()`` happens
    inside each backend's ``__init__`` — keeping the librknn3 native
    driver init lazy and out of the way of any co-resident ``wdnav``
    process.
    """
    if spec.kind == "asr":
        from .asr import ASRBackend  # type: ignore  # noqa: WPS433
        return ASRBackend(spec, npu=npu, device_id=device_id)
    if spec.kind == "omni":
        from .omni import OmniBackend  # type: ignore  # noqa: WPS433
        return OmniBackend(spec, npu=npu, device_id=device_id)
    if spec.kind == "decision":
        from .intern_decision import (  # type: ignore  # noqa: WPS433
            InternDecisionBackend,
        )
        return InternDecisionBackend(spec, npu=npu, device_id=device_id)
    if spec.kind == "vlm_multicard":
        from .vlm_multicard import (  # type: ignore  # noqa: WPS433
            MultiCardVLMBackend,
        )
        return MultiCardVLMBackend(
            spec, npu_indices=npu_indices,
            npu=npu, device_id=device_id,
        )
    if spec.kind == "higgs_tts":
        from .higgs_tts import HiggsTTSBackend  # type: ignore  # noqa: WPS433
        return HiggsTTSBackend(spec, npu=npu, device_id=device_id)
    cls = _REGISTRY.get(spec.kind)
    if cls is None:
        raise ValueError(
            f"Unknown kind: {spec.kind!r} (expected 'llm' / 'vlm' / 'tts' / 'omni' / "
            f"'asr' / 'embedding' / 'grounding' / 'depth' / 'image' / 'avatar' / 'higgs_tts')"
        )
    return cls(spec, npu=npu, device_id=device_id)


__all__ = [
    "TextBackend", "VLMBackend", "MultiCardVLMBackend",
    "TTSBackend", "EmbeddingBackend", "LocateAnythingBackend",
    "OmniBackend", "ASRBackend", "DepthAnythingBackend", "ImageBackend",
    "AvatarBackend",
    "build_backend", "resolve_device_id",
]
