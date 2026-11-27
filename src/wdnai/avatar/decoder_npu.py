"""LiteAvatar decoder —— RK3588 内置 NPU (RKNN2) 的 ctypes 运行时封装。

模型
====

``avatars/<id>/net_decode.rknn`` —— 由 ``net_decode.pt`` 导出 ONNX 后经
rknn-toolkit2 量化（W8A8 + 混合量化）得到，**RKNN2 格式**，跑在 RK3588
自带 NPU（``librknnrt.so``）上。

推理链
======

::

    encoder 隐特征 [1,3,256²] [1,16,128²] [1,32,64²] [1,64,32²]
      + bs_proj(嘴型参数) -> [1,256]
      -> decoder -> 嘴部图像 [1,3,256,256]

输入的 5 个张量（顺序与 ONNX 一致）::

    input  float32 [1, 64,  32,  32]
    param  float32 [1, 256]
    skip   float32 [1, 32,  64,  64]
    skip2  float32 [1, 16, 128, 128]
    skip3  float32 [1,  3, 256, 256]

⚠️ 和 ``rknn2.py`` 一样，这里走的是 **RKNN2** 运行时（板端自带的
``/usr/include/rknn/rknn_api.h``），不是 ``wdnai._librknn``（RKNN3，
给板上的 RK182x 协处理卡用的）。
"""
from __future__ import annotations

import ctypes
import logging
import os
from ctypes import POINTER, c_float, c_uint64, c_void_p
from typing import Optional

import numpy as np

from .rknn2 import (
    RKNN_QUERY_INPUT_ATTR,
    RKNN_QUERY_IN_OUT_NUM,
    RKNN_QUERY_OUTPUT_ATTR,
    RKNN_TENSOR_FLOAT32,
    RKNN_TENSOR_NCHW,
    RKNN_TENSOR_NHWC,
    RKNN_TENSOR_UNDEFINED,
    Rknn2Error,
    _bind,
    _RknnInput,
    _RknnInputOutputNum,
    _RknnOutput,
    _RknnTensorAttr,
    find_librknnrt,
)

LOG = logging.getLogger("apps.digital_human.decoder_npu")

#: ONNX / RKNN 模型的输入顺序
DEC_INPUT_NAMES = ("input", "param", "skip", "skip2", "skip3")

#: RKNN2 张量类型
RKNN_TENSOR_FLOAT32 = 0
RKNN_TENSOR_FLOAT16 = 1
RKNN_TENSOR_INT8 = 2


class DecoderNPU:
    """decoder 在 RK3588 内置 NPU 上的运行时封装。

    用法::

        npu = DecoderNPU(avatar_dir / "net_decode.rknn")
        npu.load()
        mouth = npu.infer(s3, param, s2, s1, s0)   # -> [1,3,256,256]
        npu.release()
    """

    def __init__(self, model_path: str, lib_path: Optional[str] = None) -> None:
        self.model_path = os.path.abspath(model_path)
        self.lib_path = lib_path
        self._lib: Optional[ctypes.CDLL] = None
        self._ctx = c_uint64(0)
        self._model_bytes: Optional[ctypes.Array] = None
        self._in_attrs: list[_RknnTensorAttr] = []
        self._out_attrs: list[_RknnTensorAttr] = []
        self._src_bufs: list[Optional[np.ndarray]] = []
        self._inputs: list[_RknnInput] = []
        self._outputs: list[_RknnOutput] = []
        self._out_array: Optional[ctypes.Array] = None
        self._idx: dict = {}
        self._loaded = False

    # ------------------------------------------------------------------ #
    # 加载
    # ------------------------------------------------------------------ #
    def _load_library(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        # 运行时只用**系统包 rknn2-runtime** 那一份（模型目录里的拷贝已删）。
        # ``lib_path`` / ``WDNAI_AVATAR_RKN_LIB`` 是显式指定，不是兜底。
        extra = []
        if self.lib_path:
            extra.append(self.lib_path)
        env_lib = os.environ.get("WDNAI_AVATAR_RKN_LIB")
        if env_lib:
            extra.append(env_lib)
        path = find_librknnrt(extra)
        if path:
            try:
                self._lib = _bind(ctypes.CDLL(path))
                LOG.info("digital_human: decoder librknnrt 已加载 (%s)", path)
                return self._lib
            except OSError as exc:  # pragma: no cover - 环境相关
                raise Rknn2Error("加载 RKNN2 运行时失败 ({}): {}".format(path, exc))
        raise Rknn2Error(
            "找不到 RKNN2 运行时 librknnrt.so（板端应装有 rknn2-runtime 系统包，"
            "或用 WDNAI_AVATAR_RKN_LIB 指定路径）"
        )

    def load(self, flags: int = 0) -> None:
        """加载模型并查询输入输出规格。

        ``flags`` 传给 ``rknn_init`` —— ``RKNN_FLAG_COLLECT_PERF_MASK``
        (0x08) 会打开逐层性能采集（会拖慢推理，只在分析时用）。
        """
        if self._loaded:
            return
        lib = self._load_library()
        if not os.path.isfile(self.model_path):
            raise Rknn2Error("模型文件不存在: {}".format(self.model_path))

        path_bytes = self.model_path.encode("utf-8")
        self._model_bytes = ctypes.create_string_buffer(path_bytes, len(path_bytes) + 1)
        ret = lib.rknn_init(
            ctypes.byref(self._ctx), ctypes.cast(self._model_bytes, c_void_p),
            0, flags, None,
        )
        if ret != 0:
            raise Rknn2Error("rknn_init 失败: {}".format(ret))

        num = _RknnInputOutputNum()
        ret = lib.rknn_query(self._ctx.value, RKNN_QUERY_IN_OUT_NUM,
                             ctypes.byref(num), ctypes.sizeof(num))
        if ret != 0:
            raise Rknn2Error("rknn_query(IN_OUT_NUM) 失败: {}".format(ret))

        self._in_attrs = []
        self._idx = {}
        for i in range(num.n_input):
            attr = _RknnTensorAttr()
            attr.index = i
            ret = lib.rknn_query(self._ctx.value, RKNN_QUERY_INPUT_ATTR,
                                 ctypes.byref(attr), ctypes.sizeof(attr))
            if ret != 0:
                raise Rknn2Error("rknn_query(INPUT_ATTR {}) 失败: {}".format(i, ret))
            self._in_attrs.append(attr)
            name = attr.name.decode(errors="replace")
            self._idx[name] = i
        # ⚠️ **严格模式**：输入名必须跟 ONNX 导出一致。
        # 名字对不上就直接报错 —— 绝不按位置猜（猜错的话张量会错位，
        # 画面是花的，而模型本身"跑成功"了，更难查）。
        missing = [n for n in DEC_INPUT_NAMES if n not in self._idx]
        if missing:
            raise Rknn2Error(
                "decoder 模型输入名不符，缺少 {}；实际输入: {}".format(
                    ", ".join(missing), ", ".join(sorted(self._idx)) or "<空>"))
        if num.n_input != len(DEC_INPUT_NAMES):
            raise Rknn2Error(
                "decoder 模型输入数量不符: {} != {}".format(
                    num.n_input, len(DEC_INPUT_NAMES)))

        self._out_attrs = []
        for i in range(num.n_output):
            attr = _RknnTensorAttr()
            attr.index = i
            ret = lib.rknn_query(self._ctx.value, RKNN_QUERY_OUTPUT_ATTR,
                                 ctypes.byref(attr), ctypes.sizeof(attr))
            if ret != 0:
                raise Rknn2Error("rknn_query(OUTPUT_ATTR {}) 失败: {}".format(i, ret))
            self._out_attrs.append(attr)

        self._alloc_inputs()
        self._loaded = True
        LOG.info("digital_human: decoder 模型已加载 (%s)，%d 输入 / %d 输出",
                 os.path.basename(self.model_path), num.n_input, num.n_output)

    def _alloc_inputs(self) -> None:
        """按模型张量规格建立输入描述。

        缓冲**不预分配** —— 每次推理直接把调用方的数组接上（零拷贝），
        布局不符时临时转置一次。
        """
        lib = self._lib
        assert lib is not None
        self._src_bufs = [None] * len(self._in_attrs)
        self._inputs = []
        for i, attr in enumerate(self._in_attrs):
            inp = _RknnInput()
            inp.index = i
            inp.buf = None
            inp.size = 0
            inp.pass_through = 0
            inp.type = RKNN_TENSOR_FLOAT32
            fmt = attr.fmt
            if fmt not in (RKNN_TENSOR_NCHW, RKNN_TENSOR_NHWC):
                fmt = RKNN_TENSOR_NCHW
            inp.fmt = fmt
            self._inputs.append(inp)

        self._outputs = []
        for i in range(len(self._out_attrs)):
            out = _RknnOutput()
            out.want_float = 1
            out.is_prealloc = 0
            out.index = i
            self._outputs.append(out)
        # ⚠️ 必须持有**同一个**数组对象：``rknn_outputs_get`` 会把运行时分配
        # 出来的输出缓冲指针写回数组元素。
        self._out_array = (_RknnOutput * len(self._outputs))(*self._outputs)

    # ------------------------------------------------------------------ #
    # 推理
    # ------------------------------------------------------------------ #
    def _fill(self, name: str, data: np.ndarray, native: bool = False):
        """把一个输入张量接上。

        返回 numpy 数组：视图的内存被直接交给 ``rknn_inputs_set``，
        **不做拷贝** —— 运行时在 ``rknn_run`` 之前会自己取走数据。

        布局：RKNN 模型的 4D 输入是 **NHWC**。如果给的是 NCHW 就转置一次；
        如果已经是模型要的形状（原样），直接用，零拷贝。

        ``native=True`` 表示数据**已经是模型原生的量化格式**（int8 / fp16），
        这时不再做 float32 → int8 的转换 —— 运行时省一大笔每帧的开销。
        """
        idx = self._idx[name]
        attr = self._in_attrs[idx]
        dims = tuple(attr.dims[k] for k in range(attr.n_dims))
        dtype = np.float32
        if native:
            dtype = {RKNN_TENSOR_INT8: np.int8,
                     RKNN_TENSOR_FLOAT16: np.float16}.get(attr.type, np.float32)
        arr = np.ascontiguousarray(data, dtype=dtype)
        if arr.shape != dims and attr.n_dims == 4:
            # 给的是 NCHW，模型要 NHWC
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        if arr.shape != dims:
            raise ValueError("decoder 输入 {} 形状不符: {} != {}".format(
                name, tuple(arr.shape), dims))
        return arr

    def quantize(self, name: str, data: np.ndarray) -> np.ndarray:
        """把一个 float32 输入量化成模型原生的格式（int8 / fp16）。

        int8 用模型自己的 ``scale`` / ``zp``（跟运行时内部转换完全一致）：
        ``q = round(x / scale) + zp``。
        """
        idx = self._idx[name]
        attr = self._in_attrs[idx]
        x = np.asarray(data, dtype=np.float32)
        if attr.type == RKNN_TENSOR_INT8:
            scale = attr.scale
            zp = attr.zp
            if not scale:
                raise ValueError("decoder 输入 {} 没有量化 scale".format(name))
            q = np.round(x / scale) + zp
            return np.clip(q, -128, 127).astype(np.int8)
        if attr.type == RKNN_TENSOR_FLOAT16:
            return x.astype(np.float16)
        return x.astype(np.float32)

    def infer(self, tensors: dict, native: bool = False,
              native_names=None) -> np.ndarray:
        """跑一次解码。

        ``tensors`` 是 ``{"input":…, "param":…, "skip":…, "skip2":…, "skip3":…}``，
        float32，形状与 ONNX 一致（NCHW 或模型原生的 NHWC 都行）。
        ``native=True`` 表示这些张量**已经是**模型原生量化格式
        （用 ``quantize()`` 转好），运行时不再转换。
        ``native_names`` 可以只指定部分输入走 native 通道。

        返回 ``[1,3,H,W]`` 的 float32。
        """
        if not self._loaded:
            self.load()
        lib = self._lib
        assert lib is not None

        native_set = None
        if native_names is not None:
            native_set = set(native_names)
        elif native:
            native_set = set(DEC_INPUT_NAMES)

        for name in DEC_INPUT_NAMES:
            if name not in tensors:
                raise KeyError("decoder 缺少输入: {}".format(name))
            idx = self._idx[name]
            attr = self._in_attrs[idx]
            is_native = native_set is not None and name in native_set
            arr = self._fill(name, tensors[name], native=is_native)
            self._src_bufs[idx] = arr          # 保住引用，别被 GC
            inp = self._inputs[idx]
            inp.buf = ctypes.c_void_p(arr.ctypes.data)
            inp.size = arr.nbytes
            inp.fmt = attr.fmt if attr.fmt in (RKNN_TENSOR_NCHW, RKNN_TENSOR_NHWC) \
                else RKNN_TENSOR_NCHW
            if is_native:
                inp.type = attr.type
                inp.pass_through = 1
            else:
                inp.type = RKNN_TENSOR_FLOAT32
                inp.pass_through = 0

        ret = lib.rknn_inputs_set(
            self._ctx.value, len(self._inputs),
            (_RknnInput * len(self._inputs))(*self._inputs),
        )
        if ret != 0:
            raise Rknn2Error("rknn_inputs_set 失败: {}".format(ret))
        ret = lib.rknn_run(self._ctx.value, None)
        if ret != 0:
            raise Rknn2Error("rknn_run 失败: {}".format(ret))
        ret = lib.rknn_outputs_get(
            self._ctx.value, len(self._outputs), self._out_array, None,
        )
        if ret != 0:
            raise Rknn2Error("rknn_outputs_get 失败: {}".format(ret))
        try:
            attr = self._out_attrs[0]
            out = self._out_array[0]
            data = np.ctypeslib.as_array(
                ctypes.cast(out.buf, POINTER(c_float)), shape=(attr.n_elems,),
            )
            dims = [attr.dims[k] for k in range(attr.n_dims)]
            return np.array(data, dtype=np.float32).reshape(dims)
        finally:
            lib.rknn_outputs_release(
                self._ctx.value, len(self._outputs), self._out_array,
            )

    def release(self) -> None:
        """释放 NPU 上下文。"""
        if self._lib is not None and self._ctx.value:
            try:
                self._lib.rknn_destroy(self._ctx.value)
            except Exception:  # pragma: no cover - 清理路径
                LOG.debug("digital_human: decoder rknn_destroy 异常", exc_info=True)
        self._ctx = c_uint64(0)
        self._loaded = False
        self._src_bufs = []
        self._inputs = []
        self._outputs = []
        self._model_bytes = None
