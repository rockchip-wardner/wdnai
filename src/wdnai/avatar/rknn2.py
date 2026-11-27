"""LiteAvatar 嘴型参数模型 —— RKNN2 (RK3588 内置 NPU) 的 ctypes 运行时封装。

模型
====

``model_1_w8a8_ah0.9999.rknn`` —— 由 ``model_1.onnx`` 经 rknn-toolkit2
W8A8 + 自动混合量化而来，**RKNN2 格式**，只能跑在 RK3588 自带 NPU
（``librknnrt.so`` + rknpu 驱动）上。

⚠️ **不要用 ``wdnai._librknn``（RKNN3 / librknn3_api.so）加载它** ——
那套运行时是给板上的 RK182x 协处理卡用的，加载 RKNN2 模型会直接报
``Invalid model magic in file``。本模块走的是另一条路：板端自带
``/usr/include/rknn/rknn_api.h`` 对应的 **RKNN2** 运行时。

推理链
======

::

    音频 → Paraformer 特征 [1,30,50,512] → 本模块 → 嘴型参数 [1,30,32]

``input_au`` 必须先做**逐切片归一化**（每个 ``[t][l]`` 切片在 512 维上
减均值除标准差），与 ONNX 图内部的 ``Gather→ReduceMean→Sub→Div`` 完全一致
（图里本来就在做同样的事，所以外部先做是幂等的）。归一化后特征幅值在
±4 以内，int8 量化才吃得下 —— 直接喂原始特征（动态范围 ±5e5）会把主体
信号压成 0。

本模块的输入输出语义与 119 上那份 C 参考实现
(``rknn/deploy/lite_avatar_rknn.c``) **逐行对齐**：同样的归一化、同样的
NHWC 转置、同样的 ``input_ph=0 / input_sp=2 / w=1.0`` 占位。
"""
from __future__ import annotations

import ctypes
import logging
import os
from ctypes import (
    POINTER,
    Structure,
    c_char,
    c_float,
    c_int,
    c_int8,
    c_int32,
    c_int64,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from typing import Optional

import numpy as np

LOG = logging.getLogger("apps.digital_human.rknn2")

# ---- 模型规格常量（与 C 参考实现一致） ------------------------------------ #
LA_FRAMES = 30      # 一次推理覆盖 30 帧（30fps 下即 1 秒）
LA_LFR = 50         # LFR 维度
LA_FEAT = 512       # 特征维度
LA_PARAM = 32       # 嘴型参数维度
LA_PH_DIM = 2       # 音素维度
LA_NORM_EPS = 1e-5  # 归一化 eps，与 ONNX 图内一致

# ---- RKNN2 API 常量 -------------------------------------------------------- #
RKNN_QUERY_IN_OUT_NUM = 0
RKNN_QUERY_INPUT_ATTR = 1
RKNN_QUERY_OUTPUT_ATTR = 2
RKNN_QUERY_SDK_VERSION = 5

RKNN_TENSOR_FLOAT32 = 0
RKNN_TENSOR_FLOAT16 = 1
RKNN_TENSOR_INT64 = 8      # 注意：枚举里 INT4=10 / BF16=11，写错会让运行时
                            # 走 INT4→INT64 的 normalize 分支并失败。

RKNN_TENSOR_NCHW = 0
RKNN_TENSOR_NHWC = 1
RKNN_TENSOR_UNDEFINED = 3

_MAX_DIMS = 16
_MAX_NAME_LEN = 256

#: 系统自带的 RKNN2 运行时（Debian 包 ``rknn2-runtime``）。
#:
#: ⚠️ **不要在模型目录里再放一份 ``librknnrt.so`` 拷贝** —— 板端已经装了
#: ``rknn2-runtime 2.5.0-1``，里面的 ``librknnrt.so.2.5.0`` 跟模型目录那份
#: SHA256 完全一样，纯属重复占用（每个 7.9 MB）。
_SYSTEM_RKNRT_PATHS = (
    "/usr/lib/aarch64-linux-gnu/librknnrt.so",
    "/usr/lib/librknnrt.so",
    "/usr/local/lib/librknnrt.so",
)


def find_librknnrt(extra=()) -> Optional[str]:
    """找到 RKNN2 运行时 ``librknnrt.so`` 的绝对路径。

    找的是**系统包** ``rknn2-runtime`` 里的那份（模型目录里的拷贝已删）。
    ``extra`` 是显式指定的候选路径。找不到返回 ``None``。
    """
    import ctypes.util   # noqa: PLC0415

    cands = list(extra)
    cands.extend(_SYSTEM_RKNRT_PATHS)
    found = ctypes.util.find_library("rknnrt")
    if found:
        if os.path.isabs(found):
            cands.append(found)
        else:
            for base in ("/usr/lib/aarch64-linux-gnu", "/usr/lib", "/usr/local/lib"):
                p = os.path.join(base, found)
                if os.path.isfile(p):
                    cands.append(p)
                    break
    for cand in cands:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


class _RknnTensorAttr(Structure):
    """``rknn_tensor_attr``（RKNN2）—— 与 ``/usr/include/rknn/rknn_api.h`` 一致。"""

    _fields_ = [
        ("index", c_uint32),
        ("n_dims", c_uint32),
        ("dims", c_uint32 * _MAX_DIMS),
        ("name", c_char * _MAX_NAME_LEN),
        ("n_elems", c_uint32),
        ("size", c_uint32),
        ("fmt", c_int),
        ("type", c_int),
        ("qnt_type", c_int),
        ("fl", c_int8),
        ("zp", c_int32),
        ("scale", c_float),
        ("w_stride", c_uint32),
        ("size_with_stride", c_uint32),
        ("pass_through", c_uint8),
        ("h_stride", c_uint32),
    ]


class _RknnInput(Structure):
    _fields_ = [
        ("index", c_uint32),
        ("buf", c_void_p),
        ("size", c_uint32),
        ("pass_through", c_uint8),
        ("type", c_int),
        ("fmt", c_int),
    ]


class _RknnOutput(Structure):
    _fields_ = [
        ("want_float", c_uint8),
        ("is_prealloc", c_uint8),
        ("index", c_uint32),
        ("buf", c_void_p),
        ("size", c_uint32),
    ]


class _RknnInputOutputNum(Structure):
    _fields_ = [("n_input", c_uint32), ("n_output", c_uint32)]


class _RknnSdkVersion(Structure):
    _fields_ = [("api_version", c_char * _MAX_NAME_LEN),
                ("drv_version", c_char * _MAX_NAME_LEN)]


class Rknn2Error(RuntimeError):
    """RKNN2 运行时调用失败。"""


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    """绑定 RKNN2 原型（``rknn_query`` 的 size 是**按值**传参，不是指针）。"""
    lib.rknn_init.argtypes = [POINTER(c_uint64), c_void_p, c_uint32, c_uint32, c_void_p]
    lib.rknn_init.restype = c_int
    lib.rknn_destroy.argtypes = [c_uint64]
    lib.rknn_destroy.restype = c_int
    lib.rknn_query.argtypes = [c_uint64, c_int, c_void_p, c_uint32]
    lib.rknn_query.restype = c_int
    lib.rknn_inputs_set.argtypes = [c_uint64, c_uint32, POINTER(_RknnInput)]
    lib.rknn_inputs_set.restype = c_int
    lib.rknn_run.argtypes = [c_uint64, c_void_p]
    lib.rknn_run.restype = c_int
    lib.rknn_outputs_get.argtypes = [c_uint64, c_uint32, POINTER(_RknnOutput), c_void_p]
    lib.rknn_outputs_get.restype = c_int
    lib.rknn_outputs_release.argtypes = [c_uint64, c_uint32, POINTER(_RknnOutput)]
    lib.rknn_outputs_release.restype = c_int
    lib.rknn_set_core_mask.argtypes = [c_uint64, c_int]
    lib.rknn_set_core_mask.restype = c_int
    return lib


def normalize_au(au: np.ndarray) -> np.ndarray:
    """逐切片归一化：每个 ``[t][l]`` 切片在最后一维（512）上标准化。

    ``out = (x - mean) / sqrt(var + 1e-5)`` —— 与 ONNX 图内部完全一致，
    因此**幂等**（先归一化再送进模型，输出与喂原始特征一致）。
    """
    x = np.asarray(au, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + LA_NORM_EPS)).astype(np.float32)


class LiteAvatarNPU:
    """LiteAvatar 嘴型参数模型在 RK3588 内置 NPU 上的运行时封装。

    用法::

        npu = LiteAvatarNPU(model_path)
        npu.load()
        mouth = npu.infer(au_raw)      # au_raw: [30,50,512] float32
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
        self._in_bufs: list[np.ndarray] = []
        self._inputs: list[_RknnInput] = []
        self._outputs: list[_RknnOutput] = []
        self._out_array: Optional[ctypes.Array] = None
        self._idx_au = -1
        self._idx_ph = -1
        self._idx_sp = -1
        self._idx_w = -1
        self._loaded = False
        self.api_version = ""
        self.drv_version = ""

    # ------------------------------------------------------------------ #
    # 加载
    # ------------------------------------------------------------------ #
    def _load_library(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        # 运行时只用**系统包 rknn2-runtime** 那一份（模型目录里的拷贝已删）。
        candidates = []
        if self.lib_path:
            candidates.append(self.lib_path)
        candidates.extend(_SYSTEM_RKNRT_PATHS)
        last: Optional[Exception] = None
        for cand in candidates:
            if not cand or not os.path.isfile(cand):
                continue
            try:
                self._lib = _bind(ctypes.CDLL(cand))
                LOG.info("digital_human: librknnrt 已加载 (%s)", cand)
                return self._lib
            except OSError as exc:  # pragma: no cover - 环境相关
                last = exc
        raise Rknn2Error(
            "找不到 RKNN2 运行时 librknnrt.so（试过: {}）: {}".format(
                ", ".join(c or "<空>" for c in candidates), last)
        )

    def load(self) -> None:
        """加载模型并查询输入输出规格。"""
        if self._loaded:
            return
        lib = self._load_library()
        if not os.path.isfile(self.model_path):
            raise Rknn2Error("模型文件不存在: {}".format(self.model_path))

        # rknn_init 接受模型**路径**指针（size=0 时运行时自己读文件）——
        # 与 119 的 C 参考实现一致，省得把 92 MB 塞进进程内存。
        # ⚠️ 缓冲区**必须带 NUL 终止符**：C 侧按 C 字符串读路径，
        # 没有终止符就会越界读（表现为 "failed to read model file"，
        # 而且是否触发取决于堆上的下一个字节是不是 0 —— 很难查）。
        path_bytes = self.model_path.encode("utf-8")
        self._model_bytes = ctypes.create_string_buffer(path_bytes, len(path_bytes) + 1)
        ret = lib.rknn_init(
            ctypes.byref(self._ctx),
            ctypes.cast(self._model_bytes, c_void_p),
            0, 0, None,
        )
        if ret != 0:
            raise Rknn2Error("rknn_init 失败: {}".format(ret))

        ver = _RknnSdkVersion()
        lib.rknn_query(self._ctx.value, RKNN_QUERY_SDK_VERSION,
                       ctypes.byref(ver), ctypes.sizeof(ver))
        self.api_version = ver.api_version.decode(errors="replace")
        self.drv_version = ver.drv_version.decode(errors="replace")
        LOG.info("digital_human: 模型已加载 (api=%s driver=%s)",
                 self.api_version, self.drv_version)

        num = _RknnInputOutputNum()
        ret = lib.rknn_query(self._ctx.value, RKNN_QUERY_IN_OUT_NUM,
                             ctypes.byref(num), ctypes.sizeof(num))
        if ret != 0:
            raise Rknn2Error("rknn_query(IN_OUT_NUM) 失败: {}".format(ret))

        self._in_attrs = []
        for i in range(num.n_input):
            attr = _RknnTensorAttr()
            attr.index = i
            ret = lib.rknn_query(self._ctx.value, RKNN_QUERY_INPUT_ATTR,
                                 ctypes.byref(attr), ctypes.sizeof(attr))
            if ret != 0:
                raise Rknn2Error("rknn_query(INPUT_ATTR {}) 失败: {}".format(i, ret))
            self._in_attrs.append(attr)
            name = attr.name.decode(errors="replace")
            if name == "input_au":
                self._idx_au = i
            elif name == "input_ph":
                self._idx_ph = i
            elif name == "input_sp":
                self._idx_sp = i
            elif name == "w":
                self._idx_w = i

        self._out_attrs = []
        for i in range(num.n_output):
            attr = _RknnTensorAttr()
            attr.index = i
            ret = lib.rknn_query(self._ctx.value, RKNN_QUERY_OUTPUT_ATTR,
                                 ctypes.byref(attr), ctypes.sizeof(attr))
            if ret != 0:
                raise Rknn2Error("rknn_query(OUTPUT_ATTR {}) 失败: {}".format(i, ret))
            self._out_attrs.append(attr)

        # ⚠️ **严格模式**：输入名必须跟 ONNX 导出一致。
        # 名字对不上就直接报错 —— 绝不按位置猜（猜错的话张量会错位，
        # 模型"跑成功"但输出是乱的，更难查）。
        missing = [n for n, idx in (("input_au", self._idx_au),
                                    ("input_ph", self._idx_ph),
                                    ("input_sp", self._idx_sp),
                                    ("w", self._idx_w)) if idx < 0]
        if missing:
            raise Rknn2Error(
                "嘴型模型输入名不符，缺少 {}；实际输入: {}".format(
                    ", ".join(missing),
                    ", ".join(a.name.decode(errors="replace")
                              for a in self._in_attrs) or "<空>"))

        self._alloc_inputs()
        self._loaded = True
        LOG.info("digital_human: 输入定位 au=%d ph=%d sp=%d w=%d",
                 self._idx_au, self._idx_ph, self._idx_sp, self._idx_w)

    def _alloc_inputs(self) -> None:
        """按模型张量规格分配输入缓冲。

        缓冲统一用 float32 承载（``input_sp`` 用 int64），由运行时按模型
        输入张量的量化参数做 int8 转换 —— 板端不必复现 toolkit 的
        scale/zp 计算。
        """
        lib = self._lib
        assert lib is not None
        self._in_bufs = []
        self._inputs = []
        for i, attr in enumerate(self._in_attrs):
            is_sp = (i == self._idx_sp)
            esz = 8 if is_sp else 4
            buf = np.zeros((attr.n_elems,), dtype=np.int64 if is_sp else np.float32)
            self._in_bufs.append(buf)
            inp = _RknnInput()
            inp.index = i
            inp.buf = ctypes.cast(
                buf.ctypes.data_as(POINTER(c_int64 if is_sp else c_float)), c_void_p)
            inp.size = buf.nbytes
            inp.pass_through = 0
            inp.type = RKNN_TENSOR_INT64 if is_sp else RKNN_TENSOR_FLOAT32
            fmt = attr.fmt
            # 低维输入（音素 / 形象 id / 权重）的 fmt 常常是 UNDEFINED，
            # 统一按 NCHW 处理。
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
        # 出来的输出缓冲指针写回数组元素 —— 传临时拷贝的话写的是副本，
        # 回来读到的 ``buf`` 会是 NULL。
        self._out_array = (_RknnOutput * len(self._outputs))(*self._outputs)

    # ------------------------------------------------------------------ #
    # 推理
    # ------------------------------------------------------------------ #
    def _write_au(self, au_norm: np.ndarray) -> None:
        """把归一化后的特征写进 ``input_au`` 缓冲。

        模型声明的是 NHWC（``dims = [1, LFR, FEAT, FRAMES]``），而特征是
        NCHW（``[1, FRAMES, LFR, FEAT]``）—— 需要转置。形状对不上时退回
        直传（保险起见，和 C 参考实现一致）。
        """
        attr = self._in_attrs[self._idx_au]
        dst = self._in_bufs[self._idx_au]
        if attr.fmt != RKNN_TENSOR_NHWC or attr.n_dims != 4:
            dst[:] = au_norm.reshape(-1)
            return
        n, h, w, c = (attr.dims[0], attr.dims[1], attr.dims[2], attr.dims[3])
        if (n, h, w, c) != (1, LA_LFR, LA_FEAT, LA_FRAMES):
            LOG.warning("digital_human: input_au dims %s 与预期不符，退回直传",
                        (n, h, w, c))
            dst[:] = au_norm.reshape(-1)
            return
        # NCHW[1,C,H,W] → NHWC[1,H,W,C]
        dst[:] = au_norm.reshape(LA_FRAMES, LA_LFR, LA_FEAT).transpose(1, 2, 0).reshape(-1)

    def infer(self, au_raw: np.ndarray) -> np.ndarray:
        """跑一次推理，返回嘴型参数 ``[30, 32]``（float32）。

        ``au_raw`` 是**原始**（未归一化）的 Paraformer 特征
        ``[30, 50, 512]``；归一化在这里做。
        """
        if not self._loaded:
            self.load()
        lib = self._lib
        assert lib is not None

        au = np.asarray(au_raw, dtype=np.float32)
        if au.shape != (LA_FRAMES, LA_LFR, LA_FEAT):
            raise ValueError(
                "input_au 形状应为 ({}, {}, {})，收到 {}".format(
                    LA_FRAMES, LA_LFR, LA_FEAT, au.shape))
        au_norm = normalize_au(au)

        self._write_au(au_norm)
        if self._idx_ph >= 0:
            self._in_bufs[self._idx_ph][:] = 0.0
        if self._idx_sp >= 0:
            self._in_bufs[self._idx_sp][:] = 2
        if self._idx_w >= 0:
            self._in_bufs[self._idx_w][:] = 1.0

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
                ctypes.cast(out.buf, POINTER(c_float)),
                shape=(attr.n_elems,),
            )
            mouth = np.array(data, dtype=np.float32).reshape(LA_FRAMES, LA_PARAM)
        finally:
            lib.rknn_outputs_release(
                self._ctx.value, len(self._outputs), self._out_array,
            )
        return mouth

    def release(self) -> None:
        """释放 NPU 上下文。"""
        if self._lib is not None and self._ctx.value:
            try:
                self._lib.rknn_destroy(self._ctx.value)
            except Exception:  # pragma: no cover - 清理路径
                LOG.debug("digital_human: rknn_destroy 异常", exc_info=True)
        self._ctx = c_uint64(0)
        self._loaded = False
        self._in_bufs = []
        self._inputs = []
        self._outputs = []
        self._model_bytes = None


# --------------------------------------------------------------------------- #
# Paraformer fbank 前端（RK3588 内置 NPU）
# --------------------------------------------------------------------------- #
class ParaformerSpecNPU:
    """Paraformer 的 fbank 前端在 RK3588 内置 NPU 上的运行时封装。

    模型
    ====
    ``fbank_spec_b160000_fp16.rknn`` —— 定长桶（N_max=160000 采样 ≈ 10 秒音频）
    的 **DFT 频谱**（Re/Im），**fp16**。

    ⚠️ **NPU 只做频谱，mel+log 留在 CPU**
    ==================================
    最初的设计是「fbank 全在 NPU」（含功率谱、mel 滤波、log）。但 fp16 的
    **最小正规数是 6.1e-5**，而 ``power = re² + im²`` 在 ``|X| < 2.4e-4`` 时
    直接**下溢**（次正规数甚至归零）。119 模拟器实测的相对误差::

        |X| ∈ [0.1, 10)    5.1e-4     ✓
        |X| ∈ [0.01, 0.1)  3.3e-3     ✓
        |X| ∈ [1e-3, 1e-2) 2.5e-2
        |X| ∈ [1e-4, 1e-3) 9.2e-2（p90 = 100% 全错）
        |X| < 1e-4         100%（彻底错）

    这些弱 bin 正是低能量/高频段 mel 滤波的输出，误差传到 encoder 后
    **au cos 掉到 0.9956、嘴型逐帧 cos 最差 0.88**。

    现在改成：**NPU 只输出 Re/Im**（范围 ±15，fp16 完全够），**平方、mel
    滤波、log 全放 CPU 用 fp32**。fp32 没有下溢问题，mel 滤波矩阵也是 fp32
    累加（与 kaldi 一致）。实测（119 模拟器 + 板端）::

        fbank vs kaldi(dither=0)   max 9.7→2.7   mean 0.19→0.019
        au   vs CPU 路径            cos 0.9958→0.99995
        嘴型 vs CPU 路径            cos 0.9933→0.99999（逐帧最差 0.876→0.9998）

    为什么频谱能搬上 NPU
    ====================
    kaldi 的 fbank（torchaudio.compliance.kaldi）前半段**全是逐帧的**::

        分帧 → 逐帧去 dc offset → 逐帧 preemphasis → 逐帧加窗 → 补零到 512
             → rfft

    逐帧处理有两个好处：

    1. 每帧只依赖自己窗口内的采样点 ⇒ 音频补零到定长桶后，**前 T_real 帧
       的输出与真实长度完全一致**（实测 max_abs=0）。
    2. 整条链路都能用矩阵乘表达。

    关键替换：**rfft → DFT 矩阵乘**
    ----------------------------
    ``torch.fft.rfft`` 是复数运算，NPU 没有 FFT 算子。但 DFT 是线性变换，
    实部/虚部分开用两个实矩阵乘即可::

        Re = x @ W_re      W_re[n,k] = cos(2π·n·k/512)
        Im = x @ W_im      W_im[n,k] = -sin(2π·n·k/512)

    数学上与 rfft **完全等价**，只是舍入不同。

    实现上的两个关键取舍
    ===================
    * **把「去 dc offset + preemphasis + 加窗 + DFT」折成一个矩阵**：
      ``Re = frames @ M_re``，``M_re = Dc @ Pre @ diag(win) @ W_re``。
    * **分帧用 160 点的 block + 小核卷积移位**（kernel=2/3 的 Conv），
      避开 kernel=400 的大核卷积 —— 那会被 RKNN 拆成 25 个子卷积，实测
      **慢 60 倍**（637 ms vs 10.4 ms）。

    ⚠️ **dither**
    ==========
    funasr 的 WavFrontend 用 ``dither=1.0``（kaldi 默认），会在分帧后加
    **随机高斯噪声** —— 同一段音频每次推理结果都不同。本模型**关闭 dither**
    （确定性）。噪声幅度相对语音信号约 0.03%，影响的是低能量 bin，与 CPU
    路径自身的 run-to-run 波动同量级。

    用法::

        sp = ParaformerSpecNPU(model_path)
        sp.load()
        spec = sp.infer(wav)      # wav: [N] float32 → [T_max, 514]（前 257 列 Re）
        sp.release()
    """

    def __init__(self, model_path: str, lib_path: Optional[str] = None) -> None:
        self.model_path = os.path.abspath(model_path)
        self.lib_path = lib_path
        self._lib: Optional[ctypes.CDLL] = None
        self._ctx = c_uint64(0)
        self._model_bytes: Optional[ctypes.Array] = None
        self._in_attr: Optional[_RknnTensorAttr] = None
        self._out_attr: Optional[_RknnTensorAttr] = None
        self._xbuf: Optional[np.ndarray] = None
        self._input: Optional[_RknnInput] = None
        self._output: Optional[_RknnOutput] = None
        self._out_array = None
        #: 桶长（采样点）
        self.n_max = 0
        #: 桶长对应的 fbank 帧数
        self.t_max = 0
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        lib = self._lib
        if lib is None:
            cand = self.lib_path or find_librknnrt()
            if not cand or not os.path.isfile(cand):
                raise Rknn2Error("找不到 RKNN2 运行时 librknnrt.so")
            lib = _bind(ctypes.CDLL(cand))
            self._lib = lib
        if not os.path.isfile(self.model_path):
            raise Rknn2Error("模型文件不存在: {}".format(self.model_path))

        path_bytes = self.model_path.encode("utf-8")
        self._model_bytes = ctypes.create_string_buffer(path_bytes, len(path_bytes) + 1)
        ret = lib.rknn_init(ctypes.byref(self._ctx),
                            ctypes.cast(self._model_bytes, ctypes.c_void_p),
                            0, 0, None)
        if ret != 0:
            raise Rknn2Error("rknn_init 失败: {}".format(ret))

        self._in_attr = _RknnTensorAttr()
        self._in_attr.index = 0
        lib.rknn_query(self._ctx.value, RKNN_QUERY_INPUT_ATTR,
                       ctypes.byref(self._in_attr), ctypes.sizeof(self._in_attr))
        self._out_attr = _RknnTensorAttr()
        self._out_attr.index = 0
        lib.rknn_query(self._ctx.value, RKNN_QUERY_OUTPUT_ATTR,
                       ctypes.byref(self._out_attr), ctypes.sizeof(self._out_attr))

        self.n_max = int(self._in_attr.dims[1]) if self._in_attr.n_dims >= 2 else 0
        self.t_max = int(self._out_attr.dims[1]) if self._out_attr.n_dims >= 2 else 0

        self._xbuf = np.zeros(self._in_attr.n_elems, dtype=np.float32)
        self._input = _RknnInput()
        self._input.index = 0
        self._input.buf = None
        self._input.size = 0
        self._input.pass_through = 0
        # fmt：模型声明 UNDEFINED(3) 时原样传
        self._input.fmt = self._in_attr.fmt
        # ⚠️ 一律用 FLOAT32 声明并传 FLOAT32 数据（按 attr.type 传 fp16 缓冲
        # 会让 rknn_inputs_set 段错误）
        self._input.type = RKNN_TENSOR_FLOAT32

        self._output = _RknnOutput()
        self._output.index = 0
        self._output.want_float = 1
        self._output.is_prealloc = 0
        self._out_array = (_RknnOutput * 1)(self._output)
        self._loaded = True
        LOG.info("digital_human: 频谱 NPU 已加载 (%s, 桶长=%d 采样, %d 帧)",
                 self.model_path, self.n_max, self.t_max)

    def infer(self, wav: np.ndarray) -> np.ndarray:
        """``wav`` 是真实采样的 float32 一维数组 → 频谱 ``[T_max, 514]``。

        前 257 列是 DFT 实部 Re，后 257 列是虚部 Im（n_fft=512 → 257 个频点）。

        音频会被补零到桶长；**只有前 ``T_real`` 帧是真实音频的特征**，
        调用方要自己按真实帧长截断（帧数 = 1 + (N-400)//160）。
        """
        if not self._loaded:
            self.load()
        lib = self._lib
        assert lib is not None

        w = np.asarray(wav, dtype=np.float32).ravel()
        n = min(len(w), self.n_max)
        self._xbuf[:] = 0.0
        self._xbuf[:n] = w[:n]

        self._input.buf = ctypes.c_void_p(self._xbuf.ctypes.data)
        self._input.size = self._xbuf.nbytes
        ret = lib.rknn_inputs_set(self._ctx.value, 1,
                                  (_RknnInput * 1)(self._input))
        if ret != 0:
            raise Rknn2Error("rknn_inputs_set 失败: {}".format(ret))
        ret = lib.rknn_run(self._ctx.value, None)
        if ret != 0:
            raise Rknn2Error("rknn_run 失败: {}".format(ret))
        ret = lib.rknn_outputs_get(self._ctx.value, 1, self._out_array, None)
        if ret != 0:
            raise Rknn2Error("rknn_outputs_get 失败: {}".format(ret))
        try:
            attr = self._out_attr
            out = self._out_array[0]
            data = np.ctypeslib.as_array(
                ctypes.cast(out.buf, POINTER(c_float)),
                shape=(attr.n_elems,),
            )
            odims = [int(attr.dims[k]) for k in range(int(attr.n_dims))]
            return np.array(data, dtype=np.float32).reshape(odims)[0]
        finally:
            lib.rknn_outputs_release(self._ctx.value, 1, self._out_array)

    def release(self) -> None:
        if self._lib is not None and self._ctx.value:
            try:
                self._lib.rknn_destroy(self._ctx.value)
            except Exception:  # pragma: no cover - 清理路径
                LOG.debug("digital_human: rknn_destroy 异常", exc_info=True)
        self._ctx = c_uint64(0)
        self._loaded = False


# --------------------------------------------------------------------------- #
# Paraformer encoder（RK3588 内置 NPU）
# --------------------------------------------------------------------------- #
class ParaformerEncoderNPU:
    """Paraformer SANM encoder 在 RK3588 内置 NPU 上的运行时封装。

    模型
    ====
    ``enc_b168_v4_fp16.rknn`` —— **定长桶**（L_max=168 帧，约 10 秒音频）的
    Paraformer SANM encoder，**fp16**（不量化）。

    为什么是定长桶
    ==============
    encoder 的帧数 ``L`` = kaldi.fbank 帧数 ≈ 音频秒数 × 16.67（实测
    ``L = ⌊samples/960⌋ + 1``），线上音频时长不固定。试过的两条路都不通：

    * **动态 shape**（ilens 长度可变）：ONNX 导出和 RKNN 构建都成功，但
      **RK3588 的 RKNN2 runtime 2.5.0 不支持** —— 板端 ``rknn_inputs_set``
      直接抛 ``std::out_of_range``（连 ``y = x*2`` 这样的最小例子也崩）；
      工具包的 PC 模拟器也只接受声明的那一个 shape。

    * **补零到桶长 B、mask 跟着 B 走**：padding 帧参与 attention，污染
      真实帧 —— 实测帧 0 的 cos 就掉到 0.77~0.97，尾部误差达 absmax 的
      76%~92%。

    本模型的做法：序列补零到桶长，但 **mask 按真实长度 L 判定 padding**
    （attention 的硬掩码），padding 帧的注意力权重**严格为 0**，完全不污染
    真实帧。

    ⚠️ **掩码必须是逐位置向量**
    =========================
    板端实测踩过的坑（**注意：其中一半是评测脚本自己的 bug，别照抄错误结论**）：

    * funasr 原版的 ``mask.eq(0)``（``Less → Cast → Equal(0)``）在板端
      **一度**表现为「改 ilens 输出纹丝不动」。排查后发现是**评测脚本传错了
      输入** —— 它把补零到桶长的数组传进来，封装按 ``x.shape[1]`` 取真实长度，
      于是掩码恒为全 1，padding 帧参与了 attention，看起来像掩码被折叠。
      **教训：评测桶模型必须传「真实长度」的 feats，让封装自己补零。**

    * fp16 下用 ``-1e9`` 做负偏移会溢出成 -inf，softmax 直接产 NaN
      （实测 156 万个 NaN）。负偏移必须用 fp16 安全的值（1e4）。

    * 按 ``attr.type`` 传 fp16 缓冲会让 ``rknn_inputs_set`` **段错误**
      （attr.type 报 1=fp16，但 runtime 要的是 fp32 字节数）。**一律用
      FLOAT32 声明并传 FLOAT32 数据**，让 runtime 自己转换。

    最终采用：把逐位置的 ``keep`` 向量 ``[1, L_max]`` 直接当图输入，图里
    没有需要从标量广播/推导的量。运行时由宿主按真实帧长生成。

    板端实测（168 帧桶，fp16）：多长度逐层 cos 0.9995~0.9999（PSNR
    76~85 dB），50/50 层无 NaN，427~443 ms。

    ⚠️ **输入一律用 FLOAT32 声明和传数据**
    ================================
    ``attr.type`` 对 fp16 桶模型报的是 1（fp16），但 runtime 实际要的是
    fp32 的字节数。按 ``attr.type`` 传 fp16 缓冲会让 ``rknn_inputs_set``
    **直接段错误**；传 int64 则会让 runtime 转换出错 → 掩码全错 → NaN。

    ⚠️ **数值尺度**：模型里折了一个常数 ``c``（原网络隐状态会炸到 5e5，
    超过 fp16 上限 65504 → NPU 内部 inf → NaN）。折叠是数学等价的精确变换，
    输出在**缩小 c 倍的尺度**上，本类负责乘回 ``1/c`` 还原。
    """

    def __init__(self, model_path: str, lib_path: Optional[str] = None,
                 scale: float = 0.05) -> None:
        self.model_path = os.path.abspath(model_path)
        self.lib_path = lib_path
        self.scale = float(scale)
        self._lib: Optional[ctypes.CDLL] = None
        self._ctx = c_uint64(0)
        self._model_bytes: Optional[ctypes.Array] = None
        self._in_attrs: list[_RknnTensorAttr] = []
        self._out_attrs: list[_RknnTensorAttr] = []
        self._in_bufs: list[np.ndarray] = []
        self._inputs: list[_RknnInput] = []
        self._outputs: list[_RknnOutput] = []
        self._out_array: Optional[ctypes.Array] = None
        self._idx_feats = -1
        self._idx_ilens = -1
        #: 长度/掩码 图输入的 dtype（按模型声明自适应：int64 / float32 / float16）
        self._ilens_dtype = np.int64
        #: 掩码输入是不是**逐位置向量**（v4 模型：``keep`` [1, L_max]）
        self._mask_is_vector = False
        self._loaded = False
        #: 桶长（模型输入的第一维长度）；静态模型就是它自己的长度
        self._lmax = 0

    # ------------------------------------------------------------------ #
    def _load_library(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        candidates = []
        if self.lib_path:
            candidates.append(self.lib_path)
        candidates.extend(_SYSTEM_RKNRT_PATHS)
        last: Optional[Exception] = None
        for cand in candidates:
            if not cand or not os.path.isfile(cand):
                continue
            try:
                self._lib = _bind(ctypes.CDLL(cand))
                LOG.info("digital_human: librknnrt 已加载 (%s)", cand)
                return self._lib
            except OSError as exc:  # pragma: no cover - 环境相关
                last = exc
        raise Rknn2Error(
            "找不到 RKNN2 运行时 librknnrt.so（试过: {}）: {}".format(
                ", ".join(c or "<空>" for c in candidates), last)
        )

    def load(self) -> None:
        """加载模型并查询输入输出规格。"""
        if self._loaded:
            return
        lib = self._load_library()
        if not os.path.isfile(self.model_path):
            raise Rknn2Error("模型文件不存在: {}".format(self.model_path))

        path_bytes = self.model_path.encode("utf-8")
        self._model_bytes = ctypes.create_string_buffer(path_bytes, len(path_bytes) + 1)
        ret = lib.rknn_init(
            ctypes.byref(self._ctx),
            ctypes.cast(self._model_bytes, ctypes.c_void_p), 0, 0, None,
        )
        if ret != 0:
            raise Rknn2Error("rknn_init 失败: {}".format(ret))

        num = _RknnInputOutputNum()
        lib.rknn_query(self._ctx.value, RKNN_QUERY_IN_OUT_NUM,
                       ctypes.byref(num), ctypes.sizeof(num))
        for i in range(num.n_input):
            attr = _RknnTensorAttr()
            attr.index = i
            lib.rknn_query(self._ctx.value, RKNN_QUERY_INPUT_ATTR,
                           ctypes.byref(attr), ctypes.sizeof(attr))
            self._in_attrs.append(attr)
        for i in range(num.n_output):
            attr = _RknnTensorAttr()
            attr.index = i
            lib.rknn_query(self._ctx.value, RKNN_QUERY_OUTPUT_ATTR,
                           ctypes.byref(attr), ctypes.sizeof(attr))
            self._out_attrs.append(attr)

        for attr in self._in_attrs:
            name = attr.name.decode(errors="replace")
            inp = _RknnInput()
            inp.index = attr.index
            inp.buf = None
            inp.size = 0
            inp.pass_through = 0
            # fmt：模型声明 UNDEFINED(3) 时**原样传**（3D 输入没有 NHWC/NCHW
            # 的区分，硬套 NCHW 会让 runtime 拿到错位的缓冲 → 越界）。
            inp.fmt = attr.fmt
            if "ilens" in name.lower() or "keep" in name.lower():
                # 长度/掩码 图输入。
                #
                # ⚠️ **一律用 FLOAT32 声明并传 FLOAT32 数据** —— runtime 会按
                # 模型声明的 dtype 自己转换。之前按 ``attr.type`` 传 fp16
                # (type=1) 会让 ``rknn_inputs_set`` 直接**段错误**；传
                # int64 也会让 runtime 转换出错 → 掩码全错 → 输出 NaN。
                self._idx_ilens = attr.index
                self._ilens_dtype = np.float32
                inp.type = RKNN_TENSOR_FLOAT32
                # v4 模型：``keep`` 是逐位置向量 [1, L_max]（n_elems == 桶长）
                self._mask_is_vector = (
                    attr.n_elems > 1 and "keep" in name.lower())
                self._in_bufs.append(
                    np.zeros(attr.n_elems, dtype=self._ilens_dtype))
            else:
                self._idx_feats = attr.index
                self._in_bufs.append(np.zeros(attr.n_elems, dtype=np.float32))
                # 量化模型内部会把输入量化成 int8，但**运行时 API 仍然收
                # float32**，由 runtime 按 attr 的 zp/scale 自动量化。
                inp.type = RKNN_TENSOR_FLOAT32
            self._inputs.append(inp)

        for attr in self._out_attrs:
            out = _RknnOutput()
            out.index = attr.index
            out.want_float = 1
            out.is_prealloc = 0
            self._outputs.append(out)
        self._out_array = (_RknnOutput * len(self._outputs))(*self._outputs)
        self._loaded = True
        if self._in_attrs and self._idx_feats >= 0:
            a = self._in_attrs[self._idx_feats]
            self._lmax = int(a.dims[1]) if a.n_dims >= 2 else 0
        LOG.info("digital_human: encoder NPU 已加载 (%s, 桶长=%s)",
                 self.model_path, self._lmax)

    # ------------------------------------------------------------------ #
    def infer(self, feats: np.ndarray) -> np.ndarray:
        """跑一次 encoder，返回 50 层隐状态 ``[1, 50, L_max, 512]``（已还原尺度）。

        ``feats`` 是 encoder 的真实输入 ``[1, L, 560]``（float32），``L`` 是
        **真实帧长**。模型是**定长桶**（长度 L_max），本方法负责：

        * 把真实特征补零到桶长 L_max；
        * 把真实帧长 L 写进 ``ilens`` 输入 —— attention 的硬掩码据此把
          padding 帧权重严格置 0，所以 padding **完全不污染**真实帧
          （119 上实测：补零到 B=103/109/128/160/256，前 L 帧 cos 全部
          = 1.00000000）；
        * 输出前 L 帧有效，其余是 padding。

        返回值形状是 ``[1, 50, L_max, 512]``（含 padding），调用方应只取
        前 L 帧。
        """
        if not self._loaded:
            self.load()
        lib = self._lib
        assert lib is not None

        x = np.asarray(feats, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError("feats 应为 [1, L, 560]，收到 {}".format(x.shape))
        L = x.shape[1]

        # feats 输入：模型是定长桶，需要补零到 L_max
        attr = self._in_attrs[self._idx_feats]
        dims = tuple(attr.dims[k] for k in range(attr.n_dims))
        lmax = dims[1] if attr.n_dims >= 2 else L
        if L > lmax:
            raise ValueError(
                "真实帧长 {} 超过桶长 {}（音频太长）".format(L, lmax))
        if L < lmax:
            xin = np.zeros((1, lmax, x.shape[2]), dtype=np.float32)
            xin[:, :L, :] = x
            x = xin
        xin = np.ascontiguousarray(x)
        if xin.shape != dims:
            if attr.n_dims == 3:
                xin = np.ascontiguousarray(xin.transpose(0, 2, 1))
            elif attr.n_dims == 4:
                xin = np.ascontiguousarray(xin.transpose(0, 2, 3, 1))
        if xin.shape != dims:
            raise ValueError(
                "feats 形状与模型不符: {} vs {} (L={})".format(xin.shape, dims, L))

        self._in_bufs[self._idx_feats][:] = xin.ravel()
        if self._idx_ilens >= 0:
            il_attr = self._in_attrs[self._idx_ilens]
            il_buf = self._in_bufs[self._idx_ilens]
            if self._mask_is_vector:
                # v4：逐位置掩码向量 [1, L_max]，1=有效帧、0=padding
                il_buf[:] = 0.0
                il_buf[:L] = 1.0
            else:
                # v1/v2/v3：标量长度
                il_buf[:] = L
            if il_attr.n_dims > 1 and not self._mask_is_vector:
                LOG.warning("digital_human: ilens 维度异常 n_dims=%d",
                            il_attr.n_dims)

        for inp, buf in zip(self._inputs, self._in_bufs):
            inp.buf = ctypes.c_void_p(buf.ctypes.data)
            inp.size = buf.nbytes
            # ⚠️ runtime 会校验 input size：传 float32 缓冲时 size 必须是
            # **模型实际要的字节数**。实测 encoder 桶模型的 attr.type 报的是
            # fp16(1)，但 runtime 要的是 fp32 的字节数（keep: 672 = 168×4），
            # 传 fp16 的 336 会报 "input size(336) < model input size(672)"。
            # 所以这里统一传 float32 缓冲，由 runtime 自己转换。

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
                ctypes.cast(out.buf, POINTER(c_float)),
                shape=(attr.n_elems,),
            )
            odims = [attr.dims[k] for k in range(attr.n_dims)]
            hidden = np.array(data, dtype=np.float32).reshape(odims)
        finally:
            lib.rknn_outputs_release(
                self._ctx.value, len(self._outputs), self._out_array,
            )

        if self.scale != 1.0:
            hidden = hidden / self.scale
        return hidden

    def release(self) -> None:
        """释放 NPU 上下文。"""
        if self._lib is not None and self._ctx.value:
            try:
                self._lib.rknn_destroy(self._ctx.value)
            except Exception:  # pragma: no cover - 清理路径
                LOG.debug("digital_human: rknn_destroy 异常", exc_info=True)
        self._ctx = c_uint64(0)
        self._loaded = False
        self._in_bufs = []
        self._inputs = []
        self._outputs = []
        self._model_bytes = None
