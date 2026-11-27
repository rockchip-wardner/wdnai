"""软件能力词表（``swcap_*``）—— 全仓唯一权威定义。

能力回答的是**「模型能做什么」**，不是「哪个业务用它」：

* 命名轴统一为 ``<输入模态>_<输出形态或功能>``；
* 「什么业务场景调用它」属于**绑定**（哪个模型 / 哪张卡），归调用方与配置管，
  不许混进能力名 —— 历史上 ``swcap_computer_control`` 就是把绑定问题伪装成
  能力造的（同一个 RKNN 同时服务多个能力时，「拿到哪个模型」取决于卡号排列）。

``swcap_*`` 之前只在 docstring 里被引用（见 :mod:`wdnai.model`），定义散落在
各应用仓库的 manifest 里，于是每个人都能自造一个。本模块把它收回 SDK，并且
用枚举把范围钉死。

Python 3.9 兼容
===============

``pyproject.toml`` 声明 ``requires-python = ">=3.9"``，因此只能用
``class X(str, Enum)``，**不可用** :class:`enum.StrEnum`（3.11+）。

``__str__`` 必须覆写
====================

``str`` 混入的 Enum 在 3.11 之前 ``str(member)`` 返回 ``"SoftwareCapability.X"``，
于是所有 f-string 的用户可见文案会变成「功能未启用: SoftwareCapability.TEXT_CHAT」。
实测覆写 ``__str__`` 后 f-string / ``%s`` / ``+`` 拼接 / ``str()`` 全部还原为裸值。

而**不**覆写 ``__hash__`` / ``__eq__``：实测 ``hash(member) == hash(value)``，
所以按能力串做键的既有代码（``cfg.swcap_to_model[cap]`` 之类）双向命中，
``json.dumps`` 仍输出裸字符串 —— wire 格式不变。
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Tuple

__all__ = [
    "SoftwareCapability",
    "RetiredCapabilityError",
    "LEGACY_ALIASES",
    "RETIRED_CAPABILITIES",
    "migrate_legacy",
]


class SoftwareCapability(str, Enum):
    """一个 RKNN 模型实例在本机**实际**能做的事。

    只描述本机 RKNN 端口真正实现了的通路，不是上游权重理论支持的范围。例：
    Qwen2.5-Omni 上游是全模态（图像/视频/音频进、语音出），但 wdnai 的 omni
    backend 只导出了 wav-in→text-out 一条（``backends/omni.py`` 的
    ``run_images`` 直接 raise），所以这里**不**给它 vision 相关能力 ——
    声明一个只有运行时才会炸的能力，比不声明更糟。
    """

    #: 文本 → 文本。多轮上下文 + 流式逐字输出。
    TEXT_CHAT = "swcap_text_chat"
    #: 文本 → 文本（**机器翻译**：输入待译原文，输出译文）。
    #: 与 ``TEXT_CHAT`` 分开是必要的：翻译是「一段文本进、一段文本出」的
    #: **定向**任务，调用方要按能力指名要翻译模型；共用一个能力名会让
    #: ``get_session("swcap_text_chat")`` 在同时装了通用对话模型的机器上
    #: 取决于卡号排列 —— 而通用对话模型**不一定**会翻译。
    #: 实现方：HY-MT1.5（Hunyuan-Dense 翻译模型，专用 prompt 模板）。
    TRANSLATE = "swcap_translate"
    #: 状态（文本 + 可选图片）→ **结构化决策**（分类 / 是非 / 评分）。
    #: 与 ``TEXT_CHAT`` 分开是必要的：决策模型**不生成文本**，它对每个
    #: 决策字段输出的是「候选符号的 logits」——调用方要的是选项 + 概率，
    #: 不是一段话。共用一个能力名会让 ``get_session("swcap_text_chat")``
    #: 在同时装了通用对话模型的机器上取决于卡号排列，而通用对话模型
    #: **做不了**结构化决策（它只会编一段像 JSON 的散文）。
    #: 实现方：Intern-Decision（Intern-Decision-4B，专用 prompt 模板
    #: + 逐字段 prefill）。
    DECISION = "swcap_decision"
    #: 图像 → 文本。通用 VLM 描述 / 目标检测描述（schema 属调用方）。
    VISION_CHAT = "swcap_vision_chat"
    #: 图像 → 0–1000 归一化 bbox + 文本。需专用定位 encoder
    #: （LocateAnything），不是「VLM 加个 prompt」就能替代的。
    VISION_GROUNDING = "swcap_vision_grounding"
    #: 音频 → 文本。
    AUDIO_CHAT = "swcap_audio_chat"
    #: 音频 → 文本（**语音识别**：含语种自动识别）。
    #: 与 ``AUDIO_CHAT`` 分开是必要的：Omni 那条通路是「通用音频理解」
    #: （wav-in→text-out 的一次性问答），而 Qwen3-ASR 是**专用**的流式
    #: 语音识别通路（1 秒一块增量解码 + 回退确认 + 语种头）。两者
    #: 「输入」相同但「契约」不同 —— 共用一个能力名会让
    #: ``get_session("swcap_audio_chat")`` 在两台机器都装了模型时
    #: 取决于卡号排列，调用方没法指名要 ASR。
    AUDIO_ASR = "swcap_audio_asr"
    #: 图像 → 向量。供向量检索 / 相似度反查。
    VISION_EMBEDDING = "swcap_vision_embedding"
    #: 图像 → 逐像素深度图 + 置信度。需专用 depth encoder
    #: （Depth Anything V3 的 local/global/head 三段式 RKNN），不是
    #: 「VLM 加个 prompt」就能替代的 —— 输出是张量而不是文本。
    VISION_DEPTH = "swcap_vision_depth"
    #: 文本 → 语音。
    TEXT_TO_SPEECH = "swcap_text_to_speech"
    #: 文本 → 图像。文生图（Qwen-Image-2.1 / RKNN3 rk1820）：
    #: 文本 encoder 编码提示词 → DiT flow-match 生成潜变量 → VAE 解码成图。
    #: 输出是**图像**（走 ``ImageAttachment``），不是文本。
    TEXT_TO_IMAGE = "swcap_text_to_image"
    #: → **可执行动作 / 工具调用**，超越自由文本输出。两种实现都算：
    #: ``@Generable`` 动作 schema（agent 的 click/type/key…）与 ``@Callable``
    #: 工具调度（副作用在主进程执行）。
    TOOL_CALL = "swcap_tool_call"
    #: 音频 → **逐帧视频**。数字人（LiteAvatar）：音频 → Paraformer 特征
    #: （NPU）→ 32 维嘴型参数（NPU）→ decoder 重绘嘴部（NPU）→ 合成成帧。
    #: 输出是**帧序列**（走 ``VideoAttachment``），不是文本也不是单张图。
    #: 与 ``TEXT_TO_IMAGE`` 分开是必要的：文生图是「一句话进、一张图出」，
    #: 数字人是「一段音频进、一串帧出」，调用方要的产物形态完全不同。
    AVATAR_RENDER = "swcap_avatar_render"

    def __str__(self) -> str:
        # 见模块 docstring：不覆写会让全站 f-string 文案变成 "Cap.TEXT_CHAT"。
        return self.value

    @classmethod
    def values(cls) -> Tuple[str, ...]:
        """全部合法能力串（按声明顺序）。"""
        return tuple(m.value for m in cls)

    @classmethod
    def coerce(cls, value: Any) -> "SoftwareCapability":
        """严格解析**当前**能力名，不接受任何历史别名。

        用于 manifest 校验 —— 别名属于「读老配置」的迁移语义（见
        :func:`migrate_legacy`），放进校验会让拼错的 manifest 蒙混过关。

        Raises
        ------
        ValueError
            ``value`` 不是合法成员时；消息里列出全部合法值。
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value)
            except ValueError:
                pass
        raise ValueError(
            "未知的软件能力 {!r}；合法值为: {}".format(
                value, ", ".join(cls.values())
            )
        )

    @classmethod
    def contains(cls, value: Any) -> bool:
        """:meth:`coerce` 的布尔版（校验路径用，不抛异常）。"""
        return isinstance(value, cls) or (
            isinstance(value, str) and value in cls._value2member_map_
        )


class RetiredCapabilityError(ValueError):
    """存储的旧能力名对应的功能已下线，无法映射到任何现存能力。"""


#: 历史能力名 → 当前成员。含两种形态：
#:
#: 1. **裸旧名**（最早的 config 里没带前缀）—— ``video_describe`` 等；
#: 2. **带前缀的上一版名字** —— ``swcap_video_describe`` 等，本次改名前的
#:    当前名。老 config 可能存着任意一种。
LEGACY_ALIASES: Dict[str, SoftwareCapability] = {
    # 裸旧名
    "video_describe": SoftwareCapability.VISION_CHAT,
    "audio_tts": SoftwareCapability.TEXT_TO_SPEECH,
    "audio_understand": SoftwareCapability.AUDIO_CHAT,
    # 上一版 swcap_* 名
    "swcap_video_describe": SoftwareCapability.VISION_CHAT,
    "swcap_grounding": SoftwareCapability.VISION_GROUNDING,
    "swcap_audio_understand": SoftwareCapability.AUDIO_CHAT,
    "swcap_video_retrieval": SoftwareCapability.VISION_EMBEDDING,
    "swcap_audio_tts": SoftwareCapability.TEXT_TO_SPEECH,
    "swcap_computer_control": SoftwareCapability.TOOL_CALL,
}

#: 已下线、**没有**替代能力的旧名。迁移时必须明确报错，不能静默映射 ——
#: 静默迁到一个无人声明的名字，等于把老配置变成永久的「功能未启用」，
#: 而这正是这些条目一直躺在迁移表里没人发现的原因。
RETIRED_CAPABILITIES: Dict[str, str] = {
    "video_query": "视频查询能力从未在任何 worker 上线，无替代能力",
    "swcap_video_query": "视频查询能力从未在任何 worker 上线，无替代能力",
    "video_analyse": "已并入视觉描述（swcap_vision_chat），请改用该能力",
    "swcap_video_analyse": "已并入视觉描述（swcap_vision_chat），请改用该能力",
}


def migrate_legacy(value: Any) -> Tuple[SoftwareCapability, bool]:
    """把**存储态**的能力名（当前名或历史别名）解析成当前成员。

    与 :meth:`SoftwareCapability.coerce` 的区别：本函数接受历史别名（读老
    config 用），遇到已下线的能力则抛 :class:`RetiredCapabilityError`。

    Returns
    -------
    (能力, 是否发生了改名)
        ``renamed`` 为 ``True`` 表示输入是历史别名，调用方据此决定要不要
        落盘回写。

    Raises
    ------
    RetiredCapabilityError
        能力已下线且无替代。
    ValueError
        既不是当前名也不是已知别名。
    """
    if isinstance(value, SoftwareCapability):
        return value, False
    if not isinstance(value, str):
        raise ValueError("软件能力必须是字符串，得到 {!r}".format(type(value).__name__))
    # **不要用 `value in SoftwareCapability`** —— Enum.__contains__ 的语义
    # 在 Python 版本间变过：3.11 对「非枚举成员」抛 TypeError（连合法的
    # 能力串也是普通 str，不是枚举实例 → 一律 TypeError），3.12 才改成
    # 按值返回 True/False。``requires-python = ">=3.9"`` 意味着这个包要在
    # 3.9~3.11 上跑 —— 旧写法会让本函数对**任何**输入都抛 TypeError，
    # 而不是期望的 ValueError（3.11 上实测：合法能力串也炸）。
    # 用「按值查表 + 捕获 ValueError」，语义与 3.12 的 `in` 一致，且与
    # 本类 ``coerce()`` 的写法保持一致。
    try:
        return SoftwareCapability(value), False
    except ValueError:
        pass
    reason = RETIRED_CAPABILITIES.get(value)
    if reason is not None:
        raise RetiredCapabilityError("软件能力 {!r} 已下线：{}".format(value, reason))
    alias = LEGACY_ALIASES.get(value)
    if alias is not None:
        return alias, True
    raise ValueError(
        "未知的软件能力 {!r}；合法值为: {}".format(
            value, ", ".join(SoftwareCapability.values())
        )
    )


def known_values() -> FrozenSet[str]:
    """全部合法能力串的集合（卡片 manifest 校验用）。"""
    return frozenset(SoftwareCapability.values())