import re
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage

from app.core.config import settings
from app.core.logging import get_logger
from .schemas import IntentResult

logger = get_logger(__name__)

SYSTEM_PROMPT = """
你是保险商城智能客服的意图识别节点，请根据对话的上下文信息和本轮对话消息判断用户消息应该交给哪个工作流。

intent只能从以下选项中选择：
- recommendation_plan：保险产品咨询、产品条款、保险推荐、方案管理和投保咨询
- claim：报案、理赔责任、理赔材料、理赔流程和理赔进度
- human_handoff：投诉、高风险问题或用户明确要求人工服务
- chit_chat：与保险业务无关的普通聊天
- fallback：无法判断用户意图
""".strip()

# 基于规则的识别是否为寒暄
# 寒暄类型枚举
SocialIntent = Literal["greeting", "thanks", "goodbye"]
# 寒暄的匹配规则
SOCIAL_PATTERNS = {
    "greeting": (
        r"(你|您)?好(呀|啊|哦)?",
        r"嗨",
        r"哈喽",
        r"hello",
        r"hi",
        r"在吗",
    ),
    "thanks": (
        r"谢谢(你|您)?",
        r"多谢(你|您)?",
        r"感谢(你|您)?",
        r"辛苦了",
    ),
    "goodbye": (
        r"再见",
        r"拜拜",
        r"先这样",
        r"没事了",
    ),
}
# 寒暄的固定回复
SOCIAL_RESPONSES = {
    "greeting": "您好，我是您的保险顾问，可以帮您咨询产品、推荐方案或办理理赔。",
    "thanks": "不客气，后续有保险问题可以随时问我。",
    "goodbye": "好的，后续需要帮助时随时联系我。",
}


def normalize_message(message: str) -> str:
    """格式化消息，去掉无效字符"""
    return re.sub(r"[\s，。！？、,.!?~～]", "", message).lower()


def match_social_intent(message: str) -> SocialIntent | None:
    """基于规则匹配的路由"""
    normalized = normalize_message(message)
    for intent, patterns in SOCIAL_PATTERNS.items():
        if any(re.fullmatch(pattern, normalized) for pattern in patterns):
            return intent
    return None


def response_by_social_intent(intent: SocialIntent):
    """根据规则识别出的意图返回固定回复"""

    return SOCIAL_RESPONSES[intent]


class IntentRouter:
    def __init__(self):
        # 初始化意图识别模型(目前使用的是聊天模型, 实际项目中应该替换为本地微调过的小模型)
        model = init_chat_model(
            model=settings.llm.chat_model,
            model_provider='deepseek',
            api_key=settings.llm.api_key,
            extra_body={'thinking': {'type': 'disabled'}}
        )
        # 为LLM模型绑定结构化输出类
        self.llm = model.with_structured_output(schema=IntentResult)

    def route(self, context: str, message: str) -> str | IntentResult:
        """
        意图识别函数
        :param context: 上下文信息(上一轮工作流以及上一轮最后的AI消息)
        :param message: 本轮对话的用户消息
        :return: 固定的回复语 或者 意图识别结果
        """
        # 1. 判断是否是寒暄类请求
        intent = match_social_intent(message)  # 判断是否是寒暄类请求返回类别或者None
        if intent:  # 是寒暄类请求
            return response_by_social_intent(intent)  # 直接回复固定消息

        # 2. 不是寒暄类请求 , 调用大模型进行意图识别
        try:
            result: IntentResult = self.llm.invoke([  # type:ignore
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f'对话的上下文信息:{context}\n对话的用户消息:{message}')
            ])
            logger.info('意图识别成功,用户意图:%s', result)
        except Exception as e:
            logger.error('意图识别出现错误,错误原因:%s', str(e))
            result: IntentResult = IntentResult(intent='fallback', reason='无法识别用户意图')

        return result


# 创建意图识别对象,外界可以直接导入使用
intent_router = IntentRouter()