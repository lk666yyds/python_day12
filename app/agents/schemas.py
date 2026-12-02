from dataclasses import dataclass
from typing import Literal, Optional

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

# 自定义类型注解(路由意图常量)
Intent = Literal[
    "chit_chat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]

# 定义模型意图识别的输出模型(模型的结构化输出)
class IntentResult(BaseModel):
    """意图识别结果"""
    intent: Intent = Field(..., description='本轮消息应该进入的工作流')
    reason: str = Field(..., description='判断该意图的理由')


class InsuranceAgentState(MessagesState):
    """保险顾问Agent状态"""
    previous_workflow: Optional[Intent]  # 上一次工作流
    active_workflow: Optional[Intent]    # 本次工作流