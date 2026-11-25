from uuid import UUID
from typing import Any, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """基础对话请求"""

    thread_id: UUID
    message: Optional[str] = Field(default=None,description='用户本轮发送的消息',min_length=1)
    decision:Optional[dict[str,Any]] = Field(default=None,description='用户决策')



