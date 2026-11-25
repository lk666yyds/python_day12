from datetime import datetime
from typing import Literal, Any
from uuid import UUID
from pydantic import BaseModel, Field,field_validator#field_validator：自定义校验逻辑的装饰器

class ChatThreadCreate(BaseModel):
    """"创建会话请求"""
    title:str=Field(default="新会话",min_length=1,max_length=200)
    #意思是"在 title 字段做标准校验之前，先跑下面这个函数"
    @field_validator("title", mode="before")
    @classmethod#类方法，校验发生在实例创建之前——还没实例（self）可用，只能通过类 cls 来调用
    def strip_title(cls, value: str) -> str:#strip_title 会把传入的 title 去掉首尾空格再返回
        return value.strip()


class ChatThreadResponse(BaseModel):
    """会话的响应模型"""
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime

    # 设置数据模型的配置信息
    model_config = {'from_attributes': True}


class ChatMessageResponse(BaseModel):
    """单条聊天消息的响应模型"""
    role: Literal['user', 'assistant'] = Field(..., description='消息角色')
    content: str = Field(..., description='消息内容')


class ChatHistoryResponse(BaseModel):
    """聊天历史的响应模型"""
    thread_id: UUID = Field(..., description='会话id')
    messages: list[ChatMessageResponse] = Field(default=[], description='会话消息列表')
    interrupt: Any = Field(default=None,description='当前未处理的中断确认信息')