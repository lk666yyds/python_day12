import asyncio
from datetime import time
from typing import Annotated, AsyncGenerator, Any
from fastapi.sse import EventSourceResponse, ServerSentEvent
from ollama import ChatResponse
from sqlalchemy.ext.asyncio import AsyncSession

from fastapi import APIRouter, Depends, Request, Header
from app.infra.database import get_session
from .schemas import ChatRequest
from .service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["与AI对话接口"])


def get_chat_service(
    request: Request,
    session: AsyncSession = Depends(get_session)
)->ChatService:
    # 1.创建ChatService
    agent = request.app.state.agent
    return ChatService(session, agent)

@router.post("", response_class=EventSourceResponse)
async def chat(
    request: ChatRequest,
    user_id: Annotated[int, Header(alias="x-user-id")],
    service: ChatService=Depends(get_chat_service)
)->AsyncGenerator[ServerSentEvent,Any]:
    # 模拟SSE输出
    # for i in range(1, 21):
    #     # 返回消息事件
    #     yield ServerSentEvent(event='message', data=f'message {i}')
    #
    # # 返回消息结束事件
    # yield ServerSentEvent(event='done', data=f'[DONE]')

    # 调用业务层完成聊天业务处理
    # Generator, 用yield不断生成内容，形成动态列表
    async for sse in service.chat_stream(user_id, request):
        yield sse