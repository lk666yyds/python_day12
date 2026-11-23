from typing import Annotated
from uuid import UUID
from fastapi import APIRouter, Depends, Header,status,Response,Request
from sqlalchemy.ext.asyncio import AsyncSession
from .schemas import ChatHistoryResponse
from app.infra.database import get_session
from .schemas import *
from .service import ChatThreadService

# 新增会话接口
router = APIRouter(prefix = "/api/v1/chat-threads",tags=["会话管理的接口"])
async def get_service(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadService:
    return ChatThreadService(
        session=session,
        agent=request.app.state.agent,
    )

@router.post("",response_model=ChatThreadResponse)
async def create_chat_thread(
        request:ChatThreadCreate,
        # 从请求头中获取用户ID
        user_id:Annotated[int,Header(alias="x-user-id")],
        service:ChatThreadService=Depends(get_service)
):
    """创建会话"""
    return await service.add(user_id, request.title)


# 查询用户所有会话接口
@router.get("",response_model=list[ChatThreadResponse])
async def list_chat_threads(
    user_id:Annotated[int,Header(alias="x-user-id")],
    service:ChatThreadService=Depends(get_service)
):
    """查询当前用户的会话列表"""
    return await service.list_by_user(user_id)

# 重命名会话接口
@router.patch("/{thread_id}",response_model=ChatThreadResponse)
async def rename(
        thread_id:UUID,
        request:ChatThreadCreate,
        user_id:Annotated[int,Header(alias="x-user-id")],
        service:ChatThreadService=Depends(get_service)
):
    """重命名会话"""
    return await service.rename(thread_id, user_id, request.title)


# 删除会话接口
@router.delete("/{thread_id}",status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_thread(
        thread_id:UUID,
        user_id:Annotated[int,Header(alias="x-user-id")],
        service:ChatThreadService=Depends(get_service)
)->Response:
    """删除会话"""
    await service.delete(thread_id, user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get('/{thread_id}/messages', summary='获取会话聊天历史', response_model=ChatHistoryResponse)
async def get_chat_history(
        thread_id: UUID,
        user_id: Annotated[int, Header(alias='x-user-id')],
        service: ChatThreadService = Depends(get_service)
) -> ChatHistoryResponse:
    """调用业务层查询会话聊天历史"""
    return await service.get_history(thread_id, user_id)
