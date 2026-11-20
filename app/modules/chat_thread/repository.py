from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import  select
from .models import ChatThread
from uuid import UUID
class ChatThreadRepository:
    """会话仓库"""
    #数据库操控
    def __init__(self, session:AsyncSession):
        self.session = session
    # 新增会话
    async def add(self, chat_thread: ChatThread):
        self.session.add(chat_thread)
    # 查询用户所有会话
    async def list_by_user(self,user_id:int) -> list[ChatThread]:
        result=await self.session.scalars(
            select(ChatThread).where(ChatThread.user_id == user_id).order_by(ChatThread.updated_at.desc(),ChatThread.created_at.desc())
        )
        return list(result.all())

    #重命名会话
    async def find_owned(self,thread_id:UUID,user_id:int) -> ChatThread | None:
        result = await self.session.scalars(
            select(ChatThread).where(ChatThread.user_id == user_id,ChatThread.id == thread_id)
        )
        return result.first()


    #删除会话
    async def delete(self,thread:ChatThread):
        await self.session.delete(thread)

