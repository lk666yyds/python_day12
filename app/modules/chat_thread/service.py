from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession
from uuid import UUID
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from .schemas import ChatHistoryResponse, ChatMessageResponse
from .repository import ChatThreadRepository
from .models import ChatThread
from typing import Literal

class ChatThreadService:

    def __init__(self, session: AsyncSession,agent:CompiledStateGraph):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.agent = agent
    # 新增会话
    async def add(self, user_id: int , title: str):
        # 用上下文管理，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            # 创建对象，对象 映射 到数据库 一条数据
            chat_thread = ChatThread(user_id = user_id, title = title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)

            return chat_thread

    # 查询用户所有会话
    async def list_by_user(self,user_id:int)->list[ChatThread]:
        return await self.repository.list_by_user(user_id)


    #重命名会话
    async def rename(
            self,
            thread_id: UUID,
            user_id: int,
            title: str
    ) -> ChatThread:
        async with self.session.begin():
            # 1.根据thread_id和user_id查询，判断是否匹配
            thread = await self.repository.find_owned(thread_id, user_id)
            if thread is None:
                # 为None，说明不存在，或者不属于当前用户，抛出异常
                # raise: 就是指扔出去一个异常，代码会立刻终止，结束运行，把异常扔给调用者
                raise ChatThreadNotFoundError

            # 2.查询后直接修改字段，触发数据库更新
            thread.title = title

            # 3.刷新数据，重新从数据库中查出最新值
            await self.session.flush()
            await self.session.refresh(thread)

        return thread

    #删除会话
    async def delete(self,thread_id:UUID,user_id:int)->None:
        async with self.session.begin():
            # 1.校验会话归属
            thread=await self.repository.find_owned(thread_id,user_id)
            if thread is None:
                raise ChatThreadNotFoundError

            # 2.删除Checkpointer中的会话状态
            await self.agent.checkpointer.adelete_thread(str(thread_id))

            # 3.删除会话元数据
            await self.repository.delete(thread)


    async def get_history(
            self,
            thread_id: UUID,
            user_id: int,
    )->ChatHistoryResponse:
        """
        查询会话的聊天消息历史
        :param user_id: 用户id
        :param thread_id: 会话id
        :return: 聊天消息历史
        """
        # 1. 查询会话详情
        chat_thread = await self.repository.find_owned(thread_id,user_id)
        if chat_thread is None:
            raise ChatThreadNotFoundError

        # 2. 获取会话的快照数据
        _config = RunnableConfig(configurable={'thread_id': str(thread_id)})
        snapshot = await self.agent.aget_state(config=_config)
        # 3. 从快照中获取会话的消息列表
        messages = snapshot.values.get('messages', [])
        # 4. 遍历获取每一个消息对象转化为 ChatMessageResponse 对象
        chat_message_list = []  # 定义列表存储前端需要的聊天消息对象
        for message in messages:
            role: Literal['user', 'assistant']  # 设置role变量的类型注解
            if isinstance(message, HumanMessage):
                role = 'user'
            elif isinstance(message, AIMessage) and not message.tool_calls:
                role = 'assistant'
            else:
                continue

            # 如果消息中存在文本,需要在客户端展示
            if message.text:
                # 每一个消息对象转化为 ChatMessageResponse 对象,装入到响应消息列表中
                chat_message_list.append(ChatMessageResponse(role=role, content=message.text))


        # 5.处理interrupt
        interrupts = tuple()
        if hasattr(snapshot, 'interrupts') and snapshot.interrupts:
            interrupts = snapshot.interrupts
        elif hasattr(snapshot, 'tasks') and snapshot.tasks:
            for task in snapshot.tasks:
                if hasattr(task, 'interrupts') and task.interrupts:
                    interrupts = task.interrupts
                    break

        # 6. 封装数据返回
        return ChatHistoryResponse(thread_id=thread_id, messages=chat_message_list,interrupt=interrupts[0].value if interrupts else None)

