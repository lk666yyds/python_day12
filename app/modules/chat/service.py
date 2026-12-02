"""AI大模型聊天的业务层"""
import logging
from aiostream import stream as astream
from langgraph.stream import CustomTransformer
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession
from collections.abc import AsyncIterator
from fastapi.sse import ServerSentEvent
from app.modules.chat_thread.repository import ChatThreadRepository
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from .schemas import ChatRequest
from app.agents.context import InsuranceAgentContext

class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.session = session
        # 创建操作会话表的数据访问层对象
        self.chat_thread_repository = ChatThreadRepository(session)
        # 为当前对象设置 agent 属性
        self.agent = agent

    async def chat_stream(self, user_id: int, request: ChatRequest) -> str:
        """
        与大模型对接实现聊天功能
        :param user_id: 聊天用户id
        :param request: 聊天请求模型
        :return: 聊天响应结果
        """
        # 1. 查询会话详情
        chat_thread = await self.chat_thread_repository.find_owned(request.thread_id, user_id)
        if chat_thread is None:
            raise ChatThreadNotFoundError

        # 2. 调用大模型根据用户的提示词生成回复
        if request.decision:
            _input = Command(resume=request.decision)
        else:
            _input = {'messages': [HumanMessage(content=request.message)]}  # 用户输入参数
        _config = RunnableConfig(configurable={'thread_id': str(request.thread_id)})  # 会话id配置
        _context = InsuranceAgentContext(user_id=user_id)  # 创建本次Agent调用的上下文对象,设置当前用户id
        # 3.2.使用v3协议获取异步事件流
        stream = await self.agent.astream_events(
            _input,
            config=_config,
            version="v3",
            context=_context,
            transformers=[CustomTransformer],#提取 get_stream_writer() 发送的自定义数据
        )

        # 3.3.只读取消息中的文本增量
        async def stream_messages():
            async for message in stream.messages:
                async for text in message.text:
                    yield ServerSentEvent(data=text, event="message")

        # 3.4.判断是否有custom事件
        async def stream_custom():
            async for event in stream.extensions['custom']:
                if event.get('type') == 'additional_info':
                    yield ServerSentEvent(data=event.get('data'), event="additional_info")

        # 3.5.合并Message处理和custom事件处理
        merged = astream.merge(stream_messages(), stream_custom())
        async with merged.stream() as streamer:
            async for event in streamer:
                yield event

        # 3.6.返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")