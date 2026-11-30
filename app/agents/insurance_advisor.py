from typing import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pymilvus.orm import role
from app.core.config import settings
from app.core.logging import get_logger
from .context import InsuranceAgentContext
from .tools import query_candidate_products, save_insurance_plan, query_product_clause
logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
- 你需要使用专业、准确、容易理解的语言回答用户的保险问题。
- 当信息不足时，应先向用户追问，形成用户画像。
- 给用户推荐保险方案时，必须先查询候选产品，根据用户画像，推荐合适的保险组合，再调用工具保存方案。
- 回答保险产品的条款问题时，必须先调用query_product_clause查询对应产品的保险条款，再根据检索结果回答。
- 你的回答必须是基于检索到的保险条款，不要编造保险条款中没有的信息。如果没有相关条款，如实告知用户。
- 回答中的每个事实陈述必须紧跟[source_id]的引用标记。例如：这款产品的等待期为180天。[ref-001]
- 回答要简短、精确，不要长篇大论。
"""


@wrap_tool_call
async def handle_tool_errors(request: ToolCallRequest, handler: Callable) -> ToolMessage | Command:
    """处理工具执行错误，返回自定义错误消息给模型"""
    try:
        return await handler(request)  # 调用工具
    except GraphBubbleUp:
        raise  # 如果遇到工具中断一次直接往外抛出异常(工具中断异常一定要向外抛出)
    except Exception as e:
        return ToolMessage(
            content=f'工具执行失败:{str(e)}',
            tool_call_id=request.tool_call['id']
        )

def init_insurance_agent(checkpointer: AsyncPostgresSaver):
    """初始化保险顾问Agent"""

    # 1.初始化模型
    model = init_chat_model(
        model=settings.llm.chat_model,
        model_provider=settings.llm.provider,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    tools=[query_candidate_products,save_insurance_plan,query_product_clause]

    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        context_schema=InsuranceAgentContext,
        middleware=[handle_tool_errors],
    )
    logger.info("保险顾问Agent初始化成功~✅️")
    return agent