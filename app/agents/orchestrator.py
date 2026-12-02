
"""
- route : 意图识别
- recommendation : 保险组合推荐、方案调整、保存确认
- claim : 保单查询、理赔咨询、进度查询、理赔指引
- chit_chat : 闲聊
- handoff : 转人工
- fallback : 意图无法识别,提示用户补充信息
"""
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command
from .intent_router import intent_router
from .schemas import InsuranceAgentState, Intent, IntentResult


def find_final_ai_message(messages: list[BaseMessage]) -> str:
    """
    从消息列表中筛选最近一次的AI消息,返回其文本内容
    :param messages: 聊天消息列表
    :return: AI消息内容
    """
    # messages[:-1] : 截取当前除了用户消息之外的其他消息
    # reversed(messages[:-1]) : 对列表中的元素进行反转返回
    for message in reversed(messages[:-1]):
        # 如果不是AI消息,直接跳过
        if not isinstance(message, AIMessage):
            continue
        # 如果是AI返回的工具调用消息,直接跳过
        if message.tool_calls:
            continue

        # 正常AI消息 , 如果有文本内容,则返回文本
        if message.text:
            return message.text

    return ''


# 定义主graph中的各个节点
# 1. 意图识别路由节点
async def route_node(state:InsuranceAgentState)->Command[Intent]:
    # 1. 设置上一次的工作流(上一轮记录的本次, 在本轮变成上次)
    previous_workflow = state.get('active_workflow','')
    # 2. 调用大模型进行意图识别(暂时没有实现)
    # result = RouteResult(intent='chit_chat',reason='测试意图')
    # 标准做法 : 在做意图识别的时候(调用大模型根据最新几轮的聊天信息生成摘要)
    # 简化做法 : 将上一轮模型回复的信息作为上下文传递进去
    final_ai_message = find_final_ai_message(state["messages"])
    # 上下文信息
    context = f'上一轮执行工作流:{previous_workflow}\n上一轮AI返回消息:{final_ai_message}'
    # 本次的用户消息
    message = state['messages'][-1].content
    # 调用意图识别模块进行意图识别
    result = intent_router.route(context=context, message=message)
    # 判断是否是寒暄类的意图
    if isinstance(result, str):
        return Command(
            update={
                'previous_workflow': previous_workflow,
                'active_workflow': 'chit_chat',
                'messages': [AIMessage(content=result)]
            },
            goto=END
        )

    # 3.意图识别返回模型对象 : 不是寒暄类的请求 , 按照意图识别的结果进行跳转
    return Command(
        update={
            'previous_workflow': previous_workflow,
            'active_workflow': result.intent
        },
        goto=result.intent
    )


# 2.闲聊节点
async def chit_chat_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("你好，今天想聊点什么？")]}


# 3.保险推荐节点
async def recommendation_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("保险推荐工作流暂未接入。")]}


# 4.理赔节点
async def claim_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("理赔工作流暂未接入。")]}


# 5.人工节点
def human_handoff_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("已记录转人工请求，后续可接入人工客服系统。")]}


# 6.fallback节点
def fallback_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("我还不能确定你的需求，请说明是想咨询保险、推荐方案还是办理理赔。")]}

 # 创建graph注册节点,使用边将各个节点连接起来形成 graph
def init_insurance_orchestrator(checkpointer:AsyncPostgresSaver):
    """初始化保险顾问主Agent"""

    # 创建graph_builder
    graph_builder = StateGraph(InsuranceAgentState)

    # 注册节点
    graph_builder.add_node('route',route_node)
    graph_builder.add_node('chit_chat',chit_chat_node)
    graph_builder.add_node('recommendation_plan',recommendation_node)
    graph_builder.add_node('claim',claim_node)
    graph_builder.add_node('human_handoff',human_handoff_node)
    graph_builder.add_node('fallback',fallback_node)

    # 使用边进行节点连接
    graph_builder.add_edge(START,'route')
    graph_builder.add_edge('chit_chat',END)
    graph_builder.add_edge('recommendation_plan',END)
    graph_builder.add_edge('claim',END)
    graph_builder.add_edge('human_handoff',END)
    graph_builder.add_edge('fallback',END)

    # 编译图指定checkpointer并返回
    return graph_builder.compile(checkpointer=checkpointer)