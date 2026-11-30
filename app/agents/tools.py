import json
from decimal import Decimal
from langgraph.types import interrupt
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from app.agents.context import InsuranceAgentContext
from app.infra.database import AsyncSessionFactory
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService
from app.modules.product.models import Product
from app.modules.product.schemas import ProductResponse
from app.modules.product.service import ProductService
from app.rag import rag_retriever
from langgraph.config import get_stream_writer
# 标准做法 : 定义Pydantic数据模型类,详细描述每个返回字段的含义, 作为工具调用返回类型
class ProductToolResult(BaseModel):
    id: int = Field(..., description='产品唯一标识')
    name: str = Field(..., description='产品名称')
    clause_name: str = Field(..., description='保险条款名称')
    category: str = Field(..., description='保险分类')
    insurer: str = Field(..., description='承保保险公司')
    image_url: Optional[str] = Field(None, description='产品展示图片地址')
    description: Optional[str] = Field(None, description='保险产品简介')
    min_premium: Optional[Decimal] = Field(None, description='产品公开的最低年缴保费参考')
    max_premium: Optional[Decimal] = Field(None, description='产品公开的最高保费参考，可为空')
    target_group: Optional[str] = Field(None, description='适用人群说明')
    highlights: Optional[List[str]] = Field(None, description='保险产品亮点列表')

    model_config = {
        'from_attributes': True
    }


@tool
async def query_candidate_products(
        categories:list[Literal['critical_illness','medical','accident','life']],
        premium_min:Decimal|None=None,
        limit_per_category:int=5
)->List[ProductToolResult]:
    """
    查询候选推荐保险产品列表,在用户咨询保险产品或者要求推荐保险产品时调用
    :param categories: 需要推荐的保险分类列表(最少需要一个),保险分类标识(重疾险:critical_illness  百万医疗险:medical  意外险:accident 寿险:life)
    :param premium_min: 推荐保险的最低价格, 会返回保险最低价格低于这个值的保险产品
    :param limit_per_category: 每个分类下返回的推荐保险数量
    :return: 推荐保险的字典列表
    """
    # 1. 获取数据库会话对象
    async with AsyncSessionFactory() as session:
        # 2. 创建ProductService业务层对象
        product_service = ProductService(session)

        # 3. 调用业务层方法查询候选推荐产品
        products = await product_service.list_candidates(categories, premium_min, limit_per_category)

        #4.将数据库模型对象列表转化为pydantic模型对象
        result_list = [ProductToolResult.model_validate(product) for product in products]

        return result_list

@tool
async def save_insurance_plan(
        data:InsurancePlanCreate,
        runtime:ToolRuntime[InsuranceAgentContext]
)->dict[str,str]:
    """请用户确实后，保存当前保险推荐方案"""

    decision = interrupt(  # 中断执行，把方案发给用户看看
        {
            "plan": data.model_dump(mode="json"),
            "confirm_info": "是否确认保存这份保险推荐方案？",
            "action": ["approve", "reject"],
        }
    )
    # 如果用户拒绝，则拒绝向下执行
    if decision.get("action") != "approve":
        return {"message": f"用户取消保存保险方案, 原因:{decision.get('reject_reason')}"}

    async with AsyncSessionFactory() as session:
        #创建业务层对象
        insurance_plan_service = InsurancePlanService(session=session)
        #调用业务层方法保存保险方案
        plan_id = await insurance_plan_service.create_plan(user_id = runtime.context.user_id, data = data)

        return {'plan_id': str(plan_id),'message':'保险方案保存成功'}


@tool
async def query_product_clause(
    query: str,
    product_id: int,
) -> str:
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        product_id: 保险产品ID。
    """


    chunks = await rag_retriever.retrieve(query, product_id, top_k=5)
    if not chunks:
        return "没有查询到相关保险条款。"

    # 把model转换字典数据
    sources = {
        # 给文档编号，最终格式 {"ref-001": {"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }

    # 把sources写到自定义事件中
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    # 以JSON格式返回
    return json.dumps(sources, ensure_ascii=False)