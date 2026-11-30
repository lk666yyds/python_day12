from langchain_milvus import Milvus
from pymilvus import Function, FunctionType

from app.infra.database import AsyncSessionFactory
from .models import ParentChunk
from .repository import ParentChunkRepository


def create_ranker(queries: list[str]):
    return Function(
        name="dashscope_semantic_ranker",  # ranker名词，唯一即可
        input_field_names=["text"],  # 原始文档字段
        function_type=FunctionType.RERANK,  # ranker类型，这里是固定值
        params={
            "reranker": "model",  # rerank类型，基于模型rerank，也就是cross-encoder
            "provider": "ali",  # rerank模型提供者
            "model_name": "qwen3.7-text-rerank",  # rerank模型名称
            "queries": queries,  # 查询条件
            "max_client_batch_size": 5,  # 向模型发送请求时的批处理限制
        },
    )

class ParentChunkRetriever:
    def __init__(self, vector_store: Milvus):
        self._vector_store = vector_store

    async def retrieve(self, query: str, product_id: int, top_k: int) -> list[ParentChunk]:
        """
        根据查询条件,检索出相关的父块
        :param query: 用户的查询提示词
        :param product_id: 产品id
        :param top_k: 返回的子块数量
        :return:
        """
        # 1. 使用langchain-milvus混合检索,检索子块
        child_chunks = self._vector_store.similarity_search(
            query=query,
            k=top_k,
            fetch_k=2 * top_k,
            expr=f'product_id == {product_id}',
            reranker=create_ranker([query])
        )
        # 2. 提取子块中的父块id列表(保持顺序) [3,1,2]
        parent_ids = list(
            dict.fromkeys(
                [child_chunk.metadata['parent_id'] for child_chunk in child_chunks]
            )
        )
        # 如果没有检索到子块, 则返回空列表
        if not parent_ids:
            return []

        # 3. 根据提取的父块id列表去PG数据库中查询父块内容
        async with AsyncSessionFactory() as session:
            # 创建数据访问层对象
            repository = ParentChunkRepository(session)
            # 测试父块加载
            parent_chunks = await repository.find_by_ids(parent_ids)

        # 4. 将查询出来的父块,按照子块顺序进行排序返回(相似度检索返回的父块顺序是什么顺序,返回的父块文本顺序就是什么顺序)
        parent_chunk_dict = {
            str(parent_chunk.id): parent_chunk
            for parent_chunk in parent_chunks
        }

        return [parent_chunk_dict[parent_id] for parent_id in parent_ids]  # [3,1,2]