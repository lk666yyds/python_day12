from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_ollama import OllamaEmbeddings

from app.core.config import settings
from app.core.logging import get_logger
from .pipeline import RAGPipeline
from .retriever import ParentChunkRetriever

logger = get_logger(__name__)

_embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",  # 性价比高的模型
    dimensions=1024  # 可选：减少维度以节省存储
)
logger.info('初始化向量模型完成......')

_vector_store = Milvus(
    embedding_function=_embeddings,  # 稠密向量模型
    collection_name="insurance_collection",  # collection名称
    builtin_function=BM25BuiltInFunction(  # 生成稀疏向量的函数
        analyzer_params={"type": "chinese"}  # 指定中文分词
    ),
    vector_field=["dense", "sparse"],  # 向量字段，包括稠密和稀疏
    connection_args={
        "uri": settings.rag.milvus_url,  # milvus的uri路径
    },
    auto_id=True  # 开启自动生成id
)

logger.info('初始化向量数据库完成......')

# RAG构建知识库的流水线对象
rag_pipeline = RAGPipeline(_vector_store)
logger.info('初始化pipeline对象完成......')

# RAG知识库检索对象
rag_retriever = ParentChunkRetriever(_vector_store)
logger.info('初始化retriever对象完成......')

# 关闭RAG资源
def close_rag():
    logger.info('关闭RAG资源.....')
    # 关闭向量数据库连接
    _vector_store.client.close()
    # 关闭mineru客户端
    rag_pipeline.close()

__all__ = ['rag_pipeline','rag_retriever','close_rag']