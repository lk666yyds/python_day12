from uuid import uuid4

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_milvus import Milvus
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from mineru import MinerU

from app.core.config import settings, APP_ROOT
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository

logger = get_logger(__name__)

MARKDOWN_OPTIMIZATION_PROMPT = """
        下面这份Markdown文档是从保险条款PDF解析得来，由于PDF中的各个小节是以表格形式存在，所以解析时出现错乱。你分析内容，帮我转为格式正确的Markdown，特别是标题编号要正确。
        - 标题等级要从1级标题开始，逐层增加，目录和文档名不计入标题等级。
        - 输出结果中不要包含正文开始之前的部分。
        - 输出结果只包含Markdown正文，不要解释或代码围栏。
        - 不要修改保险条款。
        """.strip()


class RAGPipeline:
    def __init__(self, vector_store: Milvus):
        # 向量数据库
        self._vector_store = vector_store
        # 创建mineru客户端对象
        self._mineru = MinerU(token=settings.rag.mineru_token)
        # 这里我们使用的是聊天模型(实际项目中不同的场景可以切换使用不同的模型)
        self._llm = init_chat_model(
            model=settings.llm.chat_model,
            model_provider='deepseek',
            api_key=settings.llm.api_key,
            extra_body={'thinking': {'type': 'disabled'}},
            max_tokens=393216  # 设置本次输出的最大的token数量
        )
        # 1. 定义文档切分器对象
        # 1.1.markdown切分器，切父块
        self._parent_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
            ],
            strip_headers=True,  # 去除标题头部(后期需要手动将多级标题拼接到正文内容中)
        )
        # 1.2.递归切分器，切子块
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", ";", "，", ","],
            keep_separator="end",
        )

    async def _load_and_optimize(self, clause_name: str) -> str | None:
        """加载和优化文档"""
        # 加载和解析文档
        clause_path = f'{APP_ROOT}/data/raw/kb/{clause_name}'
        result = self._mineru.extract(clause_path)

        # 调用大模型进行文档格式优化
        response = self._llm.invoke([
            SystemMessage(content=MARKDOWN_OPTIMIZATION_PROMPT),
            HumanMessage(content=result.markdown)
        ])
        return response.text

    async def _load_and_optimize_md(self, clause_name: str) -> str | None:
        """直接加载已经解析和优化好的md文档进行切分和向量化入库"""
        clause_name = clause_name[:-4] + '.md'
        clause_path = f'{APP_ROOT}/data/raw/md/{clause_name}'

        with open(clause_path, 'r', encoding='utf-8') as file:
            return file.read()

    async def _chunk(self, markdown: str, product: Product) -> tuple[list[ParentChunk], list[Document]]:
        """对Markdown文档进行父子分块"""
        # 定义两个集合存储拆分后的父块列表和子块列表
        parent_chunks: list[ParentChunk] = []  # 存储父块对象的列表(存储到PG数据库)
        child_chunks: list[Document] = []  # 存储子块对象的列表(存到向量数据库中)

        # 1. 对文档整体进行拆分(父块)
        sections = self._parent_splitter.split_text(markdown)

        # 2. 遍历每一个父块,基于父块拆分子块
        for section in sections:
            # 构建父块数据模型对象
            parent_chunk = ParentChunk(
                id=uuid4(),
                product_id=product.id,
                clause_name=product.clause_name,
                section_path=list(section.metadata.values()),  # 父块的章节路径
                content=section.page_content
            )
            # 保存到父块列表中
            parent_chunks.append(parent_chunk)

            # 基于父块拆分子块
            child_chunk_list = self._child_splitter.split_documents([section])
            # 遍历获取拆分之后的每一个子块设置 parent_id 和 product_id
            for child_chunk in child_chunk_list:
                # 为子块管理 parent_id 和 product_id
                child_chunk.metadata = {
                    'parent_id': str(parent_chunk.id),
                    'product_id': product.id
                }
                # 为子块添加标题信息
                child_chunk.page_content = '\n'.join(parent_chunk.section_path) + '\n' + child_chunk.page_content

            # 将加载并处理的子块添加到子块列表中
            child_chunks.extend(child_chunk_list)

        return parent_chunks, child_chunks

    async def _save_child_chunk(self, product_id: int, child_chunks: list[Document]) -> None:
        """存储子块文档到向量数据库"""
        # 从向量数据库删除保险产品之前的旧文档向量数据
        if self._vector_store.client.has_collection(collection_name='insurance_collection'):
            self._vector_store.delete(expr=f'product_id == {product_id}')

        # 对子块文档列表进行批次划分
        child_chunk_batch = [child_chunks[i:i + 20] for i in range(0, len(child_chunks), 20)]
        # 遍历每一个批次存到向量数据库中
        for batch in child_chunk_batch:
            self._vector_store.add_documents(batch)

    async def _save_parent_chunk(self, product_id: int, parent_chunks: list[ParentChunk]) -> None:
        """存储父块数据到PG数据库"""
        async with AsyncSessionFactory() as session:
            async with session.begin():
                # 创建数据访问层对象
                parent_chunk_repository = ParentChunkRepository(session=session)
                # 删除旧的父块数据
                await parent_chunk_repository.delete_by_product_id(product_id=product_id)
                # 将最新解析的父块数据保存到PG数据库
                await parent_chunk_repository.add_all(parent_chunks)

    async def ingest_and_store(self, product: Product) -> None:
        """摄取并存储文档数据"""
        # 1. 文档加载解析和优化
        # markdown = await self._load_and_optimize(clause_name=product.clause_name)
        markdown = await self._load_and_optimize_md(clause_name=product.clause_name)
        if markdown is None:
            logger.warning('解析并优化产品文档结果为空,产品信息:%s', product)
            return
        # 2. 文档拆分(父子分块)
        parent_chunks, child_chunks = await self._chunk(markdown=markdown, product=product)
        # 3. 子块存储到向量数据库
        await self._save_child_chunk(product_id=product.id, child_chunks=child_chunks)
        # 4. 父块存储到PG数据库
        await self._save_parent_chunk(product_id=product.id, parent_chunks=parent_chunks)

    def close(self):
        """流水线运行结束之后释放资源"""
        self._mineru.close()