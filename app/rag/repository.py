from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import ParentChunk


class ParentChunkRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def delete_by_product_id(self, product_id: int) -> None:
        """
        根据产品id删除保险产品对应的父块内容
        :param product_id:
        :return:
        """
        await self.session.execute(
            delete(ParentChunk).where(ParentChunk.product_id == product_id)
        )

    async def add_all(self, parent_chunks: list[ParentChunk]) -> None:
        """批量新增所有的父块"""
        self.session.add_all(parent_chunks)


    async def find_by_ids(self, ids: list[str]) -> list[ParentChunk]:
        """
        根据父块id集合查询父块数据
        :param ids:
        :return:
        """
        result = await self.session.scalars(
            select(ParentChunk).where(ParentChunk.id.in_(ids))
        )
        return list(result.all())