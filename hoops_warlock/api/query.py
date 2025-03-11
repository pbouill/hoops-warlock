from typing import Any, Iterable, Optional
from httpx import AsyncClient

from hoops_warlock.api.response import handle_response
from hoops_warlock.util.log import logger


class Filter:
    def __init__(self, key: str, values: Optional[Iterable[Any]] = None):
        self.key = key
        self.values = values
    
    def prepare_filter(self) -> str:
        f = f';{self.key}'
        if self.values:
            f += f'={",".join([str(v) for v in self.values])}'
        return f
    
    
class Query:
    def __init__(
        self, 
        base_uri: str, 
        key: Optional[str] = None, 
        filters: Optional[Iterable[Filter]] = None,
    ):
        self.base_uri = base_uri
        self.key = key
        self.filters = filters

    @property
    def uri(self):
        return self.prepare_uri(base_uri=self.base_uri, key=self.key, filters=self.filters)
    
    async def test_log(self):
        logger.debug(f'debug: {self.uri=}')
        logger.info(f'info: {self.uri=}')
        logger.warning(f'warning: {self.uri=}')
        logger.error(f'error: {self.uri=}')
        logger.critical(f'critical: {self.uri=}')
    
    async def exec(self, client: AsyncClient) -> dict:
        logger.debug(f'Querying {self.uri=}')
        resp = await client.get(self.uri, params={'format': 'json'})
        data = handle_response(resp=resp)
        return data

    @classmethod
    def prepare_uri(
        cls,
        base_uri: str,
        key: Optional[str] = None, 
        filters: Optional[Iterable[Filter]] = None,
    ) -> str:
        uri = base_uri
        if key:
            uri += f'/{key}'
        if filters:
            for f in filters:
                uri += f.prepare_filter()
        return uri
    
    @staticmethod
    def create_filter_list(filter: Filter, filters: Optional[Iterable[Filter]] = None) -> list[Filter]:
        if filters is None:
            return [filter]
        else:
            filters = list(filters)
        if not any(f.key == filter.key for f in filters):
            filters.append(filter)
            return filters
        else:
            logger.warning(f'Filter {filter.key=} already exists in {filters=}')
            return filters