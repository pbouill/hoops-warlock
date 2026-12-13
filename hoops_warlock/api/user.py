from typing import Optional, Self, Any
from pydantic import BaseModel
from httpx import AsyncClient

from hoops_warlock.db import UserRecord
from hoops_warlock.api.base import Resource, Collection
from hoops_warlock.api.query import Filter, Query
# from hoops_warlock.api.game import Game, Games
from hoops_warlock.util.log import logger


YAHOO_OPENID_API_BASE_URL = 'https://api.login.yahoo.com/openid/v1'


class UserInfo(BaseModel):
    sub: str
    email: Optional[str] = None
    email_verified: Optional[bool] = None

    @classmethod
    async def from_client(cls, client: AsyncClient) -> Self:
        url = f'{YAHOO_OPENID_API_BASE_URL}/userinfo'
        logger.debug(f'Fetching user info from {url}')
        resp = await client.get(url)
        logger.debug(f'User info response status: {resp.status_code}')
        logger.debug(f'User info response body: {resp.text[:200]}')
        return cls.model_validate(resp.json())
    
    def get_user_record(self) -> UserRecord:
        return UserRecord.from_primary_key(primary_key=self.sub)
    
    def update_user_record(self) -> UserRecord:
        return UserRecord.create_or_update_from_model(
            primary_key=self.sub,
            model=self,
        )
    

class User(Resource):
    guid: str

    def get_user_record(self) -> UserRecord:
        return UserRecord.from_primary_key(primary_key=self.guid)


class Users(Collection[User]):
    CURRENT_USER_FILTER = Filter(key='use_login', values=(1,))

    @classmethod
    def get_current_user_query(cls) -> Query:
        return Query(
            base_uri=f'/{cls.__name__.lower()}',
            filters=[cls.CURRENT_USER_FILTER],
        )

    @classmethod
    async def get_current_user(cls, client: AsyncClient) -> User:
        logger.debug(f'getting current user')
        data: dict = await cls.get_current_user_query().exec(client=client)
        print(f'{cls.__name__} {data=}')
        for u in cls.iter_resource(data=data):
            return u[0]
        raise ValueError('No user found.')