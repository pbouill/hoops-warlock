from typing import Iterable, Optional, Self, Any
from httpx import Response
from authlib.integrations.httpx_client import AsyncOAuth2Client
from pydantic import BaseModel

from hoops_warlock.errors import APIError
from hoops_warlock.enums import GameTypes, GameCodes
from hoops_warlock.db import UserRecord
from hoops_warlock.util.log import logger


'''
see: https://developer.yahoo.com/fantasysports/guide/#resources-and-collections
'''


YAHOO_API_BASE_URL = 'https://fantasysports.yahooapis.com/fantasy/v2'
YAHOO_OPENID_API_BASE_URL = 'https://api.login.yahoo.com/openid/v1'


class UserInfo(BaseModel):
    sub: str
    email: Optional[str] = None
    email_verified: Optional[bool] = None

    @classmethod
    async def from_client(cls, client: AsyncOAuth2Client) -> Self:
        url = f'{YAHOO_OPENID_API_BASE_URL}/userinfo'
        resp = await client.get(url)
        return cls.model_validate(resp.json())
    
    # def to_record(self) -> UserRecord:
    #     return UserRecord(
    #         id=self.sub,
    #         email=self.email,
    #         email_verified=self.email_verified,
    #     )


class Filter:
    def __init__(self, key: str, values: Iterable[Any]):
        self.key = key
        self.values = values
    
    def prepare_filter(self) -> str:
        return f';{self.key}={",".join([str(v) for v in self.values])}'
    
    
class Parameter:
    def __init__(self, key: Optional[str] = None, filters: Optional[Iterable[Filter]] = None):
        self.key = key
        self.filters = filters

    @property
    def uri(self):
        return self.prepare_uri(key=self.key, filters=self.filters)

    @classmethod
    def prepare_uri(cls, key: Optional[str] = None, filters: Optional[Iterable[Filter]] = None) -> str:
        uri = f'/{cls.__name__.lower()}'
        if key:
            uri += f'/{key}'
        if filters:
            for f in filters:
                uri += f.prepare_filter()
        return uri
    
    @property
    def name(self) -> str:
        return self.__class__.__name__.lower()


class Resource(Parameter):
    def get_keys_filter(self, keys: Iterable[Any]) -> Filter:
        return Filter(key=f'{self.name}__keys', values=keys)


class Collection(Parameter):
    pass


class User(Resource):
    CURRENT_USER_FILTER = Filter(key='use_login', values=(1,))

    @classmethod
    def get_current_user_uri(cls) -> str:
        return cls.prepare_uri(filters=[cls.CURRENT_USER_FILTER])


class Users(Collection):
    CURRENT_USER_FILTER = User.CURRENT_USER_FILTER

    @classmethod
    def get_current_user_uri(cls) -> str:
        return cls.prepare_uri(filters=[cls.CURRENT_USER_FILTER])



class Game(Resource):
    pass


class Games(Collection):
    IS_AVAILABLE_FILTER = Filter(key='is_available', values=(1,))

    @classmethod
    def get_game_codes_filter(cls, game_codes: Iterable[GameCodes | str]) -> Filter:
        return Filter(key='game_codes', values=game_codes)
    
    @classmethod
    def get_game_types_filter(cls, game_types: Iterable[GameTypes | int | str]) -> Filter:
        return Filter(key='game_types', values=game_types)
    
    @classmethod
    def get_seasons_filter(cls, seasons: Iterable[int | str]) -> Filter:
        return Filter(key='seasons', values=seasons)

class League(Resource):
    pass

class Leagues(Collection):
    pass
    

    

# def get_resource_uri(
#     base_uri: Optional[str] = None, 
#     resource: Optional[Resource] = None, 
#     resource_key: Optional[str] = None, 
#     filters: Optional[Iterable[Filter]] = None,
# ) -> str:
#     uri = base_uri or ''
#     if resource:
#         uri += f'/{resource.__name__}'
#         if resource_key:
#             uri += f'/{resource_key}'
#     if filters:
#         for f in filters:
#             uri += f.prepare_filter()
#     return uri

def parse_resp_json(
    resp: Response, 
    base_path: str = 'fantasy_content', 
    key_path: Optional[Iterable[str | int]] = None
) -> Any:
    data = resp.json()
    logger.debug(f'{data=}')
    if not isinstance(data, dict):
        raise ValueError(f'Invalid response. {data=} is not a dict.')
    if (err := data.get('error', None)) is not None:
        if isinstance(err, dict):
            raise APIError(err.get('description', 'Unknown error'))
        else:
            raise APIError(f'Unknown error: {err}')
    if (data := data.get(base_path)) is None:
        raise ValueError(f'Invalid response. {data=} does not contain the key {base_path}')
    if key_path is not None:
        for k in key_path:
            data = data[k]
    return data