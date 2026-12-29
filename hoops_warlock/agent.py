from typing import Self, Optional, Iterable, TypeAlias, Any
import secrets
from authlib.oauth2.rfc6749.wrappers import OAuth2Token
from authlib.integrations.httpx_client import AsyncOAuth2Client
from authlib.integrations.base_client.errors import MissingTokenError, OAuthError
from httpx import Response
from fastapi import Request

from hoops_warlock.enums import SessionKeys
from hoops_warlock.errors import InvalidSessionError
from hoops_warlock import config
from hoops_warlock.config import YAHOO_CLIENT_ID, YAHOO_CLIENT_SECRET, NGROK_ENDPOINT
from hoops_warlock.auth import AccessTokenGrant
from hoops_warlock.api import YAHOO_API_BASE_URL, Game, Games, get_resource_or_collection_cls
from hoops_warlock.api.base import APIData, Collection, Resource
from hoops_warlock.api.query import Query
from hoops_warlock.api.user import UserInfo
from hoops_warlock.db import UserRecord
from hoops_warlock.util.log import logger


'''
see: https://developer.yahoo.com/fantasysports/guide/
'''


YAHOO_AUTH_BASE_URL = 'https://api.login.yahoo.com/oauth2'
YAHOO_OAUTH_AUTH_URL = f'{YAHOO_AUTH_BASE_URL}/request_auth'
YAHOO_OAUTH_ACCESS_TOKEN_URL = f'{YAHOO_AUTH_BASE_URL}/get_token'
YAHOO_REDIRECT_URI = f'https://{NGROK_ENDPOINT}/oauth2'


# ResourceNone: TypeAlias = tuple[Resource, None]
SubResource: TypeAlias = tuple[Resource, list | None]
ResourceIterTuple: TypeAlias = tuple[Resource, list[SubResource] | None]
# ResourceSubresource: TypeAlias = tuple[Resource, list[tuple[Resource, Self] | None] | None]
# ResourceIter: TypeAlias = tuple[]

class Agent:
    def __init__(
        self, 
        league_id: Optional[int] = None,
        code_verifier: Optional[str] = None,
        token: Optional[AccessTokenGrant] = None,
    ) -> None:
        # Resolved lazily so importing this module never requires Yahoo env.
        self.league_id = league_id if league_id is not None else config.YAHOO_LEAGUE_ID
        self.code_verifier = code_verifier or secrets.token_urlsafe(32)
        self.client = AsyncOAuth2Client(
            client_id=YAHOO_CLIENT_ID,
            client_secret=YAHOO_CLIENT_SECRET,
            base_url=YAHOO_API_BASE_URL,
            redirect_uri=YAHOO_REDIRECT_URI, #add redirect_URI
            token=token,
            token_endpoint=YAHOO_OAUTH_ACCESS_TOKEN_URL,
            code_challenge_method='S256',
            state=token.state if token is not None else None,
            headers={'Accept': 'application/json'},
            params={'format': 'json'},
        )

    @classmethod
    def from_session(cls, session: dict[str, Any]) -> Self:
        try:
            code_verifier = session[SessionKeys.CODE_VERIFIER]
        except KeyError as ke:
            raise InvalidSessionError(f'Invalid session. {ke}')
        try:
            access_token_grant = AccessTokenGrant.from_session(session=session)
        except MissingTokenError as mte:
            logger.debug(f'Missing token in session. {mte}')
            access_token_grant = None
        o = cls(
            code_verifier=code_verifier,
            token=access_token_grant,
        )
        logger.debug(f'{cls}: {o}')
        return o
    
    @classmethod
    def from_user(cls, user: UserRecord) -> Self:
        return cls(
            code_verifier=user.code_verifier,
            token=user.get_token(),
        )
    
    @property
    def token(self) -> Optional[AccessTokenGrant]:
        if (token := self.client.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)
    
    @property
    def state(self) -> Optional[str]:
        return self.client.state

    def store_in_session(self, request: Request):
        request.session[SessionKeys.CODE_VERIFIER] = self.code_verifier
        request.session[SessionKeys.OAUTH2TOKEN] = self.token
        
    def create_authorization_url(self, **kwargs) -> str:
        logger.debug(f'creating authorization url. {self.state=}')
        authorization_url, self.client.state = self.client.create_authorization_url(
            url=YAHOO_OAUTH_AUTH_URL,
            state=self.state,
            code_verifier=self.code_verifier,
            scope='openid fspt-r',
            **kwargs
        )
        logger.debug(f'{authorization_url=}')
        return authorization_url
    
    async def fetch_token(self, code: str) -> OAuth2Token:
        logger.debug(f'fetching token. {code=}')
        return await self.client.fetch_token(
            url=YAHOO_OAUTH_ACCESS_TOKEN_URL,
            code=code,
            code_verifier=self.code_verifier
        )
    
    async def ensure_active_token(self):
        token = self.token
        if token is None:
            raise MissingTokenError(f'Missing token.')
        await self.client.ensure_active_token(self.token)   

    async def refresh_token(self) -> OAuth2Token:
        return await self.client.refresh_token()

    async def get_user_record(self) -> UserRecord:
        try:
            user_info = await UserInfo.from_client(client=self.client)
            logger.debug(f'{user_info=}')
        except Exception as e:
            # User info endpoint may not be available with read-only scope
            # Create a minimal user record from the token's subject ID
            logger.warning(f'Could not fetch user info: {e}. Using token subject ID.')
            user_info = UserInfo(sub='unknown', email=None)
        
        logger.info(f'updating user record...')
        user_record = user_info.update_user_record()
        user_record.token = self.token
        user_record.code_verifier = self.code_verifier
        logger.info(f'UserInfo: {user_info}')
        logger.info(f'UserRecord: {user_record.to_dict()}')
        user_record.save()
        return user_record

    async def get(self, uri: str, params: Optional[dict[str, Any]] = None) -> Response:
        '''
        Convience method for testing...
        '''
        if params is None:
            params = {'format': 'json'}
        elif not 'format' in params:
            params['format'] = 'json'
        return await self.client.get(uri, params=params)
    
    async def exec_query(self, query: Query) -> dict:
        return await query.exec(client=self.client)
    
    @staticmethod
    def iter_apidata(data: dict) -> Iterable[tuple[Resource, list[ResourceIterTuple] | None]]:
        if data is None:
            return
        for k, v in data.items():
            try:
                cls = get_resource_or_collection_cls(k)
                print(f'{cls=}')
            except KeyError as ke:
                logger.warning(ke)
                continue
            if issubclass(cls, Collection):
                print(f'{cls=} is an subclass of {Collection}')
                for r, remaining_data_list in cls.iter_resource(data=v):
                    if remaining_data_list is None:
                        yield r, None
                    else:
                        subresources = []
                        for sr_dict in remaining_data_list:
                            for sr_iter in Agent.iter_apidata(data=sr_dict):
                                subresources.append(sr_iter)
                        yield r, subresources
            elif issubclass(cls, Resource):
                print(f'{cls=} is an subclass of {Resource}')
                r, remaining_data_list = cls.from_data(data=v)  # type: ignore
                subresources = None
                if isinstance(remaining_data_list, list):
                    if len(remaining_data_list) > 0:
                        subresources = []
                        for sr_dict in remaining_data_list:
                            for sr_iter in Agent.iter_apidata(data=sr_dict):
                                subresources.append(sr_iter)
                yield r, subresources
            else:
                raise ValueError(f'Invalid class. {cls=}')


    async def get_games(self, game_keys: str = 'nfl'):
        resp = await self.client.get('/games;game_keys=nfl', params={'format': 'json'})
        data = resp.json()
        return data


