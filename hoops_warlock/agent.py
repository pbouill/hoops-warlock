from typing import Self, Optional, Iterable, Any
import secrets
from authlib.oauth2.rfc6749.wrappers import OAuth2Token
from authlib.integrations.httpx_client import AsyncOAuth2Client
from authlib.integrations.base_client.errors import MissingTokenError
from httpx import Response
from fastapi import Request

from hoops_warlock.errors import InvalidSessionError
from hoops_warlock.config import YAHOO_CLIENT_ID, NGROK_ENDPOINT, YAHOO_LEAGUE_ID
from hoops_warlock.auth import AccessTokenGrant
from hoops_warlock.enums import SessionKeys
from hoops_warlock.db import User
# from hoops_warlock.db import Users, session
from hoops_warlock.util.log import logger


'''
see: https://developer.yahoo.com/fantasysports/guide/
'''

YAHOO_API_BASE_URL = 'https://fantasysports.yahooapis.com/fantasy/v2'
YAHOO_AUTH_BASE_URL = 'https://api.login.yahoo.com/oauth2'
YAHOO_OAUTH_AUTH_URL = f'{YAHOO_AUTH_BASE_URL}/request_auth'
YAHOO_OAUTH_ACCESS_TOKEN_URL = f'{YAHOO_AUTH_BASE_URL}/get_token'
YAHOO_REDIRECT_URI = f'https://{NGROK_ENDPOINT}/oauth2'


class Agent:
    def __init__(
        self, 
        league_id: int = YAHOO_LEAGUE_ID,
        code_verifier: Optional[str] = None,
        token: Optional[AccessTokenGrant] = None,
    ) -> None:
        self.league_id = league_id
        self.code_verifier = code_verifier or secrets.token_urlsafe(32)
        self.oauth = AsyncOAuth2Client(
            client_id=YAHOO_CLIENT_ID,
            base_url=YAHOO_API_BASE_URL,
            redirect_uri=YAHOO_REDIRECT_URI, #add redirect_URI
            token=token,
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
    def from_user(cls, user: User) -> Self:
        return cls(
            code_verifier=user.code_verifier,
            token=user.get_token(),
        )
    
    @property
    def token(self) -> Optional[AccessTokenGrant]:
        if (token := self.oauth.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)
    
    @property
    def state(self) -> Optional[str]:
        return self.oauth.state

    def store_in_session(self, request: Request):
        request.session[SessionKeys.CODE_VERIFIER] = self.code_verifier
        request.session[SessionKeys.OAUTH2TOKEN] = self.token
        

    def create_authorization_url(self, **kwargs) -> str:
        logger.debug(f'creating authorization url. {self.state=}')
        authorization_url, self.oauth.state = self.oauth.create_authorization_url(
            url=YAHOO_OAUTH_AUTH_URL,
            state=self.state,
            code_verifier=self.code_verifier,
            scope='email',
            **kwargs
        )
        return authorization_url
    
    async def fetch_token(self, code: str) -> OAuth2Token:
        logger.debug(f'fetching token. {code=}')
        return await self.oauth.fetch_token(
            url=YAHOO_OAUTH_ACCESS_TOKEN_URL,
            code=code,
            code_verifier=self.code_verifier
        )
    
    async def ensure_active_token(self):
        token = self.token
        logger.debug(f'ensuring active token. {token=}')
        if token is None:
            raise MissingTokenError(f'Missing token.')
        await self.oauth.ensure_active_token(self.token)
        logger.debug(f'token is active. {self.oauth.token=}')

    
    def parse_resp_json(
        self, 
        resp: Response, 
        base_path: str = 'fantasy_content', 
        key_path: Optional[Iterable[str | int]] = None
    ) -> Any:
        data = resp.json()
        logger.debug(f'{data=}')
        if not isinstance(data, dict):
            raise ValueError(f'Invalid response. {data=} is not a dict.')
        if (data := data.get(base_path)) is None:
            raise ValueError(f'Invalid response. {data=} does not contain the key {base_path}')
        if key_path is not None:
            for k in key_path:
                data = data[k]
        return data


    async def get_user_guid(self):
        resp = await self.oauth.get('/users;use_login=1', params={'format': 'json'})
        guid = self.parse_resp_json(resp, key_path=('users', '0', 'user', 0, 'guid'))
        return guid

