from typing import Self, Optional, TypeVar, Any
from authlib.oauth2.rfc6749.wrappers import OAuth2Token
from authlib.integrations.base_client.errors import MissingTokenError

from hoops_warlock.enums import SessionKeys
from hoops_warlock.util.log import logger

_T = TypeVar('_T')


'''
see: https://developer.yahoo.com/oauth2/guide/flows_authcode/
'''

class AccessTokenGrant(OAuth2Token):
    def get_value_ensure_type(self, key: str, type_: type[_T]) -> _T:
        v = self.get(key)
        if isinstance(v, type_):
            return v
        try:
            return type_(v)  # type: ignore
        except Exception as e:
            raise ValueError(f'Invalid {key}: {v} ({type(v)}). {e}')

    @property
    def access_token(self) -> str:
        return self.get_value_ensure_type('access_token', str)
    
    @property
    def token_type(self) -> str:
        return self.get_value_ensure_type('token_type', str)
    
    @property
    def expires_in(self) -> int:
        return self.get_value_ensure_type('expires_in', int)
    
    @property
    def refresh_token(self) -> str:
        return self.get_value_ensure_type('refresh_token', str)
    
    @property
    def state(self) -> Optional[str]:
        try:
            return self.get_value_ensure_type('state', str)
        except Exception as e:
            return None
        
    @classmethod
    def from_session(cls, session: dict[str, Any]) -> Self:
        token_dict = session[SessionKeys.OAUTH2TOKEN]
        logger.debug(f'{token_dict=}')
        if not token_dict:
            raise MissingTokenError(f'Missing token in session.')
        t = cls.from_dict(token_dict)
        logger.debug(f'{cls}: {t}')
        return t
    
    @classmethod
    def from_dict(cls, token: dict[str, Any]) -> Self:  # method override for type hinting
        return super().from_dict(token)