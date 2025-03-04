from typing import Optional
import secrets
import hashlib
import base64
import httpx
from urllib.parse import urlencode
from pydantic import BaseModel, Field

from hoops_warlock.config import YAHOO_CLIENT_ID, NGROK_ENDPOINT
from hoops_warlock.util.log import logger


'''
see: https://developer.yahoo.com/oauth2/guide/flows_authcode/
'''


YAHOO_AUTH_BASE_URL = 'https://api.login.yahoo.com/oauth2'
YAHOO_AUTH_URL = f'{YAHOO_AUTH_BASE_URL}/request_auth'
YAHOO_TOKEN_URL = f'{YAHOO_AUTH_BASE_URL}/get_token'


class Token(BaseModel):
    access_token: str = Field(..., description='Yahoo access token')
    token_type: str = Field(..., description='Token type (e.g. "bearer")')
    expires_in: int = Field(..., description='Token expiration time in seconds')
    refresh_token: str = Field(..., description='Yahoo refresh token')
    state: Optional[str] = Field(None, description='State parameter returned by Yahoo')


def generate_code_verifier(length: int = 128) -> str:
    return secrets.token_urlsafe(length)

def generate_code_challenge(code_verifier: str) -> str:
    v = hashlib.sha256(code_verifier.encode('ascii')).digest()
    code_challenge = base64.urlsafe_b64encode(v).rstrip(b'=').decode('ascii')
    return code_challenge


def get_auth_url(code_verifier: str, redirect_uri: str = 'oob') -> str:
    '''
    see: https://developer.yahoo.com/oauth2/guide/flows_authcode/#step-2-get-an-authorization-url-and-authorize-access
    '''
    code_challenge = generate_code_challenge(code_verifier)

    params = {
        "client_id": YAHOO_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    url = f'{YAHOO_AUTH_URL}?{urlencode(params)}'
    logger.info(f'url: {url}')
    print(f'url1: {url}')
    print(f'url2: {YAHOO_AUTH_URL}?client_id={YAHOO_CLIENT_ID}&redirect_uri={redirect_uri}&response_type=code')
    return url

async def get_token(code: str, code_verifier: str, redirect_uri: str = 'oob') -> Token:
    '''
    see: https://developer.yahoo.com/oauth2/guide/flows_authcode/#refresh-token-label
    '''

    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": YAHOO_CLIENT_ID,
        "code_verifier": code_verifier
    }
    async with httpx.AsyncClient() as client:
       resp = await client.post(url=YAHOO_TOKEN_URL, data=data)
    resp_data = resp.json()
    print(f'resp_data: {resp_data}')
    return Token(**resp_data)





