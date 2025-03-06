import logging
from typing import Optional
from contextlib import asynccontextmanager

import ngrok
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from authlib.integrations.base_client.errors import InvalidTokenError, MissingTokenError
from starlette.middleware.sessions import SessionMiddleware

from hoops_warlock.errors import InvalidSessionError
from hoops_warlock.agent import Agent
from hoops_warlock.users import User, get_user_by_id, update_user
from hoops_warlock.config import NGROK_ENDPOINT, NGROK_AUTHTOKEN, PORT, SESSION_KEY
from hoops_warlock.util.log import logger


logger.setLevel(logging.DEBUG)


CALLBACK_ROUTE = "oauth2"
REDIRECT_URI = f'https://{NGROK_ENDPOINT}/{CALLBACK_ROUTE}'


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Setting up ngrok tunnel...")
    listener: ngrok.Listener = await ngrok.forward(addr=PORT, authtoken=NGROK_AUTHTOKEN, domain=NGROK_ENDPOINT)  # type: ignore
    logger.info(f'ngrok tunnel URL: {listener.url()}')
    yield
    logger.info("Tearing down ngrok tunnel...")
    await ngrok.disconnect()  # type: ignore


app = FastAPI(lifespan=lifespan, debug=True)
app.add_middleware(SessionMiddleware, secret_key=SESSION_KEY)

def log_request_info(request: Request):
    logger.debug(f'query params: {request.query_params}')
    logger.debug(f'headers: {request.headers}')
    logger.debug(f'cookies: {request.cookies}')
    logger.debug('session:\n'+'\n'.join(f'  {k}: {v}' for k, v in request.session.items()))

@app.get("/")
async def root(request: Request):
    log_request_info(request)

    try:
        agent = Agent.from_session(session=request.session)
        await agent.ensure_active_token()
        logger.debug(f'User is logged in. {agent=}')
        guid = await agent.get_user_guid()
        user = User(id=guid, token=agent.token, code_verifier=agent.code_verifier)
        user.save()
        return user.id
    except InvalidSessionError as ise:
        logger.info(f'Invalid session found. Redirecting to /authorize. {ise}')
    except InvalidTokenError as ite:
        logger.info(f'Invalid token found in session. Redirecting to /authorize. {ite}')
    except MissingTokenError as mte:
        logger.info(f'Missing token found in session. Redirecting to /authorize. {mte}')
    return RedirectResponse(f'/authorize')  

@app.get("/authorize")
async def authorize(request: Request):
    log_request_info(request)
    agent = Agent()
    auth_url = agent.create_authorization_url()
    agent.store_in_session(request=request)
    logger.info(f'Redirecting to Yahoo login page: {auth_url}')
    logger.debug(f'{auth_url=}')
    return RedirectResponse(auth_url)

@app.get(f"/{CALLBACK_ROUTE}", response_class=HTMLResponse)
async def callback(request: Request, code: Optional[str] = None):
    log_request_info(request)
    if code is not None:
        logger.debug(f'code is: {code}')
        agent = Agent.from_session(session=request.session)
        access_token = await agent.fetch_token(code=code)
        agent.store_in_session(request=request)
        logger.debug(f'{access_token=}')
    else:
        logger.error('No code received.')
    return RedirectResponse(url='/')


if __name__ == '__main__':
    import uvicorn
    from uvicorn.config import LOGGING_CONFIG
    fmt = '%(asctime)s :: %(levelprefix)s%(name)s :: %(module)s.%(funcName)s:%(lineno)d - %(message)s'
    lc = LOGGING_CONFIG.copy()
    lc['loggers'][logger.name] = {"handlers": ["default"], 'level': 'DEBUG', 'propagate': True}
    lc['formatters']['default']['fmt'] = fmt
    logger.info(f'Starting server on port {PORT}')
    uvicorn.run('main:app', port=PORT, reload=True, log_level='debug', log_config=lc)