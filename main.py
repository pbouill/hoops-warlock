import logging
from typing import Optional
from contextlib import asynccontextmanager

import ngrok
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware


from hoops_warlock.config import NGROK_ENDPOINT, NGROK_AUTHTOKEN, PORT, SESSION_KEY
from hoops_warlock.auth import generate_code_verifier, get_auth_url, get_token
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

@app.get("/")
async def root(request: Request):
    log_request_info(request)
    if 'token' in request.session:
        return f'You are logged in! {request.session["token"]}'
    # access_token = request.cookies.get('access_token')
    # if access_token:
    #     return f'You are logged in! {access_token}'
    return RedirectResponse(f'/authorize')


@app.get("/authorize")
async def authorize(request: Request):
    log_request_info(request)
    code_verifier = generate_code_verifier()
    request.session['code_verifier'] = code_verifier
    auth_url = get_auth_url(code_verifier=code_verifier, redirect_uri=REDIRECT_URI)
    logger.info(f'Redirecting to Yahoo login page: {auth_url}')
    logger.debug(f'{auth_url=}')
    return RedirectResponse(auth_url)

@app.get(f"/{CALLBACK_ROUTE}", response_class=HTMLResponse)
async def callback(request: Request, code: Optional[str] = None):
    log_request_info(request)
    logger.debug(f'code is: {code}')
    if not code:
        return "Authorization failed. No code received."
    code_verifier = request.session.get('code_verifier')
    if not code_verifier:
        return "Authorization failed. No code verifier found."
    token = await get_token(code=code, code_verifier=code_verifier, redirect_uri=REDIRECT_URI)
    request.session['token'] = token.model_dump()
    # response = RedirectResponse(url='/')
    # response.set_cookie('access_token', token.access_token)
    # return response
    return RedirectResponse(url='/')


if __name__ == '__main__':
    import uvicorn
    from uvicorn.config import LOGGING_CONFIG
    lc = LOGGING_CONFIG.copy()
    lc['loggers'][logger.name] = {"handlers": ["default"], 'level': 'DEBUG', 'propagate': True}
    logger.info(f'Starting server on port {PORT}')
    uvicorn.run('main:app', port=PORT, reload=True, log_level='debug', log_config=lc)