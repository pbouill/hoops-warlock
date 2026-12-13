import logging
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from authlib.integrations.base_client.errors import InvalidTokenError, MissingTokenError, OAuthError


from hoops_warlock.errors import InvalidSessionError, APIError
from hoops_warlock.agent import Agent
# from hoops_warlock.users import UserRecord
from hoops_warlock.config import NGROK_ENDPOINT, PORT
from hoops_warlock.web import configure_app
from hoops_warlock.util.log import logger


logger.setLevel(logging.DEBUG)


CALLBACK_ROUTE = "oauth2"
REDIRECT_URI = f'https://{NGROK_ENDPOINT}/{CALLBACK_ROUTE}'


app = FastAPI(debug=True)
configure_app(app)


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve the main dashboard"""
    try:
        agent = Agent.from_session(session=request.session)
        await agent.ensure_active_token()
        logger.debug(f'User is logged in. {agent=}')
        user = await agent.get_user_record()
        
        # Serve the dashboard HTML
        from pathlib import Path
        html_path = Path(__file__).parent / 'hoops_warlock' / 'resources' / 'static' / 'index.html'
        with open(html_path, 'r') as f:
            return HTMLResponse(f.read())
    except InvalidSessionError as ise:
        logger.info(f'Invalid session found. Redirecting to /authorize. {ise}')
    except InvalidTokenError as ite:
        logger.info(f'Invalid token found in session. Redirecting to /authorize. {ite}')
    except MissingTokenError as mte:
        logger.info(f'Missing token found in session. Redirecting to /authorize. {mte}')
    except OAuthError as oe:
        logger.warning(f'OAuth error. Redirecting to /authorize. {oe}')
    
    # Redirect to authorize page if not authenticated
    return RedirectResponse(f'/authorize')  

@app.get("/authorize")
async def authorize(request: Request):
    agent = Agent()
    auth_url = agent.create_authorization_url()
    agent.store_in_session(request=request)
    logger.info(f'Redirecting to Yahoo login page: {auth_url}')
    logger.debug(f'{auth_url=}')
    return RedirectResponse(auth_url)

@app.get(f"/{CALLBACK_ROUTE}", response_class=HTMLResponse)
async def callback(request: Request, code: Optional[str] = None):
    if code is not None:
        logger.debug(f'code is: {code}')
        agent = Agent.from_session(session=request.session)
        access_token = await agent.fetch_token(code=code)
        agent.store_in_session(request=request)
        logger.debug(f'{access_token=}')
    else:
        logger.error('No code received.')
    return RedirectResponse(url='/')


@app.get("/league")
async def get_league(request: Request):
    """Fetch league data for the authenticated user"""
    try:
        agent = Agent.from_session(session=request.session)
        await agent.ensure_active_token()
        
        # Query league info - Yahoo API format
        # League key format: {game_key}.l.{league_id}
        # For NBA basketball, game_key is typically 382 or 411
        # Using 382 for NBA as the most common game key
        game_key = 382  # NBA
        league_key = f'{game_key}.l.{agent.league_id}'
        
        # Use the single league resource endpoint
        league_uri = f'/league/{league_key}'
        logger.info(f'Fetching league data from {league_uri}')
        
        response = await agent.get(league_uri)
        logger.debug(f'League response status: {response.status_code}')
        logger.debug(f'League response: {response.text[:500]}')
        
        if response.status_code == 200:
            # Return JSON directly for the frontend to parse
            return JSONResponse(content=response.json())
        else:
            return JSONResponse(
                status_code=response.status_code,
                content={'error': f'API returned {response.status_code}', 'details': response.text}
            )
    except InvalidSessionError as ise:
        logger.info(f'Invalid session found. Redirecting to /authorize. {ise}')
    except InvalidTokenError as ite:
        logger.info(f'Invalid token found in session. Redirecting to /authorize. {ite}')
    except MissingTokenError as mte:
        logger.info(f'Missing token found in session. Redirecting to /authorize. {mte}')
    except OAuthError as oe:
        logger.warning(f'OAuth error. Redirecting to /authorize. {oe}')
    
    return RedirectResponse(f'/authorize')


if __name__ == '__main__':
    import uvicorn
    from uvicorn.config import LOGGING_CONFIG
    fmt = '%(asctime)s :: %(levelprefix)s%(name)s :: %(module)s.%(funcName)s:%(lineno)d - %(message)s'
    lc = LOGGING_CONFIG.copy()
    lc['loggers'][logger.name] = {"handlers": ["default"], 'level': 'DEBUG', 'propagate': True}
    lc['formatters']['default']['fmt'] = fmt
    logger.info(f'Starting server on port {PORT}')
    uvicorn.run('main:app', port=PORT, reload=True, log_level='debug', log_config=lc)