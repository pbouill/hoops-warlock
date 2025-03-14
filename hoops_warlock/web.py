from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
import ngrok

from hoops_warlock.config import NGROK_AUTHTOKEN, NGROK_ENDPOINT, PORT, SESSION_KEY
from hoops_warlock.util.log import logger



STATIC_FILES_PATH = Path(__file__).parent / 'resources' / 'static'


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Setting up ngrok tunnel...")
    listener: ngrok.Listener = await ngrok.forward(addr=PORT, authtoken=NGROK_AUTHTOKEN, domain=NGROK_ENDPOINT)  # type: ignore
    logger.info(f'ngrok tunnel URL: {listener.url()}')
    yield
    logger.info("Tearing down ngrok tunnel...")
    await ngrok.disconnect()  # type: ignore


def configure_app(app: FastAPI):
    app.mount("/static", StaticFiles(directory=STATIC_FILES_PATH), name="static")
    app.add_middleware(SessionMiddleware, secret_key=SESSION_KEY)
    app.router.lifespan_context = lifespan

    @app.get('/favicon.ico')
    async def get_favicon():
        return FileResponse(STATIC_FILES_PATH / "favicon.ico")

