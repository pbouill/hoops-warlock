import os
import secrets
import logging
from dotenv import load_dotenv

DEFAULT_PORT = 8888

load_dotenv(override=True)

YAHOO_CLIENT_ID = os.getenv('YAHOO_CLIENT_ID')
# YAHOO_CLIENT_ID = 'dj0yJmk9TWZrMU40YUJoZmxCJmQ9WVdrOVRHVkNZbUZLVEVZbWNHbzlNQT09JnM9Y29uc3VtZXJzZWNyZXQmc3Y9MCZ4PTAw' #os.getenv('YAHOO_CLIENT_ID')
# YAHOO_CLIENT_SECRET = os.getenv('YAHOO_CLIENT_SECRET')
YAHOO_APP_ID = os.getenv('YAHOO_APP_ID')
YAHOO_LEAGUE_ID = os.getenv('YAHOO_LEAGUE_ID')

NGROK_ENDPOINT = os.getenv('NGROK_ENDPOINT')
NGROK_AUTHTOKEN = os.getenv('NGROK_AUTHTOKEN')

PORT = int(os.getenv('UVICORN_PORT',DEFAULT_PORT))
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

SESSION_KEY = os.getenv('SESSION_KEY',  secrets.token_hex(32))