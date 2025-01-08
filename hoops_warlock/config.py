import os
from dotenv import load_dotenv


load_dotenv()


YAHOO_CLIENT_ID = os.getenv('YAHOO_CLIENT_ID')
YAHOO_CLIENT_SECRET = os.getenv('YAHOO_CLIENT_SECRET')
YAHOO_APP_ID = os.getenv('YAHOO_APP_ID')
YAHOO_LEAGUE_ID = os.getenv('YAHOO_LEAGUE_ID')