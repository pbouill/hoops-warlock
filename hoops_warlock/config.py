import os
from dotenv import load_dotenv


load_dotenv()


YAHOO_API_KEY = os.getenv('YAHOO_API_KEY')
YAHOO_API_SECRET = os.getenv('YAHOO_API_SECRET')
YAHOO_LEAGUE_ID = os.getenv('YAHOO_LEAGUE_ID')