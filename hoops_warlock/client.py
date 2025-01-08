'''
Use the yahoo fantasy api package to allow interface to the user's fantasy basketball team
# generate API key and secret from YDN:
    https://developer.yahoo.com/apps/create/
'''

from requests_oauthlib import OAuth2Session
from oauthlib.oauth2 import BackendApplicationClient

import yahoo_fantasy_api as yfa  # type: ignore

from hoops_warlock.config import YAHOO_CLIENT_ID, YAHOO_CLIENT_SECRET, YAHOO_APP_ID, YAHOO_LEAGUE_ID

client = client=BackendApplicationClient(client_id=YAHOO_CLIENT_ID)
# print(f'client: {client}')
oauth2 = OAuth2Session(client_id=YAHOO_CLIENT_ID, client=client)
print(f'oauth2: {oauth2}')
token = oauth2.fetch_token(
    token_url='https://api.login.yahoo.com/oauth2/get_token', 
    client_secret=YAHOO_CLIENT_SECRET,
    # include_client_id=True,
)
print(f'token: {token}')


if __name__ == '__main__':
    league = yfa.League(oauth2, 'nba', YAHOO_LEAGUE_ID)

