'''
Use the yahoo fantasy api package to allow interface to the user's fantasy basketball team
'''

import yahoo_fantasy_api as yfa  # type: ignore
import yahoo_oauth as yo  # type: ignore
import requests
import json

from hoops_warlock.config import YAHOO_API_KEY, YAHOO_API_SECRET, YAHOO_LEAGUE_ID


oauth2 = yo.OAuth2(consumer_key=YAHOO_API_KEY, consumer_secret=YAHOO_API_SECRET)


if __name__ == '__main__':
    league = yfa.League(oauth2, 'nba', YAHOO_LEAGUE_ID)

