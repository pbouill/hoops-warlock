from .base import Resource, Collection
from .user import User, Users
from .game import Game, Games
# from .league import League, Leagues
# from .team import Team, Teams
# from .player import Player, Players
# from .roster import Roster, Rosters
# from .matchup import Matchup, Matchups
# from .stat import Stat, Stats
# from .transaction import Transaction, Transactions

# from hoops_warlock.errors import APIError

YAHOO_API_BASE_URL = 'https://fantasysports.yahooapis.com/fantasy/v2'
YAHOO_CONTENT_KEY = 'fantasy_content'
YAHOO_ERROR_KEY = 'error'
YAHOO_ERROR_DESC_KEY = 'description'

ALL_RESOURCES: set[type[Resource]] = {User, Game} #, League, Team, Player, Roster, Matchup, Stat, Transaction}
ALL_COLLECTIONS: set[type[Collection]] = {Users, Games} #, Leagues, Teams, Players, Rosters, Matchups, Stats, Transactions}

def get_resource_cls(name: str) -> type[Resource]:
    for cls in ALL_RESOURCES:
        if cls.__name__.lower() == name:
            return cls
    raise KeyError(f'No {Resource} found with name {name}')

def get_collection_cls(name: str) -> type[Collection]:
    for cls in ALL_COLLECTIONS:
        if cls.__name__.lower() == name:
            return cls
    raise KeyError(f'No {Collection} found with name {name}')

def get_resource_or_collection_cls(name: str) -> type[Resource | Collection]:
    combined = ALL_RESOURCES | ALL_COLLECTIONS
    for cls in combined:
        if cls.__name__.lower() == name:
            return cls
    raise KeyError(f'No {Resource} or {Collection} found with name {name}')
