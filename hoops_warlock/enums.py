from enum import StrEnum

class SessionKeys(StrEnum):
    CODE_VERIFIER = 'code_verifier'
    OAUTH2TOKEN = 'oauth2token'


class GameTypes(StrEnum):
    FULL = 'full'
    PICKEM_TEAM = 'pickem-team'
    PICKEM_GROUP = 'pickem-group'
    PICKEM_TEAM_LIST = 'pickem-team-list'


class GameCodes(StrEnum):
    MLB = 'mlb'
    NBA = 'nba'
    NFL = 'nfl'
    NHL = 'nhl'
    NCAA_MENS_MARCH_MADNESS = 'yahoops'
    NCAA_WOMENS_MARCH_MADNESS = 'whoops'

class DraftStatus(StrEnum):
    POST_DRAFT = 'postdraft'

class ScoringTypes(StrEnum):
    HEAD = 'head'
    HEADONE = 'headone'

class CoverageTypes(StrEnum):
    WEEK = 'week'

class FeloTiers(StrEnum):
    BRONZE = 'bronze'
    SILVER = 'silver'
    GOLD = 'gold'
    PLATINUM = 'platinum'