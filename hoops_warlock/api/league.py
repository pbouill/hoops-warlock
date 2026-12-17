from typing import Optional, Iterable
from datetime import datetime, date

from hoops_warlock.enums import GameTypes, GameCodes, DraftStatus, ScoringTypes
from hoops_warlock.db import LeagueRecord
from hoops_warlock.api.base import Resource, Collection
from hoops_warlock.api.query import Filter, Query
from hoops_warlock.api.user import Users


'''
https://developer.yahoo.com/fantasysports/guide/#leagues-collection
'''


class League(Resource):
    league_key: str
    league_id: int
    name: str
    url: str
    draft_status: DraftStatus
    num_teams: int
    edit_key: date
    league_update_timestamp: datetime
    scoring_type: ScoringTypes
    current_week: int
    start_week: int
    end_week: int
    is_finished: bool
    weekly_deadline: Optional[str] = None

    def update_league_record(self) -> LeagueRecord:
        return LeagueRecord.create_or_update_from_model(primary_key=self.league_key, model=self)
    
    @classmethod
    def get_league_query(
        cls,
        league_key: str,
        filters: Optional[Iterable[Filter]] = None,
    ) -> Query:
        base_uri = f'/{cls.__name__.lower()}'
        return Query(
            base_uri=base_uri,
            key=league_key,
            filters=filters
        )
    

class Leagues(Collection[League]):
    pass