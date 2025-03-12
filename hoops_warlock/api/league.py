from typing import Optional, Iterable
from datetime import datetime

from hoops_warlock.enums import GameTypes, GameCodes, DraftStatus, ScoringTypes
from hoops_warlock.db import LeagueRecord
from hoops_warlock.api.base import Resource, Collection
from hoops_warlock.api.query import Filter, Query
from hoops_warlock.api.user import Users


class League(Resource):
    league_key: str
    league_id: int
    name: str
    url: str
    draft_status: DraftStatus
    num_teams: int
    edit_key: int
    weekly_deadline: datetime
    league_update_timestamp: datetime
    scoring_type: ScoringTypes
    current_week: int
    start_week: int
    end_week: int
    is_finished: bool

    def save(self) -> LeagueRecord:
        return LeagueRecord.create_or_update_from_model(id=self.league_key, model=self)
    

class Leagues(Collection[League]):
    @classmethod
    def get_current_user_leagues_query(
        cls,
        # current_user: bool = True,
        # only_available: bool = True,
        filters: Optional[Iterable[Filter]] = None,
    ) -> Query:
        # base_uri = Users.get_current_user_query().uri #if current_user else ''
        base_uri = f'/{cls.__name__.lower()}'
        # if only_available:
        #     filters = Query.create_filter_list(filter=cls.IS_AVAILABLE_FILTER, filters=filters)
        return Query(
            base_uri=base_uri,
            filters=filters,
        )