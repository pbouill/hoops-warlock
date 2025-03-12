from typing import Optional, Iterable, AsyncIterator
from httpx import AsyncClient

from hoops_warlock.enums import GameTypes, GameCodes
from hoops_warlock.db import GameRecord
from hoops_warlock.api.base import Resource, Collection
from hoops_warlock.api.query import Filter, Query
from hoops_warlock.api.user import Users
from hoops_warlock.util.log import logger


class Game(Resource):
    game_key: int
    game_id: int
    name: str
    code: GameCodes
    type: GameTypes
    url: str
    season: int
    is_registration_over: bool
    is_game_over: bool
    is_offseason: bool

    def save(self) -> GameRecord:
        return GameRecord.create_or_update_from_model(id=self.game_id, model=self)
        


class Games(Collection[Game]):
    IS_AVAILABLE_FILTER = Filter(key='is_available', values=(1,))

    @classmethod
    def get_current_user_games_query(
        cls,
        current_user: bool = True,
        only_available: bool = True,
        filters: Optional[Iterable[Filter]] = None,
    ) -> Query:
        base_uri = Users.get_current_user_query().uri if current_user else ''
        base_uri += f'/{cls.__name__.lower()}'
        if only_available:
            filters = Query.create_filter_list(filter=cls.IS_AVAILABLE_FILTER, filters=filters)
        return Query(
            base_uri=base_uri,
            filters=filters,
        )