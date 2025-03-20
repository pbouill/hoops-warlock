from typing import Optional, Iterable, List

from hoops_warlock.enums import CoverageTypes, ScoringTypes, FeloTiers
from hoops_warlock.db import TeamRecord, ManagerRecord, TeamManagers
from hoops_warlock.api.base import ResourceData, Resource, Collection
from hoops_warlock.api.query import Filter, Query
from hoops_warlock.api.game import Games
from hoops_warlock.util.log import logger


class TeamLogo(ResourceData):
    size: str
    url: str

class Manager(ResourceData):
    manager_id: int
    guid: str
    nickname: str
    is_current_login: bool
    email: str
    image_url: str
    felo_score: int
    felo_tier: FeloTiers
    league_key: Optional[str] = None

    def update_manager_record(self, league_key: str) -> ManagerRecord:
        self.league_key = league_key
        return ManagerRecord.create_or_update_from_model(primary_key=(self.guid, self.league_key), model=self)

class RosterAdds(ResourceData):
    coverage_type: CoverageTypes
    coverage_value: int
    value: str

class Team(Resource):
    team_key: str
    team_id: int
    name: str
    url: str
    team_logos: List[TeamLogo]
    waiver_priority: int
    number_of_moves: int
    number_of_trades: int
    roster_adds: RosterAdds
    clinched_playoffs: bool
    league_scoring_type: ScoringTypes
    has_draft_grade: bool
    managers: List[Manager]

    def update_team_record(self) -> TeamRecord:
        tr = TeamRecord.create_or_update_from_model(primary_key=self.team_key, model=self)
        league_key = tr.league_key
        tr.save()
        for m in self.managers:
            m.update_manager_record(league_key=league_key)
            tm = TeamManagers.from_primary_key(primary_key=(m.guid, self.team_key))
            tm.save()
            logger.debug(f'{tm=}')
        return tr


class Teams(Collection[Team]):
    @classmethod
    def get_current_user_teams_query(
        cls,
        only_available: bool = True,
        filters: Optional[Iterable[Filter]] = None,
    ) -> Query:
        base_uri = Games.get_current_user_games_query(only_available=only_available).uri
        base_uri += f'/{cls.__name__.lower()}'
        return Query(
            base_uri=base_uri,
            filters=filters,
        )