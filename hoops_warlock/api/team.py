from typing import Optional, Iterable, Self, List
from pydantic import BaseModel, field_validator

from hoops_warlock.enums import GameTypes, GameCodes, CoverageTypes, ScoringTypes, FeloTiers
from hoops_warlock.db import GameRecord
from hoops_warlock.api.base import ResourceData, Resource, Collection
from hoops_warlock.api.query import Filter, Query
from hoops_warlock.api.user import Users
from hoops_warlock.api.game import Games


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

    
    '''
    {
        'team': [
            [
                {'team_key': '454.l.55080.t.5'}, 
                {'team_id': '5'}, 
                {'name': 'P-Ratinfestation'}, 
                {'is_owned_by_current_login': 1}, 
                {'url': 'https://basketball.fantasysports.yahoo.com/nba/55080/5'}, 
                {'team_logos': [
                    {'team_logo': {
                        'size': 'large', 
                        'url': 'https://yahoofantasysports-res.cloudinary.com/image/upload/t_s192sq/fantasy-logos/6bb4f2bb6cc1ad95db14687fd16b63f2ce1451771ccc7f3837b5f1b410faffbd.jpg'
                    }}
                    ]
                }, 
                [], 
                {'waiver_priority': 9}, 
                [], 
                {'number_of_moves': 39}, 
                {'number_of_trades': 0}, 
                {'roster_adds': {
                    'coverage_type': 'week', 
                    'coverage_value': 19, 
                    'value': '0'
                }}, 
                {'clinched_playoffs': 1}, 
                {'league_scoring_type': 'headone'}, 
                [], 
                [], 
                {'has_draft_grade': 0}, 
                [], 
                [], 
                {'managers': [
                    {'manager': {
                        'manager_id': '5', 
                        'nickname': 'Paul', 
                        'guid': 'IOFY4ZWLCCQPYUTASW3WIQBTDE', 
                        'is_current_login': '1', 
                        'email': 'pbouill@gmail.com', 
                        'image_url': 'https://s.yimg.com/ag/images/default_user_profile_pic_64sq.jpg', 
                        'felo_score': '571', 
                        'felo_tier': 'bronze'
                    }}
                ]}
            ], 
            None
        ]
    }
    '''


class Teams(Collection[Team]):
    IS_AVAILABLE_FILTER = Filter(key='is_available', values=(1,))

    @classmethod
    def get_current_user_teams_query(
        cls,
        # current_user: bool = True,
        only_available: bool = True,
        filters: Optional[Iterable[Filter]] = None,
    ) -> Query:
        base_uri = Games.get_current_user_games_query(only_available=only_available).uri
        # base_uri = Users.get_current_user_query().uri #if current_user else ''
        base_uri += f'/{cls.__name__.lower()}'
        # if only_available:
        #     filters = Query.create_filter_list(filter=cls.IS_AVAILABLE_FILTER, filters=filters)
        return Query(
            base_uri=base_uri,
            filters=filters,
        )