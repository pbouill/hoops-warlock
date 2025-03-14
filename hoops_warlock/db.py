from __future__ import annotations
from abc import abstractmethod
from typing import Optional, Self, ClassVar, Any
from datetime import datetime, timezone
import re
import inspect
from pydantic import BaseModel
from sqlalchemy import (
    String,
    Boolean,
    Integer,
    DateTime,
    JSON,
    ForeignKey,
    Index,
    create_engine,
)
from sqlalchemy.orm import (
    sessionmaker, 
    DeclarativeBase, 
    Mapped, 
    MappedSQLExpression,
    Synonym,
    column_property,
    mapped_column, 
    relationship,
    validates,
    synonym,
)
from sqlalchemy.orm.properties import SynonymProperty
from sqlalchemy.orm.attributes import QueryableAttribute, create_proxied_attribute
from sqlalchemy.ext.hybrid import hybrid_property

from hoops_warlock.auth import AccessTokenGrant
from hoops_warlock.enums import GameTypes, GameCodes, DraftStatus, ScoringTypes, FeloTiers
from hoops_warlock.util.find import find_key
from hoops_warlock.util.log import logger


DB_URL = 'sqlite:///./app.db'

engine = create_engine(DB_URL, echo=True, connect_args={'check_same_thread': False})
SessionLocal = sessionmaker(bind=engine)
session = SessionLocal()

def get_utc_timestamp() -> datetime:
    return datetime.now(timezone.utc)

class Base(DeclarativeBase):
    __abstract__ = True

    created_at: Mapped[datetime] = mapped_column(DateTime, doc='Creation timestamp', default=get_utc_timestamp)
    updated_at: Mapped[datetime] = mapped_column(DateTime, doc='Last update timestamp', default=get_utc_timestamp, onupdate=get_utc_timestamp)

    def save(self) -> Self:
        if self not in session:
            session.add(self)
        else:
            session.merge(self)
        session.commit()
        session.refresh(self)
        return self
    
    @classmethod
    def get_column_names(cls) -> list[str]:
        return cls.__table__.columns.keys()
    
    @classmethod
    def from_dict(cls, data: dict) -> Self:
        d = data.copy() 
        kwargs = {}
        for k in cls.get_column_names():
            if k in d:
                kwargs[k] = d.pop(k)
        if d:
            logger.debug(f'Unused keys: {d}')
        if (o := session.query(cls).filter_by(**kwargs).first()) is not None:
            return o
        return cls(**kwargs)
    
    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.get_column_names()}
    
    @classmethod
    def get_synonyms(cls) -> dict[str, list[str]]:
        syn_dict: dict[str,list[str]] = {}
        for a, v in inspect.getmembers(cls):
            if isinstance(v, QueryableAttribute):
                if (o := getattr(v, 'original_property', None)) is not None:
                    if isinstance(o, Synonym):
                        if not o.name in syn_dict:
                            syn_dict[o.name] = []
                        syn_dict[o.name].append(a) 
        return syn_dict
    
    @hybrid_property
    @abstractmethod
    def primary_key(self) -> Any:
        k = tuple(getattr(self, column.name) for column in self.__table__.primary_key)
        return k[0] if len(k) == 1 else k
    
    @classmethod
    def get_by_primary_key(cls, primary_key: Any) -> Optional[Self]:
        return session.get(cls, primary_key)
    

    @classmethod
    def from_primary_key(cls, primary_key: Any) -> Self:
        logger.debug(f'Fetching or creating instance of {cls} from primary key {primary_key=}')
        if (o := cls.get_by_primary_key(primary_key)) is not None:
            return o
        else:
            pkn = [c.name for c in  cls.__table__.primary_key]
            if len(pkn) == 1:
                kwargs = {pkn[0]: primary_key}
            elif len(pkn) != len(primary_key):
                raise ValueError(f'Invalid primary key {primary_key=}')
            else:
                kwargs = dict(zip(pkn, primary_key))
            logger.info(f'creating a new instance of {cls} with {kwargs=}')
            return cls(**kwargs)
    
    @classmethod
    def create_or_update_from_model(cls, primary_key: Any, model: BaseModel, column_name_map: Optional[dict[str, str]] = None) -> Self:
        logger.info(f'creating or updating user record: {primary_key=} {model=}')
        if (o := cls.get_by_primary_key(primary_key=primary_key)) is not None:
            o.update_from_model(model=model, column_name_map=column_name_map)
        else:
            column_dict, pk = cls.model_to_column_dict(model=model, column_name_map=column_name_map)
            logger.info(f'{column_dict=} {pk=}')
            if pk:
                column_dict |= pk
            logger.info(f'creating a new instance of {cls} with {column_dict=}')
            o = cls(**column_dict)
        return o
    
    @classmethod
    def model_to_column_dict(
        cls, 
        model: BaseModel,
        column_name_map: Optional[dict[str, str]] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        '''
        returns a tuple of the column value and the primary key dictionairies
        '''
        pk_dict = {}
        column_dict = {}
        column_name_map = column_name_map or {}
        d = model.model_dump()
        sm = cls.get_synonyms()
        logger.info(f'{sm=}')
        for n, c in cls.__table__.columns.items():
            v = None
            a = column_name_map.get(n, n)
            if a in d:
                v = d[a]
            elif (syn_list := sm.get(n, None)) is not None:
                for k in d:
                    if k in syn_list:
                        v = d[k]
                        break
            if v is None:
                continue
            if c.primary_key:
                pk_dict[n] = v
            else:
                column_dict[n] = v
        return column_dict, pk_dict

    def update_from_model(
        self, 
        model: BaseModel, 
        column_name_map: Optional[dict[str, str]] = None
    ) -> Self:
        column_dict, _ = self.model_to_column_dict(model=model, column_name_map=column_name_map)
        for k, v in column_dict.items():
            setattr(self, k, v)
        return self.save()

class KeyedBase(Base):
    __abstract__ = True
    id: Synonym
    # _id_alias: MappedSQLExpression

    KEY_GROUP_ATTR_REGEX: ClassVar[str] = r'\{(\w+)\}'
    KEY_GROUP_SEPARATOR: ClassVar[str] = '.'
    KEY_FORMAT: ClassVar[str]

    # @hybrid_property
    # def id(self) -> Any:
    #     return self._id_alias
    
    # @id.setter
    # def id(self, value: Any):
    #     self._id_alias = value

    @validates('id')
    def validate_id(self, key, value) -> Any:
        self.parse_key(value)
        return value

    @classmethod
    def parse_key(cls, key: str) -> dict[str, Any]:
        key_items = key.split(cls.KEY_GROUP_SEPARATOR)
        key_format_items = cls.KEY_FORMAT.split(cls.KEY_GROUP_SEPARATOR)
        if len(key_items) != (expected_len := len(key_format_items)):
            raise ValueError(f'Invalid key format (mismatched lengths): {key=} {cls.KEY_FORMAT=}. Expected {expected_len=}')
        
        key_dict = {}

        for key_item, key_format_item in zip(key_items, key_format_items):
            if (m := re.match(cls.KEY_GROUP_ATTR_REGEX, key_format_item)) is not None:
                key_dict[m.group(1)] = key_item
            elif key_item != key_format_item:
                raise ValueError(f'Invalid key {key=}. Non-substitution value {key_item=} != {key_format_item=}')
        return key_dict
    
    def get_key_dict(self) -> dict[str, Any]:
        return self.parse_key(self.primary_key)
    
    @classmethod
    def dict_to_key(cls, key_dict: dict[str, Any]) -> str:
        return cls.KEY_FORMAT.format(**key_dict)

class UserRecord(Base):
    __tablename__ = 'users'

    # index/key columns
    guid: Mapped[str] = mapped_column(String, primary_key=True, doc='User GUID')
    sub = synonym('guid')
    # columns
    
    email: Mapped[Optional[str]] = mapped_column(String, doc='User email')
    email_verified: Mapped[Optional[bool]] = mapped_column(Boolean, doc='User email verified')
    token: Mapped[Optional[dict]] = mapped_column(JSON, doc='OAuth2 token json')
    code_verifier: Mapped[Optional[str]] = mapped_column(String, doc='OAuth2 code verifier')

    # relationships
    # leagues: Mapped[list[LeagueRecord]] = relationship()
    # managers: Mapped[list[ManagerRecord]] = relationship()

    def get_token(self) -> Optional[AccessTokenGrant]:
        if (token := self.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)


class GameRecord(KeyedBase):
    __tablename__ = 'games'

    KEY_FORMAT = '{game_key}'

    # index columns
    game_key: Mapped[str] = mapped_column(String, primary_key=True, doc='Game key')
    id = synonym('game_key')
    # _id_alias = column_property(game_key, doc='Game key alias')

    # columns
    name: Mapped[str] = mapped_column(String, doc='Game name')
    code: Mapped[GameCodes] = mapped_column(String, doc='Game code')
    type: Mapped[GameTypes] = mapped_column(String, doc='Game type')
    url: Mapped[str] = mapped_column(String, doc='Game url')
    season: Mapped[int] = mapped_column(Integer, doc='Game season')
    is_registration_over: Mapped[bool] = mapped_column(Boolean, doc='Is registration over')
    is_game_over: Mapped[bool] = mapped_column(Boolean, doc='Is game over')
    is_offseason: Mapped[bool] = mapped_column(Boolean, doc='Is offseason')

    #relationships
    # leagues: Mapped[list[LeagueRecord]] = relationship(back_populates='game')


class LeagueRecord(KeyedBase):
    __tablename__ = 'leagues'

    KEY_FORMAT = '{game_id}.l.{league_id}'

    # index columns
    league_key: Mapped[str] = mapped_column(String, primary_key=True, doc='League key')
    id = synonym('league_key')
    # game_id: Mapped[int] = mapped_column(Integer, ForeignKey('games.id'), doc='Game ID')
    # league_id: Mapped[int] = mapped_column(Integer, doc='League ID')

    # columns
    name: Mapped[str] = mapped_column(String, doc='League name')
    url: Mapped[str] = mapped_column(String, doc='League url')
    draft_status: Mapped[DraftStatus] = mapped_column(String, doc='Draft status')
    num_teams: Mapped[int] = mapped_column(Integer, doc='Number of teams')
    edit_key: Mapped[int] = mapped_column(Integer, doc='Edit key')
    weekly_deadline: Mapped[datetime] = mapped_column(DateTime, doc='Weekly deadline')
    league_update_timestamp: Mapped[datetime] = mapped_column(DateTime, doc='League update timestamp')
    scoring_type: Mapped[ScoringTypes] = mapped_column(String, doc='Scoring type')
    current_week: Mapped[int] = mapped_column(Integer, doc='Current week')
    start_week: Mapped[int] = mapped_column(Integer, doc='Start week')
    end_week: Mapped[int] = mapped_column(Integer, doc='End week')
    is_finished: Mapped[bool] = mapped_column(Boolean, doc='Is finished')


    @hybrid_property
    def game_id(self) -> int:
        if (v := self.get_key_dict().get('game_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)
    
    @hybrid_property
    def league_id(self) -> int:
        if (v := self.get_key_dict().get('league_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)

    # relationships
    # game: Mapped[GameRecord] = relationship(back_populates='leagues')
    # teams: Mapped[list[TeamRecord]] = relationship(back_populates='league')

    # __table_args__ = (
    #     Index('ix_league_game_id_league_id', 'game_id', 'league_id', unique=True),
    # )

    # @classmethod
    # def get_by_game_id_league_id(cls, game_id: int, league_id: int) -> Optional[LeagueRecord]:
    #     return session.query(cls).filter(cls.game_id == game_id, cls.league_id == league_id).first()
    
    # @classmethod
    # def from_game_id_league_id(cls, game_id: int, league_id: int) -> LeagueRecord:
    #     if (o := cls.get_by_game_id_league_id(game_id=game_id, league_id=league_id)) is not None:
    #         return o
    #     else:
    #         return cls(game_id=game_id, league_id=league_id)
    

class TeamRecord(KeyedBase):
    __tablename__ = 'teams'

    KEY_FORMAT = '{game_id}.l.{league_id}.t.{team_id}'

    # index/key columns
    team_key: Mapped[str] = mapped_column(String, primary_key=True, doc='Team key')
    id = synonym('team_key')
    # game_id: Mapped[int] = mapped_column(Integer, ForeignKey('games.id'), doc='Game ID')
    # league_id: Mapped[int] = mapped_column(Integer, ForeignKey('leagues.'), doc='League ID')
    # team_id: Mapped[int] = mapped_column(Integer, doc='Team ID')

    # columns
    name: Mapped[str] = mapped_column(String, doc='Team name')
    url: Mapped[str] = mapped_column(String, doc='Team url')
    team_logo: Mapped[dict] = mapped_column(String, doc='Team logo')
    waiver_priority: Mapped[int] = mapped_column(Integer, doc='Waiver priority')
    number_of_moves: Mapped[int] = mapped_column(Integer, doc='Number of moves')
    number_of_trades: Mapped[int] = mapped_column(Integer, doc='Number of trades')
    roster_adds: Mapped[dict] = mapped_column(JSON, doc='Roster adds')
    clinched_playoffs: Mapped[bool] = mapped_column(Boolean, doc='Clinched playoffs')
    league_scoring_type: Mapped[ScoringTypes] = mapped_column(String, doc='League scoring type')
    has_draft_grade: Mapped[bool] = mapped_column(Boolean, doc='Has draft grade')
    # managers: Mapped[dict] = mapped_column(JSON, doc='Managers')

    # relationships
    # game: Mapped[GameRecord] = relationship()
    # league: Mapped[LeagueRecord] = relationship(back_populates='teams')
    # managers: Mapped[list[ManagerRecord]] = relationship()

    # index
    # __table_args__ = (
    #     Index('ix_team_game_id_league_id_team_id', 'game_id', 'league_id', 'team_id', unique=True),
    # )

    '''
    team_key='454.l.55080.t.5' team_id=5 name='P-Ratinfestation' url='https://basketball.fantasysports.yahoo.com/nba/55080/5' team_logos=[TeamLogo(size='large', url='https://yahoofantasysports-res.cloudinary.com/image/upload/t_s192sq/fantasy-logos/6bb4f2bb6cc1ad95db14687fd16b63f2ce1451771ccc7f3837b5f1b410faffbd.jpg')] waiver_priority=9 number_of_moves=39 number_of_trades=0 roster_adds=RosterAdds(coverage_type=<CoverageTypes.WEEK: 'week'>, coverage_value=19, value='0') clinched_playoffs=True league_scoring_type=<ScoringTypes.HEADONE: 'headone'> has_draft_grade=False managers=[Manager(manager_id=5, guid='IOFY4ZWLCCQPYUTASW3WIQBTDE', nickname='Paul', is_current_login=True, email='pbouill@gmail.com', image_url='https://s.yimg.com/ag/images/default_user_profile_pic_64sq.jpg', felo_score=571, felo_tier=<FeloTiers.BRONZE: 'bronze'>)]
    '''

    @hybrid_property
    def game_id(self) -> int:
        if (v := self.get_key_dict().get('game_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)
    
    @hybrid_property
    def league_id(self) -> int:
        if (v := self.get_key_dict().get('league_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)
    
    @hybrid_property
    def team_id(self) -> int:
        if (v := self.get_key_dict().get('team_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)
    

class ManagerRecord(Base):
    __tablename__ = 'managers'

    # columns
    # id: Mapped[int] = mapped_column(Integer, primary_key=True, doc='Table ID')
    manager_id: Mapped[int] = mapped_column(Integer, primary_key=True, doc='Manager ID')
    league_key: Mapped[str] = mapped_column(String, ForeignKey('leagues.league_key'), primary_key=True, doc='League key')
    guid: Mapped[str] = mapped_column(String, ForeignKey('users.guid'), doc='User GUID')
    image_url: Mapped[Optional[str]] = mapped_column(String, doc='User image url')
    nickname: Mapped[Optional[str]] = mapped_column(String, doc='User nickname')
    # game_id: Mapped[int] = mapped_column(Integer, ForeignKey('games.id'), doc='Game ID')
    # league_id: Mapped[int] = mapped_column(Integer, ForeignKey('leagues.league_id'), doc='League ID')
    # team_id: Mapped[int] = mapped_column(Integer, ForeignKey('teams.team_id'), doc='Team ID')
    felo_score: Mapped[int] = mapped_column(Integer, doc='Felo score')
    felo_tier: Mapped[FeloTiers] = mapped_column(String, doc='Felo tier')
    
    # relationships
    # user: Mapped[UserRecord] = relationship(back_populates=)
    # game: Mapped[GameRecord] = relationship()
    # league: Mapped[LeagueRecord] = relationship()
    # team: Mapped[TeamRecord] = relationship()

    # index
    


Base.metadata.create_all(bind=engine)

