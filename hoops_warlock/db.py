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
    create_engine,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    sessionmaker, 
    DeclarativeBase, 
    Mapped, 
    Synonym,
    Session,
    mapped_column, 
    relationship,
    validates,
    synonym,
)
from sqlalchemy.orm.properties import SynonymProperty
from sqlalchemy.orm.attributes import QueryableAttribute
from sqlalchemy.ext.hybrid import hybrid_property

from hoops_warlock.auth import AccessTokenGrant
from hoops_warlock.enums import GameTypes, GameCodes, DraftStatus, ScoringTypes, FeloTiers
from hoops_warlock.paths import DB_PATH
from hoops_warlock.util.log import logger


DB_URL = f'sqlite:///{DB_PATH}'

# Lazy singletons: importing this module has no side effects (no engine, no
# connection, no DDL). Prefer get_engine()/get_session() over the legacy
# module-level ``engine``/``SessionLocal``/``session`` names, which remain
# importable as lazy aliases via ``__getattr__`` below.
_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None
_session: Optional[Session] = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(DB_URL, connect_args={'check_same_thread': False})
        Base.metadata.create_all(bind=_engine)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine())
    return _session_factory


def get_session() -> Session:
    global _session
    if _session is None:
        _session = get_session_factory()()
    return _session


def init_db() -> None:
    """Create all tables if they do not exist (idempotent)."""
    get_engine()


def __getattr__(name: str) -> Any:
    # Back-compat lazy aliases for the former module-level singletons.
    if name == 'engine':
        return get_engine()
    if name == 'SessionLocal':
        return get_session_factory()
    if name == 'session':
        return get_session()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

def get_utc_timestamp() -> datetime:
    return datetime.now(timezone.utc)

class Base(DeclarativeBase):
    __abstract__ = True

    created_at: Mapped[datetime] = mapped_column(DateTime, doc='Creation timestamp', default=get_utc_timestamp)
    updated_at: Mapped[datetime] = mapped_column(DateTime, doc='Last update timestamp', default=get_utc_timestamp, onupdate=get_utc_timestamp)

    def save(self) -> Self:
        s = get_session()
        if self not in s:
            s.add(self)
        else:
            s.merge(self)
        s.commit()
        s.refresh(self)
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
        if (o := get_session().query(cls).filter_by(**kwargs).first()) is not None:
            return o
        return cls(**kwargs)
    
    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.get_column_names()}
    
    @classmethod
    def get_synonyms(cls) -> dict[str, list[str]]:
        syn_dict: dict[str,list[str]] = {}
        for a, v in inspect.getmembers_static(cls, predicate=lambda x: isinstance(x, QueryableAttribute)):
            if (o := getattr(v, 'original_property', None)) is not None:
                if isinstance(o, Synonym):
                    if not o.name in syn_dict:
                        syn_dict[o.name] = []
                    syn_dict[o.name].append(a)
        return syn_dict
    
    @hybrid_property
    def primary_key(self) -> Any:
        k = tuple(getattr(self, column.name) for column in self.__table__.primary_key)
        return k[0] if len(k) == 1 else k
    
    @classmethod
    def get_by_primary_key(cls, primary_key: Any) -> Optional[Self]:
        return get_session().get(cls, primary_key)
    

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
        o.save()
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

    KEY_GROUP_ATTR_REGEX: ClassVar[str] = r'\{(\w+)\}'
    KEY_GROUP_SEPARATOR: ClassVar[str] = '.'
    KEY_FORMAT: ClassVar[str]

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
    managers: Mapped[list[ManagerRecord]] = relationship()
    team_user_map: Mapped[list[TeamUsers]] = relationship()

    def get_token(self) -> Optional[AccessTokenGrant]:
        if (token := self.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)
    
    @property
    def leagues(self) -> list[LeagueRecord]:
        leagues = []
        for m in self.managers:
            if not (l := m.league) in leagues:
                leagues.append(l)
        return leagues
    
    @property
    def teams(self) -> list[TeamRecord]:
        return [tu.team for tu in self.team_user_map]


class GameRecord(KeyedBase):
    __tablename__ = 'games'

    KEY_FORMAT = '{game_key}'

    # index columns
    game_key: Mapped[str] = mapped_column(String, primary_key=True, doc='Game key')
    id = synonym('game_key')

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
    def game_key(self) -> str:
        return str(self.game_id)
    
    @hybrid_property
    def league_id(self) -> int:
        if (v := self.get_key_dict().get('league_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)
    
    @property
    def game(self) -> Optional[GameRecord]:
        return get_session().get(GameRecord, self.game_key)

    # relationships
    # game: Mapped[GameRecord] = relationship(back_populates='leagues')
    # teams: Mapped[list[TeamRecord]] = relationship(back_populates='league')

    

class TeamRecord(KeyedBase):
    __tablename__ = 'teams'

    KEY_FORMAT = LeagueRecord.KEY_FORMAT + '.t.{team_id}'

    # index/key columns
    team_key: Mapped[str] = mapped_column(String, primary_key=True, doc='Team key')
    id = synonym('team_key')

    # columns
    name: Mapped[str] = mapped_column(String, doc='Team name')
    url: Mapped[str] = mapped_column(String, doc='Team url')
    team_logos: Mapped[list[dict]] = mapped_column(JSON, doc='Team logo')
    waiver_priority: Mapped[int] = mapped_column(Integer, doc='Waiver priority')
    number_of_moves: Mapped[int] = mapped_column(Integer, doc='Number of moves')
    number_of_trades: Mapped[int] = mapped_column(Integer, doc='Number of trades')
    roster_adds: Mapped[dict] = mapped_column(JSON, doc='Roster adds')
    clinched_playoffs: Mapped[bool] = mapped_column(Boolean, doc='Clinched playoffs')
    league_scoring_type: Mapped[ScoringTypes] = mapped_column(String, doc='League scoring type')
    has_draft_grade: Mapped[bool] = mapped_column(Boolean, doc='Has draft grade')

    @hybrid_property
    def game_id(self) -> int:
        if (v := self.get_key_dict().get('game_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)
    
    @hybrid_property
    def game_key(self) -> str:
        return str(self.game_id)
    
    @hybrid_property
    def league_id(self) -> int:
        if (v := self.get_key_dict().get('league_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)

    @hybrid_property
    def league_key(self) -> str:
        return LeagueRecord.dict_to_key({'game_id': self.game_id, 'league_id': self.league_id})
    
    @hybrid_property
    def team_id(self) -> int:
        if (v := self.get_key_dict().get('team_id', None)) is None:
            raise ValueError(f'Invalid key {self.id=}')
        return int(v)

    @property
    def league(self) -> Optional[LeagueRecord]:
        return get_session().get(LeagueRecord, self.league_key)
    
    @property
    def game(self) -> Optional[GameRecord]:
        return get_session().get(GameRecord, self.game_key)
    
    @property
    def managers(self) -> list[ManagerRecord]:
        return get_session().query(ManagerRecord).filter(ManagerRecord.league_key == self.league_key).all()
    

class ManagerRecord(Base):
    __tablename__ = 'managers'

    # index/key columns
    guid: Mapped[str] = mapped_column(String, ForeignKey('users.guid'), primary_key=True, doc='User GUID')
    league_key: Mapped[str] = mapped_column(String, ForeignKey('leagues.league_key'), primary_key=True, doc='League key')

    # columns
    image_url: Mapped[Optional[str]] = mapped_column(String, doc='User image url')
    nickname: Mapped[Optional[str]] = mapped_column(String, doc='User nickname')
    felo_score: Mapped[int] = mapped_column(Integer, doc='Felo score')
    felo_tier: Mapped[FeloTiers] = mapped_column(String, doc='Felo tier')
    
    # relationships
    user: Mapped[UserRecord] = relationship()
    league: Mapped[LeagueRecord] = relationship()

    @property
    def game(self) -> Optional[GameRecord]:
        return self.league.game


class TeamUsers(Base):
    __tablename__ = 'team_managers'

    # index/key columns
    guid: Mapped[str] = mapped_column(Integer, ForeignKey('users.guid'), primary_key=True, doc='User/Manager GUID')
    team_key: Mapped[str] = mapped_column(String, ForeignKey('teams.team_key'), primary_key=True, doc='Team key')
    

    # columns
    is_error: Mapped[bool] = mapped_column(Boolean, doc='User may not have access to this team (e.g. API errors)', default=False)

    # relationships
    team: Mapped[TeamRecord] = relationship()
    user: Mapped[UserRecord] = relationship()

    @property
    def league(self) -> Optional[LeagueRecord]:
        return self.team.league
    
    @property
    def league_key(self) -> str:
        return self.team.league_key

    @property
    def manager(self) -> Optional[ManagerRecord]:
        return get_session().query(ManagerRecord).get({'guid': self.guid, 'league_key': self.league_key})


class PlayerRecord(Base):
    __tablename__ = 'players'

    # index/key columns
    player_key: Mapped[str] = mapped_column(String, primary_key=True, doc='Player key')
    id = synonym('player_key')

    # columns
    first_name: Mapped[str] = mapped_column(String, doc='Player first name')
    last_name: Mapped[str] = mapped_column(String, doc='Player last name')
    # display_position: Mapped[str] = mapped_column(String, doc='Player display position')
    # image_url: Mapped[Optional[str]] = mapped_column(String, doc='Player image url')
    # is_undroppable: Mapped[bool] = mapped_column(Boolean, doc='Player is undroppable')
    # position_type: Mapped[str] = mapped_column(String, doc='Player position type')
    # eligible_positions: Mapped[list[str]] = mapped_column(JSON, doc='Player eligible positions')

    
# class LeagueRosters(Base):
#     __tablename__ = 'league_rosters'

#     # index/key columns
#     league_key: Mapped[str] = mapped_column(String, ForeignKey('leagues.league_key'), primary_key=True, doc='League key')
#     player_id

