from typing import Optional, Self
from datetime import datetime, timezone
from pydantic import BaseModel
from sqlalchemy import (
    String,
    Boolean,
    Integer,
    DateTime,
    JSON,
    create_engine,
)
from sqlalchemy.orm import sessionmaker, DeclarativeBase, Mapped, mapped_column

from hoops_warlock.auth import AccessTokenGrant
from hoops_warlock.enums import GameTypes, GameCodes
from hoops_warlock.util.log import logger


DB_URL = 'sqlite:///./app.db'

engine = create_engine(DB_URL, echo=True, connect_args={'check_same_thread': False})
SessionLocal = sessionmaker(bind=engine)
session = SessionLocal()

def get_utc_timestamp() -> datetime:
    return datetime.now(timezone.utc)

class Base(DeclarativeBase):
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
        return cls(**kwargs)
    
    def update_from_model(
        self, 
        model: BaseModel, 
        column_name_map: Optional[dict[str, str]] = None
    ) -> Self:
        column_name_map = column_name_map or {}
        for n, c in self.__table__.columns.items():
            if c.primary_key:
                continue
            a = column_name_map.get(n, n)
            if hasattr(model, a):
                setattr(self, n, getattr(model, a))
        return self.save()
        

class IntBase(Base):
    __abstract__ = True

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, doc='ID', sort_order=-1)

    @classmethod
    def get_by_id(cls, id: int) -> Optional[Self]:
        return session.query(cls).filter(cls.id == id).first()
    
    @classmethod
    def from_id(cls, id: int) -> Self:
        if (o := cls.get_by_id(id)) is not None:
            return o
        else:
            return cls(id=id)
        
    @classmethod
    def create_or_update_from_model(
        cls, 
        id: int,
        model: BaseModel,
        column_name_map: Optional[dict[str, str]] = None,
    ):
        o = cls.from_id(id=id)
        return o.update_from_model(model=model, column_name_map=column_name_map)
    
    
    
class GUIDBase(Base):
    __abstract__ = True

    id: Mapped[str] = mapped_column(String, primary_key=True, index=True, doc='GUID', sort_order=-1)

    @classmethod
    def get_by_id(cls, id: str) -> Optional[Self]:
        return session.query(cls).filter(cls.id == id).first()
    
    @classmethod
    def from_id(cls, id: str) -> Self:
        if (o := cls.get_by_id(id)) is not None:
            return o
        else:
            return cls(id=id)
        
    @classmethod
    def create_or_update_from_model(
        cls, 
        id: str,
        model: BaseModel,
        column_name_map: Optional[dict[str, str]] = None,
    ):
        o = cls.from_id(id=id)
        return o.update_from_model(model=model, column_name_map=column_name_map)

class UserRecord(GUIDBase):
    __tablename__ = 'users'

    email: Mapped[Optional[str]] = mapped_column(String, doc='User email')
    email_verified: Mapped[Optional[bool]] = mapped_column(Boolean, doc='User email verified')
    token: Mapped[Optional[dict]] = mapped_column(JSON, doc='OAuth2 token json')
    code_verifier: Mapped[Optional[str]] = mapped_column(String, doc='OAuth2 code verifier')

    def get_token(self) -> Optional[AccessTokenGrant]:
        if (token := self.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)
    

class GameRecord(IntBase):
    __tablename__ = 'games'
    '''
    {
        'game_key': '454', 
        'game_id': '454', 
        'name': 'Basketball', 
        'code': 'nba', 
        'type': 'full', 
        'url': 'https://basketball.fantasysports.yahoo.com/nba', 
        'season': '2024', 
        'is_registration_over': 1, 
        'is_game_over': 0, 
        'is_offseason': 0
    }
    '''

    name: Mapped[str] = mapped_column(String, doc='Game name')
    code: Mapped[GameCodes] = mapped_column(String, doc='Game code')
    type: Mapped[GameTypes] = mapped_column(String, doc='Game type')
    url: Mapped[str] = mapped_column(String, doc='Game url')
    season: Mapped[int] = mapped_column(Integer, doc='Game season')
    is_registration_over: Mapped[bool] = mapped_column(Boolean, doc='Is registration over')
    is_game_over: Mapped[bool] = mapped_column(Boolean, doc='Is game over')
    is_offseason: Mapped[bool] = mapped_column(Boolean, doc='Is offseason')


Base.metadata.create_all(bind=engine)

