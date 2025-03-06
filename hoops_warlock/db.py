from typing import Optional, Self
from datetime import datetime, timezone

from sqlalchemy import (
    String,
    DateTime,
    JSON,
    create_engine,
)
from sqlalchemy.orm import sessionmaker, DeclarativeBase, Mapped, mapped_column

from hoops_warlock.auth import AccessTokenGrant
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
        session.merge(self)
        session.commit()
        session.refresh(self)
        return self
    
class GUIDBase(Base):
    __abstract__ = True
    id: Mapped[str] = mapped_column(String, primary_key=True, index=True, doc='GUID')

    @classmethod
    def get_by_id(cls, id: str) -> Optional[Self]:
        return session.query(cls).filter(cls.id == id).first()
    
    @classmethod
    def from_id(cls, id: str) -> Self:
        if (o := cls.get_by_id(id)) is not None:
            return o
        else:
            return cls(id=id)

    # def add_or_update(self) -> Self:
    #     if (existing := self.get_by_id(self.id)) is not None:
    #         logger.debug(f'Updating existing {self.__class__.__name__}: {self.id}')
    #         self.created_at = existing.created_at
    #     session.merge(self)
    #     session.commit()
    #     session.refresh(self)
    #     return self

class User(GUIDBase):
    __tablename__ = 'users'
    token: Mapped[Optional[dict]] = mapped_column(JSON, doc='OAuth2 token json')
    code_verifier: Mapped[Optional[str]] = mapped_column(String, doc='OAuth2 code verifier')

    def get_token(self) -> Optional[AccessTokenGrant]:
        if (token := self.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)


Base.metadata.create_all(bind=engine)

