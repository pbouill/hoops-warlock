from typing import Optional
from datetime import datetime, timezone
import json

from sqlalchemy import (
    Column,
    String,
    Text,
    text,
    DateTime,
    Integer,
    JSON,
    create_engine,
    event,
)
from sqlalchemy.orm import sessionmaker, DeclarativeBase, Mapped, mapped_column

from hoops_warlock.auth import AccessTokenGrant


DB_URL = 'sqlite:///./app.db'

engine = create_engine(DB_URL, echo=True, connect_args={'check_same_thread': False})
SessionLocal = sessionmaker(bind=engine)
session = SessionLocal()

def get_utc_timestamp() -> datetime:
    return datetime.now(timezone.utc)

class Base(DeclarativeBase):
    created_at: Mapped[datetime] = mapped_column(DateTime, doc='Creation timestamp', default=get_utc_timestamp)
    updated_at: Mapped[datetime] = mapped_column(DateTime, doc='Last update timestamp', default=get_utc_timestamp, onupdate=get_utc_timestamp)
    pass

    def save(self):
        session.add(self)
        session.commit()
        session.refresh(self)
        return self
    
class GUIDBase(Base):
    __abstract__ = True
    id: Mapped[str] = mapped_column(String, primary_key=True, index=True, doc='GUID')

class User(GUIDBase):
    __tablename__ = 'users'
    token: Mapped[Optional[dict]] = mapped_column(JSON, doc='OAuth2 token json')
    code_verifier: Mapped[Optional[str]] = mapped_column(String, doc='OAuth2 code verifier')

    def get_token(self) -> Optional[AccessTokenGrant]:
        if (token := self.token) is None:
            return None
        return AccessTokenGrant.from_dict(token)


Base.metadata.create_all(bind=engine)

