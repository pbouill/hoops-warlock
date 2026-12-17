"""
Player stats cache layer for hoops-warlock.
Caches scraped Basketball-Reference data in SQLite to avoid rate limiting.
Query cache first, only hit bbref on cache miss.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    String, Integer, Float, DateTime, Text,
    create_engine, UniqueConstraint, Index,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False, connect_args={'check_same_thread': False})
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    __abstract__ = True


class PlayerGameStats(Base):
    """Cached player game statistics from Basketball-Reference."""
    __tablename__ = 'player_game_stats'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_slug: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    game_date: Mapped[str] = mapped_column(String(10), nullable=False)  # YYYY-MM-DD
    opponent: Mapped[str] = mapped_column(String(10), nullable=False)
    is_home: Mapped[int] = mapped_column(Integer, default=1)
    result: Mapped[str] = mapped_column(String(20), default='')

    # Playing time
    mp: Mapped[float] = mapped_column(Float, default=0.0)
    gs: Mapped[int] = mapped_column(Integer, default=0)

    # Basic stats
    pts: Mapped[float] = mapped_column(Float, default=0.0)
    trb: Mapped[float] = mapped_column(Float, default=0.0)
    ast: Mapped[float] = mapped_column(Float, default=0.0)
    stl: Mapped[float] = mapped_column(Float, default=0.0)
    blk: Mapped[float] = mapped_column(Float, default=0.0)
    tov: Mapped[float] = mapped_column(Float, default=0.0)
    pf: Mapped[float] = mapped_column(Float, default=0.0)

    # Shooting
    fg: Mapped[float] = mapped_column(Float, default=0.0)
    fga: Mapped[float] = mapped_column(Float, default=0.0)
    three_pt: Mapped[float] = mapped_column(Float, default=0.0)
    three_pta: Mapped[float] = mapped_column(Float, default=0.0)
    ft: Mapped[float] = mapped_column(Float, default=0.0)
    fta: Mapped[float] = mapped_column(Float, default=0.0)
    orb: Mapped[float] = mapped_column(Float, default=0.0)
    drb: Mapped[float] = mapped_column(Float, default=0.0)

    # Advanced
    gmsc: Mapped[float] = mapped_column(Float, default=0.0)
    plus_minus: Mapped[float] = mapped_column(Float, default=0.0)

    # Derived
    fantasy_points: Mapped[float] = mapped_column(Float, default=0.0)
    team_pts: Mapped[float] = mapped_column(Float, default=0.0)
    opp_pts: Mapped[float] = mapped_column(Float, default=0.0)
    pt_diff: Mapped[float] = mapped_column(Float, default=0.0)
    won: Mapped[int] = mapped_column(Integer, default=0)

    # Metadata
    scraped_at: Mapped[str] = mapped_column(String(30), default='')
    raw_json: Mapped[str] = mapped_column(Text, default='{}')

    __table_args__ = (
        UniqueConstraint('player_slug', 'season', 'game_date', name='uq_player_game'),
        Index('ix_player_season', 'player_slug', 'season'),
    )


class TeamGameStats(Base):
    """Cached team game statistics (for opponent context)."""
    __tablename__ = 'team_game_stats'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    game_date: Mapped[str] = mapped_column(String(10), nullable=False)
    opponent: Mapped[str] = mapped_column(String(10), nullable=False)
    is_home: Mapped[int] = mapped_column(Integer, default=1)

    # Team totals
    pts: Mapped[float] = mapped_column(Float, default=0.0)
    opp_pts: Mapped[float] = mapped_column(Float, default=0.0)
    won: Mapped[int] = mapped_column(Integer, default=0)

    # Team per-game stats (season averages up to this point)
    pts_avg: Mapped[float] = mapped_column(Float, default=0.0)
    reb_avg: Mapped[float] = mapped_column(Float, default=0.0)
    ast_avg: Mapped[float] = mapped_column(Float, default=0.0)

    scraped_at: Mapped[str] = mapped_column(String(30), default='')

    __table_args__ = (
        UniqueConstraint('team', 'season', 'game_date', name='uq_team_game'),
        Index('ix_team_season', 'team', 'season'),
    )


def init_db():
    """Create all tables."""
    Base.metadata.create_all(engine)
    logger.info('Database tables created/verified')


def get_player_games(player_slug: str, season: int) -> list[PlayerGameStats]:
    """Get cached player games for a season."""
    with SessionLocal() as session:
        return list(
            session.query(PlayerGameStats)
            .filter_by(player_slug=player_slug, season=season)
            .order_by(PlayerGameStats.game_date)
            .all()
        )


def save_player_games(player_slug: str, season: int, games: list[dict]):
    """Save player games to cache (upsert)."""
    with SessionLocal() as session:
        for game in games:
            existing = session.query(PlayerGameStats).filter_by(
                player_slug=player_slug,
                season=season,
                game_date=game['date']
            ).first()

            if existing:
                # Update existing
                for key, value in game.items():
                    if hasattr(existing, key):
                        setattr(existing, key, value)
                existing.scraped_at = datetime.now(timezone.utc).isoformat()
            else:
                # Insert new
                obj = PlayerGameStats(
                    player_slug=player_slug,
                    season=season,
                    scraped_at=datetime.now(timezone.utc).isoformat(),
                    **game
                )
                session.add(obj)

        session.commit()
    logger.info(f'Saved {len(games)} games for {player_slug} season {season}')


def get_team_games(team: str, season: int) -> list[TeamGameStats]:
    """Get cached team games for a season."""
    with SessionLocal() as session:
        return list(
            session.query(TeamGameStats)
            .filter_by(team=team, season=season)
            .order_by(TeamGameStats.game_date)
            .all()
        )


def save_team_games(team: str, season: int, games: list[dict]):
    """Save team games to cache (upsert)."""
    with SessionLocal() as session:
        for game in games:
            existing = session.query(TeamGameStats).filter_by(
                team=team,
                season=season,
                game_date=game['date']
            ).first()

            if existing:
                for key, value in game.items():
                    if hasattr(existing, key):
                        setattr(existing, key, value)
                existing.scraped_at = datetime.now(timezone.utc).isoformat()
            else:
                obj = TeamGameStats(
                    team=team,
                    season=season,
                    scraped_at=datetime.now(timezone.utc).isoformat(),
                    **game
                )
                session.add(obj)

        session.commit()
    logger.info(f'Saved {len(games)} team games for {team} season {season}')


def cache_status(player_slug: str, season: int) -> dict:
    """Check what's cached for a player/season."""
    with SessionLocal() as session:
        player_count = session.query(PlayerGameStats).filter_by(
            player_slug=player_slug, season=season
        ).count()

        teams = session.query(TeamGameStats.team).filter_by(season=season).distinct().all()
        team_counts = {t[0]: session.query(TeamGameStats).filter_by(team=t[0], season=season).count() for t in teams}

        return {
            'player_games': player_count,
            'team_games': team_counts,
            'last_scrape': session.query(PlayerGameStats).filter_by(
                player_slug=player_slug, season=season
            ).order_by(PlayerGameStats.scraped_at.desc()).first()
        }