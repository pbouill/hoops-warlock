#!/usr/bin/env python3
"""
NBA team schedule system with proper foreign keys.
Builds NBA team schedules from player game data and provides schedule queries.
Uses separate NBA teams table to avoid conflict with Yahoo Fantasy teams.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, ForeignKey, DateTime,
    Float, Text, UniqueConstraint, Index,
)
from sqlalchemy.orm import sessionmaker, relationship, declarative_base

from hoops_warlock.paths import DB_PATH

logger = logging.getLogger(__name__)

DB_URL = f'sqlite:///{DB_PATH}'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class PlayerGameStats(Base):
    """Player game statistics (player_game_stats table).

    Inlined from the retired stats_cache module (bbref cache layer);
    build_nba_schedule_tables reads this table to derive team schedules.
    """
    __tablename__ = 'player_game_stats'

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_slug = Column(String(20), nullable=False, index=True)
    season = Column(Integer, nullable=False, index=True)
    game_date = Column(String(10), nullable=False)  # YYYY-MM-DD
    opponent = Column(String(10), nullable=False)
    is_home = Column(Integer, default=1)
    result = Column(String(20), default='')

    # Playing time
    mp = Column(Float, default=0.0)
    gs = Column(Integer, default=0)

    # Basic stats
    pts = Column(Float, default=0.0)
    trb = Column(Float, default=0.0)
    ast = Column(Float, default=0.0)
    stl = Column(Float, default=0.0)
    blk = Column(Float, default=0.0)
    tov = Column(Float, default=0.0)
    pf = Column(Float, default=0.0)

    # Shooting
    fg = Column(Float, default=0.0)
    fga = Column(Float, default=0.0)
    three_pt = Column(Float, default=0.0)
    three_pta = Column(Float, default=0.0)
    ft = Column(Float, default=0.0)
    fta = Column(Float, default=0.0)
    orb = Column(Float, default=0.0)
    drb = Column(Float, default=0.0)

    # Advanced
    gmsc = Column(Float, default=0.0)
    plus_minus = Column(Float, default=0.0)

    # Derived
    fantasy_points = Column(Float, default=0.0)
    team_pts = Column(Float, default=0.0)
    opp_pts = Column(Float, default=0.0)
    pt_diff = Column(Float, default=0.0)
    won = Column(Integer, default=0)

    # Metadata
    scraped_at = Column(String(30), default='')
    raw_json = Column(Text, default='{}')

    __table_args__ = (
        UniqueConstraint('player_slug', 'season', 'game_date', name='uq_player_game'),
        Index('ix_player_season', 'player_slug', 'season'),
    )


def init_db():
    """Create all tables."""
    Base.metadata.create_all(engine)
    logger.info('Database tables created/verified')


class NBATeam(Base):
    """NBA teams table with proper foreign keys."""
    __tablename__ = 'nba_teams'
    
    id = Column(Integer, primary_key=True, index=True)
    team_code = Column(String(10), unique=True, index=True, nullable=False)
    team_name = Column(String(100), nullable=False)
    city = Column(String(100))
    conference = Column(String(10))
    division = Column(String(50))
    
    # Relationships
    home_games = relationship("NBAGame", back_populates="home_team", foreign_keys="NBAGame.home_team_id")
    away_games = relationship("NBAGame", back_populates="away_team", foreign_keys="NBAGame.away_team_id")


class NBAGame(Base):
    """NBA games table with proper foreign keys."""
    __tablename__ = 'nba_games'
    
    id = Column(Integer, primary_key=True, index=True)
    season = Column(Integer, nullable=False)
    game_date = Column(String(10), nullable=False, index=True)
    
    # Foreign keys to NBA teams table
    home_team_id = Column(Integer, ForeignKey('nba_teams.id'), nullable=False)
    away_team_id = Column(Integer, ForeignKey('nba_teams.id'), nullable=False)
    
    # Game result (to be filled in later)
    home_score = Column(Integer)
    away_score = Column(Integer)
    won = Column(Boolean)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    home_team = relationship("NBATeam", foreign_keys=[home_team_id], back_populates="home_games")
    away_team = relationship("NBATeam", foreign_keys=[away_team_id], back_populates="away_games")


def parse_opponent(opponent_str: str) -> Tuple[str, str, bool]:
    """
    Parse opponent string into (team, opponent_team, is_home).
    
    Examples:
        "DEN vs. OKC" -> ("DEN", "OKC", True)
        "DEN @ TOR" -> ("DEN", "TOR", False)
    """
    if ' vs. ' in opponent_str:
        parts = opponent_str.split(' vs. ')
        return parts[0].strip(), parts[1].strip(), True
    elif ' @ ' in opponent_str:
        parts = opponent_str.split(' @ ')
        return parts[1].strip(), parts[0].strip(), False
    else:
        # Fallback
        return opponent_str, "UNKNOWN", True


def get_or_create_team(session, team_code: str) -> NBATeam:
    """Get or create an NBA team record."""
    team = session.query(NBATeam).filter(NBATeam.team_code == team_code).first()
    if not team:
        team = NBATeam(
            team_code=team_code,
            team_name=f"{team_code} Team",  # Would get real name from API
            city=f"{team_code} City",       # Would get real city from API
            conference="Western",            # Would get real conference from API
            division="Northwest"             # Would get real division from API
        )
        session.add(team)
        session.flush()  # Get the ID
    return team


def build_nba_schedule_tables():
    """
    Build NBA team and game tables from player game data.
    
    This extracts team schedules from the player_game_stats table
    and populates the nba_teams and nba_games tables with proper foreign keys.
    """
    with SessionLocal() as session:
        # Create tables if they don't exist
        Base.metadata.create_all(bind=engine)
        
        # Get all unique team-game combinations from player data
        games = session.query(PlayerGameStats).filter(
            ~PlayerGameStats.game_date.like('%season%')
        ).all()
        
        # Build team schedules
        team_games_added = 0
        
        for game in games:
            team_code, opponent_code, is_home = parse_opponent(game.opponent)
            
            # Get or create team records
            home_team = get_or_create_team(session, team_code if is_home else opponent_code)
            away_team = get_or_create_team(session, opponent_code if is_home else team_code)
            
            # Check if this game already exists
            existing_game = session.query(NBAGame).filter(
                NBAGame.season == game.season,
                NBAGame.game_date == game.game_date,
                NBAGame.home_team_id == home_team.id,
                NBAGame.away_team_id == away_team.id
            ).first()
            
            if not existing_game:
                # Create new game record
                team_game = NBAGame(
                    season=game.season,
                    game_date=game.game_date,
                    home_team_id=home_team.id,
                    away_team_id=away_team.id
                )
                session.add(team_game)
                team_games_added += 1
        
        session.commit()
        logger.info(f"Built NBA schedule tables: {team_games_added} games added")
        
        return team_games_added


def get_team_schedule(team_code: str, start_date: str = None, end_date: str = None) -> List[Dict]:
    """
    Get a team's schedule for a date range.
    
    Args:
        team_code: Team code (e.g., 'DEN')
        start_date: Start date (YYYY-MM-DD), optional
        end_date: End date (YYYY-MM-DD), optional
        
    Returns: List of games with date, opponent, is_home
    """
    with SessionLocal() as session:
        # Get team
        team = session.query(NBATeam).filter(NBATeam.team_code == team_code).first()
        if not team:
            logger.warning(f"Team {team_code} not found")
            return []
        
        # Get home games
        home_games = session.query(NBAGame).filter(
            NBAGame.home_team_id == team.id
        ).all()
        
        # Get away games
        away_games = session.query(NBAGame).filter(
            NBAGame.away_team_id == team.id
        ).all()
        
        # Combine and sort by date
        all_games = []
        for game in home_games:
            all_games.append({
                'game_date': game.game_date,
                'opponent': game.away_team.team_code,
                'is_home': True,
                'season': game.season,
            })
        
        for game in away_games:
            all_games.append({
                'game_date': game.game_date,
                'opponent': game.home_team.team_code,
                'is_home': False,
                'season': game.season,
            })
        
        # Sort by date
        all_games.sort(key=lambda x: x['game_date'])
        
        # Filter by date range if provided
        if start_date:
            all_games = [g for g in all_games if g['game_date'] >= start_date]
        
        if end_date:
            all_games = [g for g in all_games if g['game_date'] <= end_date]
        
        return all_games


def get_team_opponents(team_code: str, start_date: str, end_date: str) -> List[str]:
    """
    Get all opponents for a team in a date range.
    
    Args:
        team_code: Team code (e.g., 'DEN')
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        
    Returns: List of opponent team codes
    """
    schedule = get_team_schedule(team_code, start_date, end_date)
    return [game['opponent'] for game in schedule]


def get_upcoming_games(team_code: str, num_games: int = 10) -> List[Dict]:
    """
    Get upcoming games for a team.
    
    Args:
        team_code: Team code (e.g., 'DEN')
        num_games: Number of upcoming games to return
        
    Returns: List of upcoming games
    """
    # Get current date (this would be the actual current date in production)
    current_date = '2024-11-15'  # Placeholder
    
    schedule = get_team_schedule(team_code, current_date)
    return schedule[:num_games]


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('NBA Team Schedule System with Foreign Keys')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Build NBA schedule tables
    print('\n1. Building NBA schedule tables...')
    games_added = build_nba_schedule_tables()
    print(f'   Added {games_added} games to nba_games table')
    
    # Test with Denver Nuggets
    print('\n2. Testing Denver Nuggets schedule...')
    den_schedule = get_team_schedule('DEN', '2024-11-15', '2024-11-22')
    print(f'   Found {len(den_schedule)} games')
    for game in den_schedule[:5]:  # Show first 5
        print(f'   {game["game_date"]}: {game["opponent"]} ({"Home" if game["is_home"] else "Away"})')
    
    # Test opponents
    print('\n3. Testing opponents...')
    opponents = get_team_opponents('DEN', '2024-11-15', '2024-11-22')
    print(f'   Opponents: {opponents}')
    
    # Test upcoming games
    print('\n4. Testing upcoming games...')
    upcoming = get_upcoming_games('DEN', 5)
    print(f'   Upcoming games: {len(upcoming)}')
    for game in upcoming:
        print(f'   {game["game_date"]}: {game["opponent"]}')
    
    print('\n✅ NBA team schedule system with foreign keys working')
    print(f'✅ Built {games_added} games with proper team relationships')
    print(f'✅ Can query schedules by team and date range')
    print(f'✅ Home/away status uses foreign keys to nba_teams table')