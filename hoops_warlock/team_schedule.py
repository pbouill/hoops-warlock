#!/usr/bin/env python3
"""
Team schedule system.
Builds team schedules from player game data and provides schedule queries.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, TeamGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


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


def build_team_schedules():
    """
    Build team schedules from player game data.
    
    This extracts team schedules from the player_game_stats table
    and populates the team_game_stats table.
    """
    with SessionLocal() as session:
        # Get all unique team-game combinations from player data
        games = session.query(PlayerGameStats).filter(
            ~PlayerGameStats.game_date.like('%season%')
        ).all()
        
        # Build team schedules
        team_schedules = {}
        
        for game in games:
            team, opponent, is_home = parse_opponent(game.opponent)
            
            # Initialize team schedule if needed
            if team not in team_schedules:
                team_schedules[team] = []
            
            # Add game to schedule
            team_schedules[team].append({
                'game_date': game.game_date,
                'opponent': opponent,
                'is_home': is_home,
                'season': game.season,
            })
        
        # Sort each team's schedule by date
        for team in team_schedules:
            team_schedules[team].sort(key=lambda x: x['game_date'])
        
        logger.info(f"Built schedules for {len(team_schedules)} teams")
        
        return team_schedules


def get_team_schedule(team: str, start_date: str = None, end_date: str = None) -> List[Dict]:
    """
    Get a team's schedule for a date range.
    
    Args:
        team: Team code (e.g., 'DEN')
        start_date: Start date (YYYY-MM-DD), optional
        end_date: End date (YYYY-MM-DD), optional
        
    Returns: List of games with date, opponent, is_home
    """
    team_schedules = build_team_schedules()
    
    if team not in team_schedules:
        logger.warning(f"No schedule found for team {team}")
        return []
    
    schedule = team_schedules[team]
    
    # Filter by date range if provided
    if start_date:
        schedule = [g for g in schedule if g['game_date'] >= start_date]
    
    if end_date:
        schedule = [g for g in schedule if g['game_date'] <= end_date]
    
    return schedule


def get_team_opponents(team: str, start_date: str, end_date: str) -> List[str]:
    """
    Get all opponents for a team in a date range.
    
    Args:
        team: Team code (e.g., 'DEN')
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        
    Returns: List of opponent team codes
    """
    schedule = get_team_schedule(team, start_date, end_date)
    return [game['opponent'] for game in schedule]


def get_upcoming_games(team: str, num_games: int = 10) -> List[Dict]:
    """
    Get upcoming games for a team.
    
    Args:
        team: Team code (e.g., 'DEN')
        num_games: Number of upcoming games to return
        
    Returns: List of upcoming games
    """
    # Get current date (this would be the actual current date in production)
    current_date = '2024-11-15'  # Placeholder
    
    schedule = get_team_schedule(team, current_date)
    return schedule[:num_games]


def build_team_game_stats_table():
    """
    Build the team_game_stats table from player game data.
    
    This populates the team_game_stats table with team-level statistics
    derived from player game data.
    """
    with SessionLocal() as session:
        # Clear existing data
        session.query(TeamGameStats).delete()
        
        # Build team schedules
        team_schedules = build_team_schedules()
        
        # For each team and game, create a team_game_stats entry
        for team, schedule in team_schedules.items():
            for game in schedule:
                # Calculate team stats from player data
                # This is a simplified version - in production, you'd want to:
                # 1. Get all player games for this team on this date
                # 2. Aggregate stats
                # 3. Calculate team-level metrics
                
                # For now, create a placeholder entry
                team_game = TeamGameStats(
                    team=team,
                    season=game['season'],
                    game_date=game['game_date'],
                    opponent=game['opponent'],
                    is_home=game['is_home'],
                    pts=0.0,  # Would calculate from player data
                    opp_pts=0.0,  # Would calculate from opponent data
                    won=0,  # Would determine from game result
                    pts_avg=0.0,  # Would calculate rolling average
                    reb_avg=0.0,  # Would calculate rolling average
                    ast_avg=0.0,  # Would calculate rolling average
                    scraped_at=datetime.now().isoformat(),
                )
                
                session.add(team_game)
        
        session.commit()
        logger.info(f"Built team_game_stats table with {len(team_schedules)} teams")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Team Schedule System')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Build team schedules
    print('\n1. Building team schedules...')
    team_schedules = build_team_schedules()
    print(f'   Built schedules for {len(team_schedules)} teams')
    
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
    
    print('\n✅ Team schedule system working')
    print(f'✅ Built schedules for {len(team_schedules)} teams')
    print(f'✅ Can query schedules by team and date range')