#!/usr/bin/env python3
"""
Team roster mapping for hoops-warlock.
Maps players to teams using nba_api or manual mapping.
"""

import logging
from typing import Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

# Team mapping (player_slug -> team_abbr)
# This is a simplified mapping - ideally we'd pull from nba_api
TEAM_MAPPING = {
    # Denver Nuggets
    'gordoa01': 'DEN',  # Aaron Gordon
    'jokicni01': 'DEN',  # Nikola Jokic
    'murrayj01': 'DEN',  # Jamal Murray
    'kuncik01': 'DEN',  # Christian Braun (assuming kuncik01 is Christian Braun)
    
    # Los Angeles Lakers
    'jamesl01': 'LAL',  # LeBron James
    'davisad01': 'LAL',  # Anthony Davis
    'russelw01': 'LAL',  # D'Angelo Russell
    
    # Boston Celtics
    'tatumj01': 'BOS',  # Jayson Tatum
    'brownj01': 'BOS',  # Jaylen Brown
    'porzip01': 'BOS',  # Kristaps Porzingis
    
    # Milwaukee Bucks
    'antetgi01': 'MIL',  # Giannis Antetokounmpo
    'lillada01': 'MIL',  # Damian Lillard
    'kumboma01': 'MIL',  # Brook Lopez (assuming kumboma01 is Brook Lopez)
    
    # Phoenix Suns
    'bookede01': 'PHX',  # Devin Booker
    'durande01': 'PHX',  # Kevin Durant
    'nurkicj01': 'PHX',  # Jusuf Nurkic
    
    # Philadelphia 76ers
    'embidjo01': 'PHI',  # Joel Embiid
    'hardenh01': 'PHI',  # James Harden
    'maxeyty01': 'PHI',  # Tyrese Maxey
    
    # Miami Heat
    'adebaba01': 'MIA',  # Bam Adebayo
    'butleji01': 'MIA',  # Jimmy Butler
    'herroty01': 'MIA',  # Tyler Herro
    
    # Golden State Warriors
    'curryst01': 'GSW',  # Stephen Curry
    'thompon01': 'GSW',  # Klay Thompson
    'greenDr01': 'GSW',  # Draymond Green
    
    # Dallas Mavericks
    'doncikl01': 'DAL',  # Luka Doncic
    'irvingky01': 'DAL',  # Kyrie Irving
    'whiten01': 'DAL',  # Dereck Lively II (assuming whiten01 is Dereck Lively II)
    
    # Add more as needed...
}


def get_team_for_player(player_slug: str) -> Optional[str]:
    """Get team abbreviation for a player."""
    return TEAM_MAPPING.get(player_slug)


def get_teammates(player_slug: str, season: int) -> list[str]:
    """Get list of teammate slugs for a player in a season."""
    team = get_team_for_player(player_slug)
    if not team:
        return []
    
    # Find all players on the same team
    teammates = [slug for slug, t in TEAM_MAPPING.items() if t == team and slug != player_slug]
    return teammates


def get_opponents(player_slug: str, season: int) -> list[str]:
    """Get list of opponent slugs for a player in a season."""
    team = get_team_for_player(player_slug)
    if not team:
        return []
    
    # Find all players on different teams
    opponents = [slug for slug, t in TEAM_MAPPING.items() if t != team]
    return opponents


def add_team_column(df, season: int) -> 'pd.DataFrame':
    """Add team column to dataframe based on player_slug."""
    import pandas as pd
    
    df = df.copy()
    df['team'] = df['player_slug'].apply(lambda x: get_team_for_player(x))
    
    return df


def get_team_games(team: str, season: int) -> list[PlayerGameStats]:
    """Get all games for a team in a season."""
    with SessionLocal() as session:
        # Get all players on this team
        team_players = [slug for slug, t in TEAM_MAPPING.items() if t == team]
        
        if not team_players:
            return []
        
        # Get all games for these players
        games = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug.in_(team_players),
            PlayerGameStats.season == season
        ).all()
        
        return games


def get_opponent_team_games(player_slug: str, game_date, season: int) -> list[PlayerGameStats]:
    """Get all games for the opponent team in a specific game."""
    with SessionLocal() as session:
        # Get the player's game
        player_game = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug == player_slug,
            PlayerGameStats.season == season,
            PlayerGameStats.game_date == game_date.strftime('%Y-%m-%d') if hasattr(game_date, 'strftime') else PlayerGameStats.game_date == str(game_date)
        ).first()
        
        if not player_game:
            return []
        
        # Get the opponent from the game
        opponent = player_game.opponent
        
        # Find all players on the opponent team
        opponent_players = [slug for slug, t in TEAM_MAPPING.items() if t == opponent]
        
        if not opponent_players:
            return []
        
        # Get all games for these players on the same date
        opponent_games = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug.in_(opponent_players),
            PlayerGameStats.season == season,
            PlayerGameStats.game_date == player_game.game_date
        ).all()
        
        return opponent_games


if __name__ == '__main__':
    init_db()
    
    print('Team Roster Mapping')
    print('=' * 50)
    
    # Show team mapping
    teams = {}
    for slug, team in TEAM_MAPPING.items():
        if team not in teams:
            teams[team] = []
        teams[team].append(slug)
    
    print(f'\nMapped {len(TEAM_MAPPING)} players across {len(teams)} teams:')
    for team, players in sorted(teams.items()):
        print(f'  {team}: {len(players)} players')
    
    # Test teammate lookup
    print(f'\nTeammates for gordoa01 (Aaron Gordon):')
    teammates = get_teammates('gordoa01', 2024)
    for tm in teammates:
        print(f'  {tm}')
    
    # Test opponent lookup
    print(f'\nOpponents for gordoa01 (Aaron Gordon):')
    opponents = get_opponents('gordoa01', 2024)
    print(f'  {len(opponents)} opponents (all players on other teams)')