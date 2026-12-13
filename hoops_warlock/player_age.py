#!/usr/bin/env python3
"""
Add player age as a feature to the prediction model.
Age affects performance: rookies vs veterans, peak years, decline phase.
"""

import logging
from datetime import datetime
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def get_player_age(player_slug: str, game_date: str) -> int:
    """
    Get player age at a specific game date.
    
    This is a simplified approach - would need proper birth date data.
    For now, we'll estimate based on years of experience in the cache.
    """
    with SessionLocal() as session:
        # Get all games for this player up to the game date
        games = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug == player_slug,
            PlayerGameStats.game_date <= game_date,
            ~PlayerGameStats.game_date.like('%season%')
        ).order_by(PlayerGameStats.game_date).all()
        
        if not games:
            return 25  # Default age
        
        # Estimate age based on first game
        first_game = games[0]
        first_season = first_game.season
        
        # Assume player started at age 20-22 (typical NBA entry age)
        # Add years of experience
        years_experience = int(game_date[:4]) - first_season
        
        # Estimate current age
        estimated_age = 21 + years_experience
        
        # Cap at reasonable range
        estimated_age = max(19, min(estimated_age, 40))
        
        return estimated_age


def add_age_feature(df, player_slug: str):
    """Add age feature to dataframe."""
    df['player_age'] = df['date'].apply(lambda d: get_player_age(player_slug, d.strftime('%Y-%m-%d')))
    
    # Add age-related features
    df['is_rookie'] = (df['player_age'] <= 22).astype(int)
    df['is_veteran'] = (df['player_age'] >= 30).astype(int)
    df['is_peak_age'] = ((df['player_age'] >= 26) & (df['player_age'] <= 30)).astype(int)
    
    return df


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Player Age Feature')
    print('=' * 50)
    
    # Test with Aaron Gordon
    init_db()
    
    print('\nTesting age estimation for Aaron Gordon:')
    test_dates = ['2020-12-22', '2022-06-15', '2024-11-15', '2025-04-12']
    
    for date in test_dates:
        age = get_player_age('gordoa01', date)
        print(f'  {date}: age {age}')