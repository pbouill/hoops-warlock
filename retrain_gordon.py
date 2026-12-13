#!/usr/bin/env python3
"""
Retrain Aaron Gordon model with multi-season data and injury context.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.injury_backfill import InjuryReport, init_injury_db
from hoops_warlock.enhanced_player_model import EnhancedPlayerModel

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def load_multi_season_data(player_slug: str, seasons: list[int]) -> pd.DataFrame:
    """Load player data across multiple seasons."""
    with SessionLocal() as session:
        games = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug == player_slug,
            PlayerGameStats.season.in_(seasons),
            ~PlayerGameStats.game_date.like('%season%')  # Filter out aggregates
        ).order_by(PlayerGameStats.game_date).all()
        
        data = []
        for g in games:
            data.append({
                'date': pd.Timestamp(g.game_date),
                'season': g.season,
                'opponent': g.opponent,
                'is_home': g.is_home,
                'result': g.result,
                'MP': g.mp,
                'STL': g.stl,
                'BLK': g.blk,
                'TOV': g.tov,
                'PF': g.pf if hasattr(g, 'pf') else 0,
                'FGM': g.fg,
                'FGA': g.fga,
                '3PM': g.three_pt,
                '3PA': g.three_pta if hasattr(g, 'three_pta') else 0,
                'FTM': g.ft,
                'FTA': g.fta if hasattr(g, 'fta') else 0,
                'OREB': g.orb,
                'DREB': g.drb,
                'WON': g.won,
                'PT_DIFF': g.pt_diff,
            })
        
        df = pd.DataFrame(data)
        return df


def add_injury_features(df: pd.DataFrame, player_slug: str) -> pd.DataFrame:
    """Add injury-related features."""
    with SessionLocal() as session:
        # Get injury history
        injuries = session.query(InjuryReport).filter_by(
            player_slug=player_slug
        ).order_by(InjuryReport.report_date).all()
        
        if not injuries:
            # No injury data, add default columns
            df['days_since_last_injury'] = 999
            df['injury_count_season'] = 0
            df['was_injured_last_game'] = 0
            return df
        
        # Convert injuries to DataFrame for easier manipulation
        injury_dates = [pd.Timestamp(inj.report_date) for inj in injuries]
        
        # Add injury features
        df['days_since_last_injury'] = 999
        df['injury_count_season'] = 0
        df['was_injured_last_game'] = 0
        
        for idx, row in df.iterrows():
            game_date = row['date']
            
            # Days since last injury
            past_injuries = [d for d in injury_dates if d < game_date]
            if past_injuries:
                days_since = (game_date - max(past_injuries)).days
                df.loc[idx, 'days_since_last_injury'] = days_since
            
            # Injury count in current season
            season_injuries = [d for d in injury_dates if d.year == game_date.year]
            df.loc[idx, 'injury_count_season'] = len(season_injuries)
            
            # Was injured in last 3 games
            recent_injuries = [d for d in injury_dates if (game_date - d).days <= 7]
            df.loc[idx, 'was_injured_last_game'] = 1 if recent_injuries else 0
        
        return df


def retrain_gordon_model():
    """Retrain Aaron Gordon model with multi-season data and injury context."""
    logging.basicConfig(level=logging.INFO)
    
    print('=' * 70)
    print('RETRAINING AARON GORDON MODEL')
    print('Multi-season data + injury context')
    print('=' * 70)
    
    # Initialize databases
    init_db()
    init_injury_db()
    
    # Load multi-season data
    seasons = [2020, 2021, 2022, 2023, 2024, 2025]
    print(f'\nLoading data for seasons: {seasons}')
    
    df = load_multi_season_data('gordoa01', seasons)
    print(f'Loaded {len(df)} games')
    
    # Add injury features
    print('\nAdding injury features...')
    df = add_injury_features(df, 'gordoa01')
    
    # Train model
    print('\nTraining model...')
    model = EnhancedPlayerModel('gordoa01', model_type='rf')
    model.train(df, validate=True)
    
    # Predict next game
    print('\nPredicting next game...')
    prediction = model.predict(df)
    
    print(f'\nNext game prediction:')
    for stat, value in prediction.items():
        print(f'  {stat:10s}: {value:6.1f}')
    
    # Save model
    model.save()
    
    print('\n' + '=' * 70)
    print('DONE')


if __name__ == '__main__':
    retrain_gordon_model()