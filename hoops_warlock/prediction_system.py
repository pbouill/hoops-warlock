#!/usr/bin/env python3
"""
Game-time prediction system with roster confirmation.
Uses box scores for training, confirms rosters at prediction time.

Workflow:
1. Train model on historical box scores (no roster needed)
2. At prediction time:
   a. Confirm active rosters for both teams
   b. Build feature set with current roster context
   c. Predict player performance
"""

import logging
from datetime import datetime
from typing import Optional
import pandas as pd
import numpy as np

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.enhanced_player_model import EnhancedPlayerModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def get_active_rosters(game_date: str, season: int) -> dict[str, list[str]]:
    """
    Get active rosters for a specific game.
    Returns: {team_abbr: [player_slug, ...]}
    
    This would query:
    - Injury reports
    - Active/inactive lists
    - Recent transactions
    """
    # For now, return a simplified version
    # In production, this would:
    # 1. Query Yahoo API for league rosters
    # 2. Check injury reports from NBA API
    # 3. Filter to active players only
    
    with SessionLocal() as session:
        # Get all players who played on this date
        games = session.query(PlayerGameStats).filter(
            PlayerGameStats.season == season,
            PlayerGameStats.game_date == game_date
        ).all()
        
        # Group by team (simplified - using opponent field)
        rosters = {}
        for game in games:
            team = game.opponent  # Simplified
            if team not in rosters:
                rosters[team] = []
            rosters[team].append(game.player_slug)
        
        return rosters


def build_prediction_features(player_slug: str, game_date: str, season: int, 
                              opponent_team: str) -> pd.DataFrame:
    """
    Build feature set for prediction with current roster context.
    
    Args:
        player_slug: Player to predict
        game_date: Date of upcoming game (YYYY-MM-DD)
        season: Season year
        opponent_team: Opponent team abbreviation
    
    Note: This builds the base dataframe. The model's predict() method will
    add teammate/opponent context via _add_teammate_context and _add_opponent_context.
    """
    with SessionLocal() as session:
        # Get player's historical games
        player_games = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug == player_slug,
            PlayerGameStats.season == season
        ).order_by(PlayerGameStats.game_date).all()
        
        # Build dataframe
        data = []
        for g in player_games:
            data.append({
                'date': pd.Timestamp(g.game_date),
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
        
        # NOTE: Don't add teammate/opponent context here
        # The model's predict() method will add it via _add_teammate_context and _add_opponent_context
        # This avoids duplicate columns
        
        return df


def get_teammates_for_prediction(player_slug: str, game_date: str, season: int) -> list[str]:
    """Get active teammates for prediction."""
    # Simplified - in production would check injury reports
    from hoops_warlock.team_roster import get_teammates
    return get_teammates(player_slug, season)


def get_opponents_for_prediction(opponent_team: str, game_date: str, season: int) -> list[str]:
    """Get active opponents for prediction."""
    # Simplified - in production would check injury reports
    from hoops_warlock.team_roster import TEAM_MAPPING
    return [slug for slug, team in TEAM_MAPPING.items() if team == opponent_team]


def predict_game(player_slug: str, game_date: str, season: int, opponent_team: str) -> dict:
    """
    Predict player performance for upcoming game.
    
    Workflow:
    1. Confirm rosters (injury reports, active lists)
    2. Build features with current roster context
    3. Load trained model
    4. Predict
    """
    logger.info(f'Predicting {player_slug} for {game_date} vs {opponent_team}')
    
    # Step 1: Confirm rosters
    rosters = get_active_rosters(game_date, season)
    logger.info(f'Confirmed rosters: {len(rosters)} teams')
    
    # Step 2: Build features
    df = build_prediction_features(player_slug, game_date, season, opponent_team)
    logger.info(f'Built features: {len(df)} games')
    
    # Step 3: Load model
    model = EnhancedPlayerModel.load(player_slug, 'rf')
    logger.info(f'Loaded model trained on {len(model.training_history)} runs')
    
    # Step 4: Predict
    prediction = model.predict(df)
    logger.info(f'Prediction complete')
    
    return prediction


def main():
    """Demo: Predict Aaron Gordon's next game."""
    logging.basicConfig(level=logging.INFO)
    
    init_db()
    
    print('=' * 70)
    print('GAME-TIME PREDICTION SYSTEM')
    print('=' * 70)
    
    # Predict Aaron Gordon's next game
    prediction = predict_game(
        player_slug='gordoa01',
        game_date='2024-11-15',
        season=2024,
        opponent_team='LAL'
    )
    
    print(f'\nPrediction for Aaron Gordon vs LAL:')
    for stat, value in prediction.items():
        print(f'  {stat:10s}: {value:6.1f}')
    
    print('\n' + '=' * 70)
    print('DONE')


if __name__ == '__main__':
    main()