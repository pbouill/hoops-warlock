#!/usr/bin/env python3
"""
Pre-compute teammate and opponent aggregates for efficient training.

This script builds lookup tables that can be used during training without
scanning the full dataset for each game.
"""

import pandas as pd
import numpy as np
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

from hoops_warlock.central_player_index import CentralPlayerIndex

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Output directory
AGGREGATES_DIR = Path('./precomputed_aggregates')
AGGREGATES_DIR.mkdir(exist_ok=True)


def precompute_team_aggregates(full_dataset: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Pre-compute team-level aggregates for each date.
    
    For each team and date, compute:
    - Average points, rebounds, assists, steals, blocks, turnovers per player
    - Team shooting percentages
    - This allows fast lookup during training
    """
    logger.info("Pre-computing team aggregates...")
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(full_dataset['gameDate']):
        full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    # Convert numeric columns
    numeric_cols = ['points', 'reboundsTotal', 'assists', 'steals', 'blocks', 'turnovers',
                    'fieldGoalsPercentage', 'freeThrowsPercentage', 'threePointersPercentage']
    
    for col in numeric_cols:
        if col in full_dataset.columns:
            full_dataset[col] = pd.to_numeric(full_dataset[col], errors='coerce').fillna(0)
    
    # Group by team and date
    team_date_groups = full_dataset.groupby(['playerteamName', 'gameDate'])
    
    # Compute aggregates
    team_aggregates = team_date_groups.agg({
        'points': 'mean',
        'reboundsTotal': 'mean',
        'assists': 'mean',
        'steals': 'mean',
        'blocks': 'mean',
        'turnovers': 'mean',
        'fieldGoalsPercentage': 'mean',
        'freeThrowsPercentage': 'mean',
        'threePointersPercentage': 'mean',
        'personId': 'count'  # Number of players
    }).reset_index()
    
    team_aggregates.columns = ['team_name', 'game_date', 'team_pts_avg', 'team_reb_avg', 
                               'team_ast_avg', 'team_stl_avg', 'team_blk_avg', 'team_tov_avg',
                               'team_fg_pct', 'team_ft_pct', 'team_3p_pct', 'num_players']
    
    logger.info(f"Computed aggregates for {len(team_aggregates)} team-date combinations")
    
    return {'team_aggregates': team_aggregates}


def precompute_opponent_aggregates(full_dataset: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Pre-compute opponent-level aggregates for each date.
    
    For each opponent team and date, compute:
    - Average points, rebounds, assists of all players on that team
    """
    logger.info("Pre-computing opponent aggregates...")
    
    # Use the same team aggregates (opponents are just teams)
    # The lookup will be different - we look up by opponent name instead of player's team
    return {}  # We'll reuse team_aggregates


def precompute_player_recent_stats(full_dataset: pd.DataFrame, window: int = 10) -> Dict[str, pd.DataFrame]:
    """
    Pre-compute recent stats for each player up to each date.
    
    For each player and date, compute:
    - Average stats from the last N games before that date
    """
    logger.info(f"Pre-computing player recent stats (window={window})...")
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(full_dataset['gameDate']):
        full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    # Sort by player and date
    full_dataset = full_dataset.sort_values(['personId', 'gameDate'])
    
    # For each player, compute rolling averages
    player_stats = []
    
    for person_id in full_dataset['personId'].unique():
        player_games = full_dataset[full_dataset['personId'] == person_id].copy()
        
        # Compute rolling averages (shifted to avoid leakage)
        player_games['pts_r10'] = player_games['points'].shift(1).rolling(window, min_periods=1).mean()
        player_games['reb_r10'] = player_games['reboundsTotal'].shift(1).rolling(window, min_periods=1).mean()
        player_games['ast_r10'] = player_games['assists'].shift(1).rolling(window, min_periods=1).mean()
        
        player_stats.append(player_games[['personId', 'gameDate', 'pts_r10', 'reb_r10', 'ast_r10']])
    
    player_recent = pd.concat(player_stats, ignore_index=True)
    
    logger.info(f"Computed recent stats for {len(player_recent)} player-date combinations")
    
    return {'player_recent': player_recent}


def main():
    """Main entry point."""
    logger.info("="*70)
    logger.info("PRE-COMPUTING AGGREGATES")
    logger.info("="*70)
    
    # Load full dataset
    logger.info("Loading full Kaggle dataset...")
    central_index = CentralPlayerIndex()
    full_dataset = central_index.load_kaggle_data_in_memory('PlayerStatistics.csv')
    
    # Convert gameDate to datetime
    full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    logger.info(f"Loaded {len(full_dataset)} total games")
    
    # Pre-compute aggregates
    team_agg = precompute_team_aggregates(full_dataset)
    player_recent = precompute_player_recent_stats(full_dataset, window=10)
    
    # Save to disk
    logger.info("Saving pre-computed aggregates...")
    
    with open(AGGREGATES_DIR / 'team_aggregates.pkl', 'wb') as f:
        pickle.dump(team_agg, f)
    
    with open(AGGREGATES_DIR / 'player_recent.pkl', 'wb') as f:
        pickle.dump(player_recent, f)
    
    logger.info("="*70)
    logger.info("PRE-COMPUTATION COMPLETE")
    logger.info("="*70)
    logger.info(f"Saved to: {AGGREGATES_DIR}")


if __name__ == '__main__':
    main()