#!/usr/bin/env python3
"""
Build individual player matrices for teammates and opponents.

For each game date, builds:
- Teammate matrix: rows = individual players, columns = tokenized IDs + basic stats
- Opponent matrix: rows = individual players, columns = tokenized IDs + basic stats

Uses point-in-time correctness (only data before the target date).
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
MATRICES_DIR = Path('./player_matrices')
MATRICES_DIR.mkdir(exist_ok=True)

# Basic stats to include in matrices
BASIC_STATS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']


class PlayerTokenizer:
    """Tokenize player IDs and build matrices."""
    
    def __init__(self):
        self.player_id_to_token = {}
        self.token_to_player_id = {}
        self.next_token = 0
        
    def tokenize_player(self, person_id: int) -> int:
        """Assign a token to a player ID."""
        if person_id not in self.player_id_to_token:
            self.player_id_to_token[person_id] = self.next_token
            self.token_to_player_id[self.next_token] = person_id
            self.next_token += 1
        
        return self.player_id_to_token[person_id]
    
    def get_token(self, person_id: int) -> int:
        """Get token for a player ID, or -1 if not found."""
        return self.player_id_to_token.get(person_id, -1)


def build_game_matrices(full_dataset: pd.DataFrame, tokenizer: PlayerTokenizer) -> Dict[str, pd.DataFrame]:
    """
    Build teammate and opponent matrices for each game.
    
    For each game, we create:
    - Teammate matrix: all players on the same team in the last 10 games before this game
    - Opponent matrix: all players on the opposing team in the last 10 games before this game
    """
    logger.info("Building game matrices...")
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(full_dataset['gameDate']):
        full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    # Sort by date
    full_dataset = full_dataset.sort_values('gameDate')
    
    # Get all unique game dates
    unique_dates = sorted(full_dataset['gameDate'].unique())
    logger.info(f"Building matrices for {len(unique_dates)} unique game dates...")
    
    # Build matrices for each date
    game_matrices = []
    
    for idx, row in full_dataset.iterrows():
        game_date = row['gameDate']
        player_id = row['personId']
        player_team = row['playerteamName']
        opponent_team = row['opponentteamName']
        
        # Get teammate matrix: players on the same team in the last 10 games before this date
        teammate_games = full_dataset[
            (full_dataset['playerteamName'] == player_team) &
            (full_dataset['gameDate'] < game_date) &
            (full_dataset['personId'] != player_id)  # Exclude the player themselves
        ].tail(10 * 10)  # Last 10 games, ~10 players per game
        
        # Get opponent matrix: players on the opponent team in the last 10 games before this date
        opponent_games = full_dataset[
            (full_dataset['playerteamName'] == opponent_team) &
            (full_dataset['gameDate'] < game_date)
        ].tail(10 * 10)  # Last 10 games, ~10 players per game
        
        # Build teammate matrix
        teammate_matrix = build_matrix(teammate_games, tokenizer)
        
        # Build opponent matrix
        opponent_matrix = build_matrix(opponent_games, tokenizer)
        
        # Store the matrices
        game_matrices.append({
            'game_date': game_date,
            'player_id': player_id,
            'player_team': player_team,
            'opponent_team': opponent_team,
            'teammate_matrix': teammate_matrix,
            'opponent_matrix': opponent_matrix,
        })
        
        if idx % 10000 == 0:
            logger.info(f"Processed {idx} / {len(full_dataset)} games...")
    
    logger.info(f"Built matrices for {len(game_matrices)} games")
    
    return {'game_matrices': game_matrices, 'tokenizer': tokenizer}


def build_matrix(games_df: pd.DataFrame, tokenizer: PlayerTokenizer) -> pd.DataFrame:
    """
    Build a matrix from a DataFrame of games.
    
    Returns a DataFrame with:
    - Rows: individual players
    - Columns: tokenized ID + basic stats (MP, STL, BLK, etc.)
    """
    if games_df.empty:
        return pd.DataFrame()
    
    # Convert numeric columns
    numeric_cols = ['numMinutes', 'steals', 'blocks', 'turnovers', 'foulsPersonal',
                    'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 
                    'threePointersAttempted', 'freeThrowsMade', 'freeThrowsAttempted',
                    'reboundsOffensive', 'reboundsDefensive']
    
    for col in numeric_cols:
        if col in games_df.columns:
            games_df[col] = pd.to_numeric(games_df[col], errors='coerce').fillna(0)
    
    # Aggregate stats for each player
    player_stats = games_df.groupby('personId').agg({
        'numMinutes': 'mean',
        'steals': 'mean',
        'blocks': 'mean',
        'turnovers': 'mean',
        'foulsPersonal': 'mean',
        'fieldGoalsMade': 'mean',
        'fieldGoalsAttempted': 'mean',
        'threePointersMade': 'mean',
        'threePointersAttempted': 'mean',
        'freeThrowsMade': 'mean',
        'freeThrowsAttempted': 'mean',
        'reboundsOffensive': 'mean',
        'reboundsDefensive': 'mean',
    }).reset_index()
    
    # Rename columns to match BASIC_STATS
    column_mapping = {
        'numMinutes': 'MP',
        'steals': 'STL',
        'blocks': 'BLK',
        'turnovers': 'TOV',
        'foulsPersonal': 'PF',
        'fieldGoalsMade': 'FGM',
        'fieldGoalsAttempted': 'FGA',
        'threePointersMade': '3PM',
        'threePointersAttempted': '3PA',
        'freeThrowsMade': 'FTM',
        'freeThrowsAttempted': 'FTA',
        'reboundsOffensive': 'OREB',
        'reboundsDefensive': 'DREB',
    }
    
    player_stats = player_stats.rename(columns=column_mapping)
    
    # Add tokenized player ID
    player_stats['player_token'] = player_stats['personId'].apply(tokenizer.tokenize_player)
    
    # Reorder columns: token first, then stats
    columns = ['player_token'] + BASIC_STATS
    player_stats = player_stats[columns]
    
    return player_stats


def main():
    """Main entry point."""
    logger.info("="*70)
    logger.info("BUILDING PLAYER MATRICES")
    logger.info("="*70)
    
    # Load full dataset
    logger.info("Loading full Kaggle dataset...")
    central_index = CentralPlayerIndex()
    full_dataset = central_index.load_kaggle_data_in_memory('PlayerStatistics.csv')
    
    # Convert gameDate to datetime
    full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    logger.info(f"Loaded {len(full_dataset)} total games")
    
    # Build matrices
    tokenizer = PlayerTokenizer()
    matrices = build_game_matrices(full_dataset, tokenizer)
    
    # Save to disk
    logger.info("Saving player matrices...")
    
    with open(MATRICES_DIR / 'game_matrices.pkl', 'wb') as f:
        pickle.dump(matrices, f)
    
    # Save tokenizer separately for reference
    with open(MATRICES_DIR / 'tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    
    logger.info("="*70)
    logger.info("MATRIX BUILDING COMPLETE")
    logger.info("="*70)
    logger.info(f"Saved to: {MATRICES_DIR}")
    logger.info(f"Total players tokenized: {len(tokenizer.player_id_to_token)}")


if __name__ == '__main__':
    main()