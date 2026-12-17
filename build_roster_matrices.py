#!/usr/bin/env python3
"""
Build individual player matrices for roster players only.

For each game in a roster player's history, builds:
- Teammate matrix: individual players on the same team in recent games
- Opponent matrix: individual players on the opposing team in recent games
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
MATRICES_DIR = Path('./roster_matrices')
MATRICES_DIR.mkdir(exist_ok=True)

# Basic stats to include in matrices
BASIC_STATS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']

# Roster players
ROSTER_PLAYERS = [
    'vanvlefr01', 'wigginsa01', 'reavesau01', 'tatumj01', 'wilzi01',
    'kumingaj', 'sabonis01', 'barnes01', 'brooksd', 'barrettR01',
    'morantja01', 'ingrambr01', 'deroznde01', 'gordoa01', 'brownj01',
    'banchero01'
]


class PlayerTokenizer:
    """Tokenize player IDs."""
    
    def __init__(self):
        self.player_id_to_token = {}
        self.token_to_player_id = {}
        self.next_token = 0
        
    def tokenize_player(self, person_id) -> int:
        """Assign a token to a player ID."""
        person_id = int(person_id)
        if person_id not in self.player_id_to_token:
            self.player_id_to_token[person_id] = self.next_token
            self.token_to_player_id[self.next_token] = person_id
            self.next_token += 1
        
        return self.player_id_to_token[person_id]


def build_matrix(games_df: pd.DataFrame, tokenizer: PlayerTokenizer) -> pd.DataFrame:
    """Build a matrix from a DataFrame of games."""
    if games_df.empty:
        return pd.DataFrame()
    
    # Convert numeric columns
    numeric_cols = ['numMinutes', 'steals', 'blocks', 'turnovers', 'foulsPersonal',
                    'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 
                    'threePointersAttempted', 'freeThrowsMade', 'freeThrowsAttempted',
                    'reboundsOffensive', 'reboundsDefensive']
    
    games_df = games_df.copy()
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
    
    # Rename columns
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
    
    # Reorder columns
    columns = ['player_token'] + BASIC_STATS
    player_stats = player_stats[columns]
    
    return player_stats


def build_roster_matrices(full_dataset: pd.DataFrame, roster_person_ids: Dict[str, int]) -> Dict:
    """Build matrices for roster players only."""
    logger.info("Building matrices for roster players...")
    
    # Convert to datetime
    full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    tokenizer = PlayerTokenizer()
    roster_matrices = {}
    
    for player_slug, person_id in roster_person_ids.items():
        logger.info(f"Building matrices for {player_slug} (personId={person_id})...")
        
        # Get player's games
        player_games = full_dataset[full_dataset['personId'] == person_id].copy()
        player_games = player_games.sort_values('gameDate')
        
        if len(player_games) == 0:
            logger.warning(f"No games found for {player_slug}")
            continue
        
        # Build matrices for each game
        game_matrices = []
        
        for idx, row in player_games.iterrows():
            game_date = row['gameDate']
            player_team = row['playerteamName']
            opponent_team = row['opponentteamName']
            
            # Get teammate games: same team, before this date, excluding this player
            teammate_games = full_dataset[
                (full_dataset['playerteamName'] == player_team) &
                (full_dataset['gameDate'] < game_date) &
                (full_dataset['personId'] != person_id)
            ].tail(100)  # Last 100 games
            
            # Get opponent games: opponent team, before this date
            opponent_games = full_dataset[
                (full_dataset['playerteamName'] == opponent_team) &
                (full_dataset['gameDate'] < game_date)
            ].tail(100)  # Last 100 games
            
            # Build matrices
            teammate_matrix = build_matrix(teammate_games, tokenizer)
            opponent_matrix = build_matrix(opponent_games, tokenizer)
            
            game_matrices.append({
                'game_date': game_date,
                'teammate_matrix': teammate_matrix,
                'opponent_matrix': opponent_matrix,
            })
        
        roster_matrices[player_slug] = {
            'person_id': person_id,
            'total_games': len(player_games),
            'game_matrices': game_matrices,
        }
        
        logger.info(f"Built {len(game_matrices)} game matrices for {player_slug}")
    
    return {
        'roster_matrices': roster_matrices,
        'tokenizer': tokenizer,
    }


def main():
    """Main entry point."""
    logger.info("="*70)
    logger.info("BUILDING ROSTER PLAYER MATRICES")
    logger.info("="*70)
    
    # Load full dataset
    logger.info("Loading full Kaggle dataset...")
    central_index = CentralPlayerIndex()
    full_dataset = central_index.load_kaggle_data_in_memory('PlayerStatistics.csv')
    
    # Convert gameDate to datetime
    full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    
    logger.info(f"Loaded {len(full_dataset)} total games")
    
    # Get roster player IDs from database
    import sqlite3
    conn = sqlite3.connect('app.db')
    cursor = conn.cursor()
    
    roster_person_ids = {}
    for slug in ROSTER_PLAYERS:
        cursor.execute("SELECT kaggle_person_id FROM players WHERE player_slug = ?", (slug,))
        row = cursor.fetchone()
        if row:
            roster_person_ids[slug] = int(row[0])
    
    conn.close()
    
    logger.info(f"Found {len(roster_person_ids)} roster players")
    
    # Build matrices
    matrices = build_roster_matrices(full_dataset, roster_person_ids)
    
    # Save to disk
    logger.info("Saving roster matrices...")
    
    with open(MATRICES_DIR / 'roster_matrices.pkl', 'wb') as f:
        pickle.dump(matrices, f)
    
    logger.info("="*70)
    logger.info("ROSTER MATRIX BUILDING COMPLETE")
    logger.info("="*70)
    logger.info(f"Saved to: {MATRICES_DIR}")
    logger.info(f"Total players tokenized: {len(matrices['tokenizer'].player_id_to_token)}")


if __name__ == '__main__':
    main()