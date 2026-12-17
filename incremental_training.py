#!/usr/bin/env python3
"""
Production incremental training system for hoops-warlock.

Updates player models when new games are added to the Kaggle dataset.
Uses CentralPlayerIndex to load data directly from Kaggle.
"""

import json
import logging
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from hoops_warlock.central_player_index import CentralPlayerIndex

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
MODELS_DIR = Path('./trained_models')
METRICS_DIR = Path('./training_metrics')
MODELS_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)

TARGETS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
MIN_GAMES = 50
TRAIN_SPLIT = 0.8


def load_player_data_from_kaggle(player_slug: str) -> pd.DataFrame:
    """Load player's complete game history from Kaggle."""
    try:
        central_index = CentralPlayerIndex()
        df = central_index.load_player_games(player_slug)
        
        if df.empty:
            logger.warning(f"No data found for {player_slug}")
            return pd.DataFrame()
        
        logger.info(f"Loaded {len(df)} games for {player_slug} from Kaggle")
        
        # Transform to expected format - use actual Kaggle column names
        data = []
        for _, row in df.iterrows():
            data.append({
                'date': pd.Timestamp(row['gameDate']),
                'opponent': row.get('opponentteamName', ''),
                'is_home': int(row.get('home', 0) or 0),
                'MP': float(row.get('numMinutes', 0) or 0),
                'STL': float(row.get('steals', 0) or 0),
                'BLK': float(row.get('blocks', 0) or 0),
                'TOV': float(row.get('turnovers', 0) or 0),
                'PF': float(row.get('foulsPersonal', 0) or 0),
                'FGM': float(row.get('fieldGoalsMade', 0) or 0),
                'FGA': float(row.get('fieldGoalsAttempted', 0) or 0),
                '3PM': float(row.get('threePointersMade', 0) or 0),
                '3PA': float(row.get('threePointersAttempted', 0) or 0),
                'FTM': float(row.get('freeThrowsMade', 0) or 0),
                'FTA': float(row.get('freeThrowsAttempted', 0) or 0),
                'OREB': float(row.get('reboundsOffensive', 0) or 0),
                'DREB': float(row.get('reboundsDefensive', 0) or 0),
                # Additional context columns
                'fieldGoalsPercentage': float(row.get('fieldGoalsPercentage', 0) or 0),
                'freeThrowsPercentage': float(row.get('freeThrowsPercentage', 0) or 0),
                'win': int(row.get('win', 0) or 0),
                'playerteamName': row.get('playerteamName', ''),
                'opponentteamName': row.get('opponentteamName', ''),
            })
        
        return pd.DataFrame(data)
        
    except Exception as e:
        logger.error(f"Failed to load data for {player_slug}: {e}")
        return pd.DataFrame()


def add_rolling_averages(df: pd.DataFrame, windows=[3, 5, 10]) -> pd.DataFrame:
    """Add rolling average features (using PAST games only, not current game)."""
    for window in windows:
        for target in TARGETS:
            # Use shift(1) to avoid data leakage - only use past games
            df[f'{target}_roll{window}'] = df[target].shift(1).rolling(window=window, min_periods=1).mean()
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal features."""
    df = df.sort_values('date').reset_index(drop=True)
    df['days_rest'] = df['date'].diff().dt.days.fillna(0).astype(int)
    df['back_to_back'] = (df['days_rest'] <= 1).astype(int)
    df['game_num'] = range(1, len(df) + 1)
    
    season_start = df['date'].min()
    season_end = df['date'].max()
    df['season_pct'] = ((df['date'] - season_start) / (season_end - season_start)).fillna(0)
    
    return df


def add_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add contextual features: opponent, teammate, age, shooting percentages, etc."""
    
    # Shooting percentages
    if 'fieldGoalsPercentage' in df.columns:
        df['fg_pct'] = df['fieldGoalsPercentage'].fillna(0)
    if 'freeThrowsPercentage' in df.columns:
        df['ft_pct'] = df['freeThrowsPercentage'].fillna(0)
    
    # Opponent team (tokenized)
    if 'opponentteamName' in df.columns:
        df['opponent_team'] = df['opponentteamName'].astype('category').cat.codes
    elif 'opponentteamCity' in df.columns:
        df['opponent_team'] = df['opponentteamCity'].astype('category').cat.codes
    
    # Player age (from birth_date if available)
    if 'birthDate' in df.columns:
        df['birthDate'] = pd.to_datetime(df['birthDate'], errors='coerce')
        df['age'] = ((df['date'] - df['birthDate']).dt.days / 365.25).fillna(25)  # Default to 25 if missing
    
    # Season averages (shifted to avoid leakage)
    for stat in TARGETS:
        df[f'{stat}_season_avg'] = df[stat].shift(1).expanding().mean()
    
    # Recent form (rolling 5 minus season average)
    for stat in ['MP', 'STL', 'BLK', 'TOV']:
        if stat in df.columns:
            df[f'{stat}_form'] = df[stat].shift(1).rolling(5, min_periods=1).mean() - df[f'{stat}_season_avg']
    
    # Minutes trend (5-game minus 10-game rolling average)
    if 'MP' in df.columns:
        df['mp_trend'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP'].shift(1).rolling(10, min_periods=1).mean()
    
    # High usage games (games with >25 minutes in last 10)
    if 'MP' in df.columns:
        df['high_mp_games_r10'] = (df['MP'] > 25).shift(1).rolling(10, min_periods=1).sum()
    
    # Win/Loss
    if 'win' in df.columns:
        df['is_win'] = df['win'].fillna(0)
    
    return df


def incremental_train_player(player_slug: str) -> Optional[Dict]:
    """
    Incrementally update a player's model with all available games from Kaggle.
    
    This function:
    1. Loads all games from Kaggle
    2. Loads existing model if available
    3. Trains new model on complete dataset
    4. Saves updated model and metrics
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"Incremental training for {player_slug}")
    logger.info(f"{'='*70}")
    
    # Load data from Kaggle
    df = load_player_data_from_kaggle(player_slug)
    
    if len(df) < MIN_GAMES:
        logger.warning(f"Skipping {player_slug}: only {len(df)} games (need {MIN_GAMES})")
        return None
    
    # Add features
    df = add_rolling_averages(df)
    df = add_temporal_features(df)
    df = add_context_features(df)
    
    # Define features
    exclude_cols = TARGETS + ['date', 'opponent']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # Split data
    split_idx = int(len(df) * TRAIN_SPLIT)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    if len(train_df) < 30 or len(val_df) < 10:
        logger.warning(f"Skipping {player_slug}: insufficient train/val split")
        return None
    
    # Prepare data
    X_train = train_df[feature_cols].values
    y_train = train_df[TARGETS].values
    X_val = val_df[feature_cols].values
    y_val = val_df[TARGETS].values
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train model
    logger.info(f"Training model on {len(train_df)} games...")
    base_model = RandomForestRegressor(n_estimators=50, min_samples_leaf=3, random_state=42, n_jobs=-1)
    model = MultiOutputRegressor(base_model)
    model.fit(X_train_scaled, y_train)
    
    # Predict and evaluate
    y_pred = model.predict(X_val_scaled)
    
    # Calculate metrics
    metrics = {}
    for i, target in enumerate(TARGETS):
        mae = mean_absolute_error(y_val[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_val[:, i], y_pred[:, i]))
        r2 = r2_score(y_val[:, i], y_pred[:, i])
        metrics[target] = {'mae': mae, 'rmse': rmse, 'r2': r2}
    
    # Save model
    model_path = MODELS_DIR / f'{player_slug}.pkl'
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'target_cols': TARGETS,
        'metrics': metrics,
        'trained_at': datetime.now().isoformat(),
        'total_games': len(df),
        'train_games': len(train_df),
        'val_games': len(val_df),
        'is_incremental': True,
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save metrics
    metrics_path = METRICS_DIR / f'{player_slug}_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"✓ Updated model for {player_slug}")
    logger.info(f"  Total games: {len(df)}")
    logger.info(f"  Train games: {len(train_df)}")
    logger.info(f"  Val games: {len(val_df)}")
    logger.info(f"  Model saved: {model_path}")
    
    return {
        'player_slug': player_slug,
        'total_games': len(df),
        'train_games': len(train_df),
        'val_games': len(val_df),
        'model_path': str(model_path),
        'metrics': metrics,
    }


def main():
    """Main entry point for incremental training."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Incremental training for player models')
    parser.add_argument('--player', type=str, help='Player slug to train')
    parser.add_argument('--all', action='store_true', help='Train all players in roster')
    parser.add_argument('--roster', type=str, default='hoops_warlock/roster_player_mapping.json',
                        help='Path to roster mapping JSON')
    
    args = parser.parse_args()
    
    if not args.player and not args.all:
        parser.print_help()
        return
    
    # Load roster
    with open(args.roster, 'r') as f:
        roster = json.load(f)
    
    if args.player:
        # Train specific player
        if args.player not in roster:
            logger.error(f"Player {args.player} not found in roster")
            return
        
        result = incremental_train_player(args.player)
        if result:
            print(f"\n✓ Successfully updated model for {args.player}")
        else:
            print(f"\n✗ Failed to update model for {args.player}")
    
    elif args.all:
        # Train all players
        logger.info(f"\nStarting incremental training for {len(roster)} players...")
        
        successful = 0
        failed = 0
        
        for i, player_slug in enumerate(roster.keys(), 1):
            logger.info(f"\n[{i}/{len(roster)}] Processing {player_slug}...")
            
            result = incremental_train_player(player_slug)
            if result:
                successful += 1
            else:
                failed += 1
        
        logger.info(f"\n{'='*70}")
        logger.info(f"INCREMENTAL TRAINING COMPLETE")
        logger.info(f"{'='*70}")
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {failed}")
        logger.info(f"Total: {len(roster)}")


if __name__ == '__main__':
    main()
