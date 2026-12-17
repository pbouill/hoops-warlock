#!/usr/bin/env python3
"""
Benchmark hybrid approach: team aggregates + individual player context.

Tests the combination of:
- Team-level aggregates (team_pts_avg, team_reb_avg, team_ast_avg)
- Individual player context (top N teammates by minutes, key matchup players)
"""

import time
import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

from hoops_warlock.central_player_index import CentralPlayerIndex

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
MODELS_DIR = Path('./trained_models')
AGGREGATES_DIR = Path('./precomputed_aggregates')
MODELS_DIR.mkdir(exist_ok=True)

TARGETS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
MIN_GAMES = 50
TRAIN_SPLIT = 0.8

# Test with a few players
TEST_PLAYERS = ['tatumj01', 'deroznde01', 'banchero01']


def approach_hybrid(df: pd.DataFrame, team_aggregates: pd.DataFrame, full_dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Hybrid approach: team aggregates + individual player context.
    
    Includes:
    - Team-level aggregates (fast, pre-computed)
    - Top N teammates by minutes (individual context)
    - Key opponent players (individual context)
    """
    df = df.copy()
    
    # Map Kaggle column names to target names
    df['MP'] = pd.to_numeric(df['numMinutes'], errors='coerce').fillna(0)
    df['STL'] = pd.to_numeric(df['steals'], errors='coerce').fillna(0)
    df['BLK'] = pd.to_numeric(df['blocks'], errors='coerce').fillna(0)
    df['TOV'] = pd.to_numeric(df['turnovers'], errors='coerce').fillna(0)
    df['PF'] = pd.to_numeric(df['foulsPersonal'], errors='coerce').fillna(0)
    df['FGM'] = pd.to_numeric(df['fieldGoalsMade'], errors='coerce').fillna(0)
    df['FGA'] = pd.to_numeric(df['fieldGoalsAttempted'], errors='coerce').fillna(0)
    df['3PM'] = pd.to_numeric(df['threePointersMade'], errors='coerce').fillna(0)
    df['3PA'] = pd.to_numeric(df['threePointersAttempted'], errors='coerce').fillna(0)
    df['FTM'] = pd.to_numeric(df['freeThrowsMade'], errors='coerce').fillna(0)
    df['FTA'] = pd.to_numeric(df['freeThrowsAttempted'], errors='coerce').fillna(0)
    df['OREB'] = pd.to_numeric(df['reboundsOffensive'], errors='coerce').fillna(0)
    df['DREB'] = pd.to_numeric(df['reboundsDefensive'], errors='coerce').fillna(0)
    
    # Basic features
    df['date'] = pd.to_datetime(df['gameDate'])
    df['days_rest'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
    df['back_to_back'] = (df['days_rest'] <= 1).astype(int)
    df['game_num'] = range(1, len(df) + 1)
    df['season_pct'] = df['game_num'] / len(df)
    df['is_home'] = df['home'].fillna(0)
    
    # Rolling averages
    for window in [3, 5, 10]:
        for stat in TARGETS:
            df[f'{stat}_r{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()
    
    # Team aggregates (fast, pre-computed)
    df = df.merge(
        team_aggregates[['team_name', 'game_date', 'team_pts_avg', 'team_reb_avg', 'team_ast_avg']],
        left_on=['playerteamName', 'date'],
        right_on=['team_name', 'game_date'],
        how='left'
    )
    
    df['team_pts_avg'] = df['team_pts_avg'].fillna(0)
    df['team_reb_avg'] = df['team_reb_avg'].fillna(0)
    df['team_ast_avg'] = df['team_ast_avg'].fillna(0)
    
    df = df.drop(['team_name', 'game_date'], axis=1, errors='ignore')
    
    # Individual player context (slower, on-demand)
    player_id = df['personId'].iloc[0]
    
    teammate_features = []
    opponent_features = []
    
    for idx, row in df.iterrows():
        game_date = row['date']
        player_team = row.get('playerteamName', '')
        opponent_team = row.get('opponentteamName', '')
        
        # Get top 5 teammates by minutes in last 10 games
        teammate_games = full_dataset[
            (full_dataset['playerteamName'] == player_team) &
            (full_dataset['gameDate'] < game_date) &
            (full_dataset['personId'] != player_id)
        ].tail(50)
        
        if len(teammate_games) > 0:
            # Get top 5 teammates by minutes
            teammate_mp = pd.to_numeric(teammate_games['numMinutes'], errors='coerce').fillna(0)
            top_teammates = teammate_games.loc[teammate_mp.nlargest(5).index]
            
            # Aggregate their stats - include all fantasy-relevant stats
            teammate_features.append({
                'top_teammate_mp_avg': pd.to_numeric(top_teammates['numMinutes'], errors='coerce').fillna(0).mean(),
                'top_teammate_pts_avg': pd.to_numeric(top_teammates['points'], errors='coerce').fillna(0).mean(),
                'top_teammate_reb_avg': pd.to_numeric(top_teammates['reboundsTotal'], errors='coerce').fillna(0).mean(),
                'top_teammate_ast_avg': pd.to_numeric(top_teammates['assists'], errors='coerce').fillna(0).mean(),
                'top_teammate_stl_avg': pd.to_numeric(top_teammates['steals'], errors='coerce').fillna(0).mean(),
                'top_teammate_blk_avg': pd.to_numeric(top_teammates['blocks'], errors='coerce').fillna(0).mean(),
                'top_teammate_tov_avg': pd.to_numeric(top_teammates['turnovers'], errors='coerce').fillna(0).mean(),
                'top_teammate_3pm_avg': pd.to_numeric(top_teammates['threePointersMade'], errors='coerce').fillna(0).mean(),
            })
        else:
            teammate_features.append({
                'top_teammate_mp_avg': 0,
                'top_teammate_pts_avg': 0,
                'top_teammate_reb_avg': 0,
                'top_teammate_ast_avg': 0,
                'top_teammate_stl_avg': 0,
                'top_teammate_blk_avg': 0,
                'top_teammate_tov_avg': 0,
                'top_teammate_3pm_avg': 0,
            })
        
        # Get top 5 opponents by minutes in last 10 games
        opponent_games = full_dataset[
            (full_dataset['playerteamName'] == opponent_team) &
            (full_dataset['gameDate'] < game_date)
        ].tail(50)
        
        if len(opponent_games) > 0:
            # Get top 5 opponents by minutes
            opponent_mp = pd.to_numeric(opponent_games['numMinutes'], errors='coerce').fillna(0)
            top_opponents = opponent_games.loc[opponent_mp.nlargest(5).index]
            
            # Aggregate their stats - include all fantasy-relevant stats
            opponent_features.append({
                'top_opponent_mp_avg': pd.to_numeric(top_opponents['numMinutes'], errors='coerce').fillna(0).mean(),
                'top_opponent_pts_avg': pd.to_numeric(top_opponents['points'], errors='coerce').fillna(0).mean(),
                'top_opponent_reb_avg': pd.to_numeric(top_opponents['reboundsTotal'], errors='coerce').fillna(0).mean(),
                'top_opponent_ast_avg': pd.to_numeric(top_opponents['assists'], errors='coerce').fillna(0).mean(),
                'top_opponent_stl_avg': pd.to_numeric(top_opponents['steals'], errors='coerce').fillna(0).mean(),
                'top_opponent_blk_avg': pd.to_numeric(top_opponents['blocks'], errors='coerce').fillna(0).mean(),
                'top_opponent_tov_avg': pd.to_numeric(top_opponents['turnovers'], errors='coerce').fillna(0).mean(),
                'top_opponent_3pm_avg': pd.to_numeric(top_opponents['threePointersMade'], errors='coerce').fillna(0).mean(),
            })
        else:
            opponent_features.append({
                'top_opponent_mp_avg': 0,
                'top_opponent_pts_avg': 0,
                'top_opponent_reb_avg': 0,
                'top_opponent_ast_avg': 0,
                'top_opponent_stl_avg': 0,
                'top_opponent_blk_avg': 0,
                'top_opponent_tov_avg': 0,
                'top_opponent_3pm_avg': 0,
            })
    
    teammate_df = pd.DataFrame(teammate_features, index=df.index)
    opponent_df = pd.DataFrame(opponent_features, index=df.index)
    
    df = pd.concat([df, teammate_df, opponent_df], axis=1)
    
    return df


def train_and_evaluate(player_slug: str, full_dataset: pd.DataFrame, team_aggregates: pd.DataFrame) -> Dict:
    """Train and evaluate the hybrid approach."""
    logger.info(f"\n{'='*70}")
    logger.info(f"Testing hybrid approach for {player_slug}")
    logger.info(f"{'='*70}")
    
    # Load player games
    central_index = CentralPlayerIndex()
    df = central_index.load_player_games(player_slug)
    
    if len(df) < MIN_GAMES:
        logger.warning(f"Skipping {player_slug}: only {len(df)} games")
        return None
    
    # Convert numeric columns
    for col in TARGETS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # Apply hybrid approach
    start_time = time.time()
    df = approach_hybrid(df, team_aggregates, full_dataset)
    feature_time = time.time() - start_time
    
    # Define features
    exclude_cols = TARGETS + ['date', 'gameDate', 'comment', 'gameId', 'personId', 
                              'firstName', 'lastName', 'playerteamCity', 'playerteamName',
                              'opponentteamCity', 'opponentteamName', 'gameType', 'gameLabel',
                              'gameSubLabel', 'seriesGameNumber', 'playerteamId', 'opponentteamId',
                              'startingPosition', 'fieldGoalsAttempted', 'fieldGoalsMade',
                              'threePointersAttempted', 'threePointersMade', 'freeThrowsAttempted',
                              'freeThrowsMade', 'reboundsDefensive', 'reboundsOffensive',
                              'foulsPersonal', 'plusMinusPoints', 'gameDateTimeEst', 'win', 'home']
    
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64, int, float]]
    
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
    start_time = time.time()
    base_model = RandomForestRegressor(n_estimators=50, min_samples_leaf=3, random_state=42, n_jobs=-1)
    model = MultiOutputRegressor(base_model)
    model.fit(X_train_scaled, y_train)
    train_time = time.time() - start_time
    
    # Predict
    start_time = time.time()
    y_pred = model.predict(X_val_scaled)
    predict_time = time.time() - start_time
    
    # Calculate metrics
    r2_scores = []
    for i, target in enumerate(TARGETS):
        r2 = r2_score(y_val[:, i], y_pred[:, i])
        r2_scores.append(r2)
    
    avg_r2 = np.mean(r2_scores)
    
    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"Feature engineering: {feature_time:.2f}s")
    logger.info(f"Training: {train_time:.2f}s")
    logger.info(f"Prediction: {predict_time:.2f}s")
    logger.info(f"Average R²: {avg_r2:.3f}")
    
    return {
        'player_slug': player_slug,
        'num_features': len(feature_cols),
        'feature_time': feature_time,
        'train_time': train_time,
        'predict_time': predict_time,
        'avg_r2': avg_r2,
        'total_games': len(df),
    }


def main():
    """Main benchmark."""
    logger.info("="*70)
    logger.info("BENCHMARKING HYBRID APPROACH")
    logger.info("="*70)
    
    # Load full dataset
    logger.info("Loading full Kaggle dataset...")
    central_index = CentralPlayerIndex()
    full_dataset = central_index.load_kaggle_data_in_memory('PlayerStatistics.csv')
    full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
    logger.info(f"Loaded {len(full_dataset)} total games")
    
    # Load team aggregates
    logger.info("Loading team aggregates...")
    with open(AGGREGATES_DIR / 'team_aggregates.pkl', 'rb') as f:
        team_aggregates = pickle.load(f)['team_aggregates']
    logger.info(f"Loaded {len(team_aggregates)} team aggregates")
    
    results = []
    
    # Test each player
    for player_slug in TEST_PLAYERS:
        result = train_and_evaluate(player_slug, full_dataset, team_aggregates)
        if result:
            results.append(result)
    
    # Print summary
    logger.info("\n" + "="*70)
    logger.info("HYBRID APPROACH SUMMARY")
    logger.info("="*70)
    
    if results:
        avg_features = np.mean([r['num_features'] for r in results])
        avg_feature_time = np.mean([r['feature_time'] for r in results])
        avg_train_time = np.mean([r['train_time'] for r in results])
        avg_predict_time = np.mean([r['predict_time'] for r in results])
        avg_r2 = np.mean([r['avg_r2'] for r in results])
        
        logger.info(f"Average features: {avg_features:.0f}")
        logger.info(f"Average feature time: {avg_feature_time:.2f}s")
        logger.info(f"Average train time: {avg_train_time:.2f}s")
        logger.info(f"Average predict time: {avg_predict_time:.2f}s")
        logger.info(f"Average R²: {avg_r2:.3f}")
    
    # Save results
    with open('hybrid_benchmark_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    logger.info("\nResults saved to hybrid_benchmark_results.pkl")


if __name__ == '__main__':
    main()