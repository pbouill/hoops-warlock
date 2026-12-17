#!/usr/bin/env python3
"""
Benchmark different teammate/opponent context approaches.

Tests:
1. No context (baseline)
2. Team aggregates (pre-computed)
3. Individual player matrices (on-demand)

For each approach, measures:
- Training time
- Prediction time
- Model accuracy (R²)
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
MATRICES_DIR = Path('./roster_matrices')
MODELS_DIR.mkdir(exist_ok=True)

TARGETS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
MIN_GAMES = 50
TRAIN_SPLIT = 0.8

# Test with a few players
TEST_PLAYERS = ['tatumj01', 'deroznde01', 'banchero01']


def approach_1_no_context(df: pd.DataFrame) -> pd.DataFrame:
    """Approach 1: No teammate/opponent context."""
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
    
    return df


def approach_2_team_aggregates(df: pd.DataFrame, team_aggregates: pd.DataFrame) -> pd.DataFrame:
    """Approach 2: Team-level aggregates."""
    df = approach_1_no_context(df)
    
    # Merge team aggregates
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
    
    return df


def approach_3_individual_matrices(df: pd.DataFrame, full_dataset: pd.DataFrame) -> pd.DataFrame:
    """Approach 3: Individual player matrices (on-demand)."""
    df = approach_1_no_context(df)
    
    # For each game, build teammate and opponent matrices
    # This is the slow approach - we'll benchmark it
    
    player_id = df['personId'].iloc[0]
    
    teammate_stats = []
    opponent_stats = []
    
    for idx, row in df.iterrows():
        game_date = row['date']
        player_team = row.get('playerteamName', '')
        opponent_team = row.get('opponentteamName', '')
        
        # Teammate games
        teammate_games = full_dataset[
            (full_dataset['playerteamName'] == player_team) &
            (full_dataset['gameDate'] < game_date) &
            (full_dataset['personId'] != player_id)
        ].tail(50)
        
        # Opponent games
        opponent_games = full_dataset[
            (full_dataset['playerteamName'] == opponent_team) &
            (full_dataset['gameDate'] < game_date)
        ].tail(50)
        
        # Aggregate teammate stats
        if len(teammate_games) > 0:
            # Convert to numeric
            mp_col = pd.to_numeric(teammate_games['numMinutes'], errors='coerce').fillna(0)
            pts_col = pd.to_numeric(teammate_games['points'], errors='coerce').fillna(0)
            
            teammate_stats.append({
                'teammate_count': len(teammate_games['personId'].unique()),
                'teammate_avg_mp': mp_col.mean(),
                'teammate_avg_pts': pts_col.mean(),
            })
        else:
            teammate_stats.append({
                'teammate_count': 0,
                'teammate_avg_mp': 0,
                'teammate_avg_pts': 0,
            })
        
        # Aggregate opponent stats
        if len(opponent_games) > 0:
            # Convert to numeric
            mp_col = pd.to_numeric(opponent_games['numMinutes'], errors='coerce').fillna(0)
            pts_col = pd.to_numeric(opponent_games['points'], errors='coerce').fillna(0)
            
            opponent_stats.append({
                'opponent_count': len(opponent_games['personId'].unique()),
                'opponent_avg_mp': mp_col.mean(),
                'opponent_avg_pts': pts_col.mean(),
            })
        else:
            opponent_stats.append({
                'opponent_count': 0,
                'opponent_avg_mp': 0,
                'opponent_avg_pts': 0,
            })
    
    teammate_df = pd.DataFrame(teammate_stats, index=df.index)
    opponent_df = pd.DataFrame(opponent_stats, index=df.index)
    
    df = pd.concat([df, teammate_df, opponent_df], axis=1)
    
    return df


def train_and_evaluate(player_slug: str, approach_func, full_dataset: pd.DataFrame, 
                       team_aggregates: pd.DataFrame = None) -> Dict:
    """Train and evaluate a single approach."""
    logger.info(f"\n{'='*70}")
    logger.info(f"Testing approach for {player_slug}")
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
    
    # Apply approach
    start_time = time.time()
    if approach_func == approach_2_team_aggregates:
        df = approach_func(df, team_aggregates)
    elif approach_func == approach_3_individual_matrices:
        df = approach_func(df, full_dataset)
    else:
        df = approach_func(df)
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
    logger.info("BENCHMARKING CONTEXT APPROACHES")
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
    
    results = {
        'approach_1_no_context': [],
        'approach_2_team_aggregates': [],
        'approach_3_individual_matrices': [],
    }
    
    # Test each approach
    for player_slug in TEST_PLAYERS:
        logger.info(f"\n{'='*70}")
        logger.info(f"Testing {player_slug}")
        logger.info(f"{'='*70}")
        
        # Approach 1: No context
        result = train_and_evaluate(player_slug, approach_1_no_context, full_dataset)
        if result:
            results['approach_1_no_context'].append(result)
        
        # Approach 2: Team aggregates
        result = train_and_evaluate(player_slug, approach_2_team_aggregates, full_dataset, team_aggregates)
        if result:
            results['approach_2_team_aggregates'].append(result)
        
        # Approach 3: Individual matrices
        result = train_and_evaluate(player_slug, approach_3_individual_matrices, full_dataset)
        if result:
            results['approach_3_individual_matrices'].append(result)
    
    # Print summary
    logger.info("\n" + "="*70)
    logger.info("BENCHMARK SUMMARY")
    logger.info("="*70)
    
    for approach_name, approach_results in results.items():
        if not approach_results:
            continue
        
        logger.info(f"\n{approach_name}:")
        avg_features = np.mean([r['num_features'] for r in approach_results])
        avg_feature_time = np.mean([r['feature_time'] for r in approach_results])
        avg_train_time = np.mean([r['train_time'] for r in approach_results])
        avg_predict_time = np.mean([r['predict_time'] for r in approach_results])
        avg_r2 = np.mean([r['avg_r2'] for r in approach_results])
        
        logger.info(f"  Average features: {avg_features:.0f}")
        logger.info(f"  Average feature time: {avg_feature_time:.2f}s")
        logger.info(f"  Average train time: {avg_train_time:.2f}s")
        logger.info(f"  Average predict time: {avg_predict_time:.2f}s")
        logger.info(f"  Average R²: {avg_r2:.3f}")
    
    # Save results
    with open('benchmark_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    logger.info("\nResults saved to benchmark_results.pkl")


if __name__ == '__main__':
    main()