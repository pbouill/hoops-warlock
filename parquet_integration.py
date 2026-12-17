"""
Parquet-based training integration with forecast system.

This module bridges the parquet cache training pipeline with the existing
forecast system, enabling:
1. Training models from parquet cache (faster, more efficient)
2. Loading parquet-trained models for forecasts
3. Seamless compatibility with existing forecast interface

Usage:
    from parquet_integration import train_player_from_parquet, get_parquet_forecast
    
    # Train a single player from parquet cache
    train_player_from_parquet('tatumj01')
    
    # Generate forecast using parquet-trained model
    forecast = get_parquet_forecast('tatumj01', game_date='2024-12-20')
"""

import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from hoops_warlock.central_player_index import CentralPlayerIndex
from hoops_warlock.feature_engineering import engineer_features, get_feature_columns, TARGETS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
PARQUET_DIR = Path("data/players_parquet")
MODELS_DIR = Path("./trained_models")
METRICS_DIR = Path("./training_metrics")

MODELS_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)


def load_player_from_parquet(player_slug: str) -> Optional[pd.DataFrame]:
    """
    Load player's game data from parquet cache.
    
    Args:
        player_slug: Player slug (e.g., 'tatumj01')
        
    Returns:
        DataFrame with player's game statistics or None if not found
    """
    # Get Kaggle person ID from database
    central_index = CentralPlayerIndex()
    player = central_index.get_player_by_slug(player_slug)
    
    if not player or not player.get('kaggle_person_id'):
        logger.error(f"Player {player_slug} not found or has no Kaggle ID")
        return None
    
    kaggle_id = player['kaggle_person_id']
    
    # Load from parquet cache
    parquet_path = PARQUET_DIR / f"{kaggle_id}.parquet"
    
    if not parquet_path.exists():
        logger.error(f"Parquet file not found for {player_slug} (kaggle_id={kaggle_id})")
        return None
    
    try:
        df = pd.read_parquet(parquet_path)
        logger.info(f"Loaded {len(df)} games for {player_slug} from parquet cache")
        return df
    except Exception as e:
        logger.error(f"Failed to load parquet for {player_slug}: {e}")
        return None


def engineer_features_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features from parquet data.
    
    This is a simplified version that works with parquet cache columns.
    For full feature engineering with team aggregates and player context,
    use the standard engineer_features() from feature_engineering.py.
    
    Args:
        df: DataFrame with raw game statistics from parquet
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    
    # Parse date
    df['gameDate'] = pd.to_datetime(df['gameDate'])
    df = df.sort_values('gameDate').reset_index(drop=True)
    
    # Map stat columns (parquet uses different column names)
    stat_mapping = {
        'MP': 'numMinutes',
        'STL': 'steals',
        'BLK': 'blocks',
        'TOV': 'turnovers',
        'FGM': 'fieldGoalsMade',
        'FGA': 'fieldGoalsAttempted',
        '3PM': 'threePointersMade',
        '3PA': 'threePointersAttempted',
        'FTM': 'freeThrowsMade',
        'FTA': 'freeThrowsAttempted',
        'OREB': 'reboundsOffensive',
        'DREB': 'reboundsDefensive',
        'AST': 'assists',
        'PF': 'foulsPersonal'
    }
    
    for target, source in stat_mapping.items():
        if source in df.columns:
            df[target] = pd.to_numeric(df[source], errors='coerce').fillna(0)
        else:
            df[target] = 0
    
    # Compute rolling averages (shifted to avoid leakage)
    for window in [5, 10]:
        for target in stat_mapping.keys():
            col_name = f'{target.lower()}_r{window}'
            df[col_name] = df[target].rolling(window=window, min_periods=1).mean().shift(1).fillna(0)
    
    # Compute career averages
    for target in stat_mapping.keys():
        col_name = f'{target.lower()}_career'
        df[col_name] = df[target].expanding(min_periods=1).mean().shift(1).fillna(0)
    
    # Temporal features
    df['days_rest'] = df['gameDate'].diff().dt.days.fillna(1).clip(0, 10)
    df['back_to_back'] = (df['days_rest'] <= 1).astype(int)
    
    # Home/Away - handle NaN properly
    if 'home' in df.columns:
        df['is_home'] = pd.to_numeric(df['home'], errors='coerce').fillna(0).astype(int)
    else:
        df['is_home'] = 0
    
    # Day of week encoding
    df['day_of_week'] = df['gameDate'].dt.dayofweek
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Game number
    df['game_num'] = range(1, len(df) + 1)
    
    logger.info(f"Engineered features for {len(df)} games")
    return df


def train_player_from_parquet(player_slug: str, use_full_features: bool = False) -> Optional[Dict]:
    """
    Train a player's model using parquet cache data.
    
    Args:
        player_slug: Player slug (e.g., 'tatumj01')
        use_full_features: Whether to use full feature engineering with team aggregates
                          (slower but more comprehensive)
                          
    Returns:
        Dict with training results or None if failed
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"Training {player_slug} from parquet cache")
    logger.info(f"{'='*70}")
    
    # Load player data from parquet
    df = load_player_from_parquet(player_slug)
    
    if df is None or df.empty:
        logger.error(f"No data available for {player_slug}")
        return None
    
    if len(df) < 50:
        logger.warning(f"Skipping {player_slug}: only {len(df)} games (need 50)")
        return None
    
    # Engineer features
    if use_full_features:
        # Use full feature engineering with team aggregates
        # This requires loading the full Kaggle dataset
        logger.info("Using full feature engineering (requires Kaggle dataset)")
        
        # Load team aggregates if available
        import os
        team_aggregates = None
        player_recent = None
        
        aggregates_path = 'precomputed_aggregates/team_aggregates.pkl'
        if os.path.exists(aggregates_path):
            try:
                with open(aggregates_path, 'rb') as f:
                    data = pickle.load(f)
                    team_aggregates = data.get('team_aggregates')
                    player_recent = data.get('player_recent')
                logger.info("Loaded precomputed aggregates")
            except Exception as e:
                logger.warning(f"Failed to load precomputed aggregates: {e}")
        
        df = engineer_features(
            df,
            team_aggregates=team_aggregates,
            player_recent=player_recent,
            full_dataset=None  # Could load full dataset here if needed
        )
    else:
        # Use simplified parquet-specific feature engineering
        df = engineer_features_parquet(df)
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    
    if not feature_cols:
        logger.error("No feature columns found")
        return None
    
    # Split data (80/20)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    if len(train_df) < 30 or len(val_df) < 10:
        logger.warning(f"Skipping {player_slug}: insufficient train/val split")
        return None
    
    # Prepare data
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df[TARGETS].values.astype(np.float32)
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df[TARGETS].values.astype(np.float32)
    
    # Check for NaNs
    if np.isnan(X_train).any():
        logger.warning(f"NaNs in training data for {player_slug}, filling with 0")
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train model
    logger.info(f"Training Random Forest on {len(train_df)} games...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    from sklearn.metrics import r2_score, mean_absolute_error
    
    y_pred = model.predict(X_val_scaled)
    
    metrics = {}
    for i, target in enumerate(TARGETS):
        metrics[target] = {
            'r2': r2_score(y_val[:, i], y_pred[:, i]),
            'mae': mean_absolute_error(y_val[:, i], y_pred[:, i])
        }
    
    avg_r2 = np.mean([m['r2'] for m in metrics.values()])
    avg_mae = np.mean([m['mae'] for m in metrics.values()])
    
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
        'is_incremental': False,
        'trained_from_parquet': True,
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save metrics
    metrics_path = METRICS_DIR / f'{player_slug}_metrics.json'
    import json
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"✓ Trained model for {player_slug} from parquet")
    logger.info(f"  Total games: {len(df)}")
    logger.info(f"  Train games: {len(train_df)}")
    logger.info(f"  Val games: {len(val_df)}")
    logger.info(f"  Features: {len(feature_cols)}")
    logger.info(f"  Avg R²: {avg_r2:.3f}")
    logger.info(f"  Avg MAE: {avg_mae:.3f}")
    logger.info(f"  Model saved: {model_path}")
    
    return {
        'player_slug': player_slug,
        'total_games': len(df),
        'train_games': len(train_df),
        'val_games': len(val_df),
        'model_path': str(model_path),
        'metrics': metrics,
        'avg_r2': avg_r2,
        'avg_mae': avg_mae,
    }


def get_parquet_forecast(player_slug: str, game_date: Optional[str] = None) -> Optional[Dict]:
    """
    Generate forecast for a player using parquet-trained model.
    
    This is compatible with the existing forecast interface.
    
    Args:
        player_slug: Player slug (e.g., 'tatumj01')
        game_date: Optional game date (YYYY-MM-DD). If None, uses latest available.
                  
    Returns:
        Forecast dictionary with predictions or None if failed
    """
    logger.info(f"Generating forecast for {player_slug} using parquet-trained model")
    
    # Load model
    model_path = MODELS_DIR / f'{player_slug}.pkl'
    
    if not model_path.exists():
        logger.error(f"No trained model found for {player_slug}")
        logger.info(f"Train first using: train_player_from_parquet('{player_slug}')")
        return None
    
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
    except Exception as e:
        logger.error(f"Failed to load model for {player_slug}: {e}")
        return None
    
    # Check if trained from parquet
    if not model_data.get('trained_from_parquet', False):
        logger.warning(f"Model for {player_slug} was not trained from parquet cache")
        logger.info("Consider retraining with: train_player_from_parquet('{player_slug}')")
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_cols = model_data['feature_cols']
    
    # Load player data from parquet
    df = load_player_from_parquet(player_slug)
    
    if df is None or df.empty:
        logger.error(f"No data available for {player_slug}")
        return None
    
    # Engineer features
    df = engineer_features_parquet(df)
    
    # Point-in-time correctness: filter to games before target date
    if game_date is not None:
        target_date = pd.to_datetime(game_date)
        training_df = df[df['gameDate'] < target_date].copy()
        logger.info(f"Point-in-time forecast for {game_date}: using {len(training_df)} games")
    else:
        training_df = df.copy()
        logger.info(f"Forecasting latest game: using {len(training_df)} games")
    
    if len(training_df) < 10:
        logger.error(f"Not enough training data: {len(training_df)} games")
        return None
    
    # Use the most recent game's features as base for prediction
    # Find the most recent game with actual stats (not all zeros)
    recent_games = training_df[training_df['FGM'] > 0].tail(10)
    if recent_games.empty:
        last_game = training_df.iloc[-1]
        logger.warning(f"No recent games with stats, using last game")
    else:
        last_game = recent_games.iloc[-1]
    
    # Build prediction vector
    X_predict = last_game[feature_cols].values.reshape(1, -1)
    X_predict_scaled = scaler.transform(X_predict)
    
    # Generate predictions
    predictions = model.predict(X_predict_scaled)[0]
    
    # Map predictions back to target names
    forecast = {
        'player_slug': player_slug,
        'game_date': game_date or 'latest',
        'training_games': len(training_df),
        'predictions': dict(zip(TARGETS, predictions.tolist())),
        'model_type': 'random_forest',
        'n_estimators': 100,
        'trained_from_parquet': True,
    }
    
    logger.info(f"Forecast generated for {player_slug}: {len(predictions)} stats predicted")
    
    return forecast


def batch_train_from_parquet(player_slugs: List[str], use_full_features: bool = False) -> Dict[str, Dict]:
    """
    Train multiple players from parquet cache.
    
    Args:
        player_slugs: List of player slugs
        use_full_features: Whether to use full feature engineering
        
    Returns:
        Dict of player_slug -> training results
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"BATCH TRAINING FROM PARQUET: {len(player_slugs)} players")
    logger.info(f"{'='*70}\n")
    
    results = {}
    
    for player_slug in player_slugs:
        result = train_player_from_parquet(player_slug, use_full_features=use_full_features)
        if result:
            results[player_slug] = result
    
    logger.info(f"\n{'='*70}")
    logger.info(f"BATCH TRAINING COMPLETE: {len(results)}/{len(player_slugs)} players trained")
    logger.info(f"{'='*70}\n")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train models from parquet cache')
    parser.add_argument('player_slug', help='Player slug (e.g., tatumj01)')
    parser.add_argument('--full-features', action='store_true', 
                       help='Use full feature engineering with team aggregates')
    parser.add_argument('--forecast', action='store_true',
                       help='Generate forecast instead of training')
    parser.add_argument('--game-date', type=str, default=None,
                       help='Game date for forecast (YYYY-MM-DD)')
    
    args = parser.parse_args()
    
    if args.forecast:
        forecast = get_parquet_forecast(args.player_slug, game_date=args.game_date)
        if forecast:
            print(f"\nForecast for {args.player_slug}:")
            print(f"  Game date: {forecast['game_date']}")
            print(f"  Training games: {forecast['training_games']}")
            print(f"\n  Predictions:")
            for stat, value in forecast['predictions'].items():
                print(f"    {stat}: {value:.1f}")
    else:
        result = train_player_from_parquet(args.player_slug, use_full_features=args.full_features)
        if result:
            print(f"\n✓ Training complete for {args.player_slug}")
            print(f"  Avg R²: {result['avg_r2']:.3f}")
            print(f"  Avg MAE: {result['avg_mae']:.3f}")
