#!/usr/bin/env python3
"""
Retrain Aaron Gordon model with point-in-time correct features.
Reports metrics and train/val split.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.injury_backfill import InjuryReport
from hoops_warlock.build_team_mapping import load_team_mapping
from hoops_warlock.point_in_time_prediction import (
    get_point_in_time_teammates,
    get_point_in_time_opponents,
    calculate_point_in_time_aggregates,
    build_point_in_time_features
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def load_gordon_data() -> pd.DataFrame:
    """Load Aaron Gordon's game data."""
    with SessionLocal() as session:
        games = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug == 'gordoa01',
            ~PlayerGameStats.game_date.like('%season%')
        ).order_by(PlayerGameStats.game_date).all()
        
        data = []
        for g in games:
            data.append({
                'date': pd.Timestamp(g.game_date),
                'opponent': g.opponent,
                'is_home': g.is_home,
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
            })
        
        df = pd.DataFrame(data)
        return df


def add_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add point-in-time correct features."""
    # Get team mapping
    team_mapping = load_team_mapping()
    
    # For each game, build point-in-time features
    features_list = []
    
    for idx, row in df.iterrows():
        game_date = row['date'].strftime('%Y-%m-%d')
        
        # Get team from opponent field (e.g., "DEN vs. UTA" -> "DEN")
        opponent_str = row['opponent']
        if not opponent_str:
            continue
        
        # Parse team
        import re
        match = re.match(r'^([A-Z]{3})\s', opponent_str)
        if not match:
            continue
        
        team = match.group(1)
        opponent_team = opponent_str.split('vs. ')[-1].split(' @ ')[-1].strip()
        
        # Build point-in-time features
        features = build_point_in_time_features('gordoa01', game_date, team, opponent_team)
        features['date'] = game_date
        features_list.append(features)
    
    # Merge features into dataframe
    features_df = pd.DataFrame(features_list)
    features_df['date'] = pd.to_datetime(features_df['date'])
    df = df.merge(features_df, on='date', how='left')
    
    # Fill missing values
    df = df.fillna(0)
    
    return df


def train_and_evaluate(df: pd.DataFrame, train_split: float = 0.8):
    """Train model and evaluate on validation set."""
    
    # Define targets (atomic stats only)
    targets = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
    
    # Define features (exclude targets and date)
    feature_cols = [c for c in df.columns if c not in targets + ['date', 'opponent']]
    
    print(f'\nFeatures ({len(feature_cols)}):')
    for col in feature_cols:
        print(f'  {col}')
    
    print(f'\nTargets ({len(targets)}):')
    for target in targets:
        print(f'  {target}')
    
    # Split data
    split_idx = int(len(df) * train_split)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    print(f'\nTrain/Val Split:')
    print(f'  Train: {len(train_df)} games ({train_df["date"].min()} to {train_df["date"].max()})')
    print(f'  Val: {len(val_df)} games ({val_df["date"].min()} to {val_df["date"].max()})')
    
    # Prepare data
    X_train = train_df[feature_cols].values
    y_train = train_df[targets].values
    X_val = val_df[feature_cols].values
    y_val = val_df[targets].values
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train model
    print(f'\nTraining Random Forest...')
    model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
    )
    model.fit(X_train_scaled, y_train)
    
    # Predict
    print(f'\nPredicting on validation set...')
    y_pred = model.predict(X_val_scaled)
    
    # Evaluate
    print(f'\n{"="*70}')
    print(f'VALIDATION METRICS')
    print(f'{"="*70}\n')
    
    print(f'{"Target":<10} {"MAE":>8} {"RMSE":>8} {"R2":>8}')
    print(f'{"-"*70}')
    
    for i, target in enumerate(targets):
        mae = mean_absolute_error(y_val[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_val[:, i], y_pred[:, i]))
        r2 = r2_score(y_val[:, i], y_pred[:, i])
        
        print(f'{target:<10} {mae:>8.2f} {rmse:>8.2f} {r2:>8.3f}')
    
    print(f'\n{"="*70}')
    print(f'TRAIN METRICS')
    print(f'{"="*70}\n')
    
    # Predict on train set
    y_train_pred = model.predict(X_train_scaled)
    
    print(f'{"Target":<10} {"MAE":>8} {"RMSE":>8} {"R2":>8}')
    print(f'{"-"*70}')
    
    for i, target in enumerate(targets):
        mae = mean_absolute_error(y_train[:, i], y_train_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_train[:, i], y_train_pred[:, i]))
        r2 = r2_score(y_train[:, i], y_train_pred[:, i])
        
        print(f'{target:<10} {mae:>8.2f} {rmse:>8.2f} {r2:>8.3f}')
    
    print(f'\n{"="*70}')


def main():
    logging.basicConfig(level=logging.INFO)
    
    print('='*70)
    print('RETRAINING AARON GORDON MODEL')
    print('Point-in-time correct features')
    print('='*70)
    
    # Initialize databases
    init_db()
    
    # Load data
    print('\nLoading Aaron Gordon data...')
    df = load_gordon_data()
    print(f'Loaded {len(df)} games')
    
    # Add point-in-time features
    print('\nAdding point-in-time features...')
    df = add_point_in_time_features(df)
    print(f'Added features: {len(df.columns)} columns')
    
    # Train and evaluate
    train_and_evaluate(df, train_split=0.8)
    
    print('\n' + '='*70)
    print('DONE')


if __name__ == '__main__':
    main()