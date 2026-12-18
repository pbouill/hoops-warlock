#!/usr/bin/env python3
"""
Batch training script for all roster players.

Loads the full Kaggle dataset once, builds teammate/opponent matrices,
and trains all roster players efficiently.

Uses shared feature engineering module to ensure consistency with benchmark.
"""

import pickle
import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from hoops_warlock.central_player_index import CentralPlayerIndex
from hoops_warlock.feature_engineering import engineer_features, get_feature_columns, TARGETS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
MODELS_DIR = Path('./trained_models')
METRICS_DIR = Path('./training_metrics')
AGGREGATES_DIR = Path('./precomputed_aggregates')
MODEL_METADATA_DIR = Path('./model_metadata')
DATA_MANIFEST_PATH = Path('./data/manifest.json')
MODELS_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)
MODEL_METADATA_DIR.mkdir(exist_ok=True)

# Use TARGETS from feature_engineering (imported above)
# batch_train.py was previously shadowing this with a different list
MIN_GAMES = 50
TRAIN_SPLIT = 0.8

# Roster players
ROSTER_PLAYERS = [
    'vanvlefr01', 'wigginsa01', 'reavesau01', 'tatumj01', 'wilzi01',
    'kumingaj', 'sabonis01', 'barnes01', 'brooksd', 'barrettR01',
    'morantja01', 'ingrambr01', 'deroznde01', 'gordoa01', 'brownj01',
    'banchero01'
]


def load_dataset_manifest() -> Optional[str]:
    """Load the dataset manifest hash for provenance tracking."""
    if not DATA_MANIFEST_PATH.exists():
        logger.warning(f"Dataset manifest not found at {DATA_MANIFEST_PATH}. Run build_data.py first.")
        return None
    
    with open(DATA_MANIFEST_PATH, 'r') as f:
        manifest = json.load(f)
    
    return manifest.get('manifest_hash')


class BatchTrainer:
    """Batch trainer that loads data once and trains all players."""
    
    def __init__(self):
        self.full_dataset = None
        self.central_index = CentralPlayerIndex()
        self.team_aggregates = None
        self.player_recent = None
        self.dataset_manifest_hash = load_dataset_manifest()
        
    def load_full_dataset(self):
        """Load the full Kaggle dataset once."""
        logger.info("Loading full Kaggle dataset...")
        
        # Load all player games
        self.full_dataset = self.central_index.load_kaggle_data_in_memory('PlayerStatistics.csv')
        
        # Convert gameDate to datetime for proper comparisons
        self.full_dataset['gameDate'] = pd.to_datetime(self.full_dataset['gameDate'])
        
        logger.info(f"Loaded {len(self.full_dataset)} total games")
        return self.full_dataset
    
    def load_precomputed_aggregates(self):
        """Load pre-computed aggregates for fast lookups."""
        logger.info("Loading pre-computed aggregates...")
        
        try:
            with open(AGGREGATES_DIR / 'team_aggregates.pkl', 'rb') as f:
                self.team_aggregates = pickle.load(f)['team_aggregates']
            
            with open(AGGREGATES_DIR / 'player_recent.pkl', 'rb') as f:
                self.player_recent = pickle.load(f)['player_recent']
            
            logger.info(f"Loaded team aggregates: {len(self.team_aggregates)} rows")
            logger.info(f"Loaded player recent stats: {len(self.player_recent)} rows")
            
        except FileNotFoundError:
            logger.warning("Pre-computed aggregates not found. Run precompute_aggregates.py first.")
            self.team_aggregates = None
            self.player_recent = None
    
    def get_player_games(self, player_slug: str) -> pd.DataFrame:
        """Get games for a specific player from the cached dataset."""
        if self.full_dataset is None:
            self.load_full_dataset()
        
        # Get player's kaggle_person_id from database
        import sqlite3
        conn = sqlite3.connect('app.db')
        cursor = conn.cursor()
        cursor.execute("SELECT kaggle_person_id FROM players WHERE player_slug = ?", (player_slug,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            logger.warning(f"No kaggle_person_id found for {player_slug}")
            return pd.DataFrame()
        
        person_id = int(row[0])  # Convert to int to match dataset
        
        # Filter dataset for this player - personId is float in dataset
        player_games = self.full_dataset[self.full_dataset['personId'] == person_id]
        
        logger.info(f"Loaded {len(player_games)} games for {player_slug} (personId={person_id})")
        return player_games
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for training."""
        df = df.copy()
        
        # Parse date
        df['date'] = pd.to_datetime(df['gameDate'])
        
        # Map to target names and convert to numeric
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
        
        # Shooting percentages
        df['fg_pct'] = df['fieldGoalsPercentage'].fillna(0)
        df['ft_pct'] = df['freeThrowsPercentage'].fillna(0)
        
        # Temporal features
        df['days_rest'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
        df['back_to_back'] = (df['days_rest'] <= 1).astype(int)
        df['game_num'] = range(1, len(df) + 1)
        df['season_pct'] = df['game_num'] / len(df)
        
        # Home/Away
        df['is_home'] = df['home'].fillna(0)
        
        # Win/Loss
        df['is_win'] = df['win'].fillna(0)
        
        # Opponent team (tokenized)
        if 'opponentteamName' in df.columns:
            df['opponent_team'] = df['opponentteamName'].astype('category').cat.codes
        
        # Player position (tokenized)
        if 'startingPosition' in df.columns:
            df['position'] = df['startingPosition'].astype('category').cat.codes
        
        # Teammate context: use pre-computed team aggregates (fast lookup)
        if 'playerteamName' in df.columns and self.team_aggregates is not None:
            # Merge team aggregates on team_name and game_date
            df = df.merge(
                self.team_aggregates[['team_name', 'game_date', 'team_pts_avg', 'team_reb_avg', 
                                     'team_ast_avg', 'team_stl_avg', 'team_blk_avg', 'team_tov_avg',
                                     'team_fg_pct', 'team_ft_pct', 'team_3p_pct']],
                left_on=['playerteamName', 'date'],
                right_on=['team_name', 'game_date'],
                how='left'
            )
            
            # Fill missing values with 0
            for col in ['team_pts_avg', 'team_reb_avg', 'team_ast_avg', 'team_stl_avg', 
                       'team_blk_avg', 'team_tov_avg', 'team_fg_pct', 'team_ft_pct', 'team_3p_pct']:
                df[col] = df[col].fillna(0)
            
            # Drop the merge columns
            df = df.drop(['team_name', 'game_date'], axis=1, errors='ignore')
        else:
            for col in ['team_pts_avg', 'team_reb_avg', 'team_ast_avg', 'team_stl_avg', 
                       'team_blk_avg', 'team_tov_avg', 'team_fg_pct', 'team_ft_pct', 'team_3p_pct']:
                df[col] = 0
        
        # Opponent context: use pre-computed team aggregates for opponent team
        if 'opponentteamName' in df.columns and self.team_aggregates is not None:
            # Merge opponent team aggregates
            df = df.merge(
                self.team_aggregates[['team_name', 'game_date', 'team_pts_avg', 'team_reb_avg', 
                                     'team_ast_avg', 'team_stl_avg', 'team_blk_avg', 'team_tov_avg',
                                     'team_fg_pct', 'team_ft_pct', 'team_3p_pct']],
                left_on=['opponentteamName', 'date'],
                right_on=['team_name', 'game_date'],
                how='left',
                suffixes=('', '_opp')
            )
            
            # Fill missing values with 0
            for col in ['team_pts_avg_opp', 'team_reb_avg_opp', 'team_ast_avg_opp', 
                       'team_stl_avg_opp', 'team_blk_avg_opp', 'team_tov_avg_opp',
                       'team_fg_pct_opp', 'team_ft_pct_opp', 'team_3p_pct_opp']:
                df[col] = df[col].fillna(0)
            
            # Drop the merge columns
            df = df.drop(['team_name', 'game_date'], axis=1, errors='ignore')
        else:
            for col in ['team_pts_avg_opp', 'team_reb_avg_opp', 'team_ast_avg_opp', 
                       'team_stl_avg_opp', 'team_blk_avg_opp', 'team_tov_avg_opp',
                       'team_fg_pct_opp', 'team_ft_pct_opp', 'team_3p_pct_opp']:
                df[col] = 0
        
        # Player recent stats: use pre-computed rolling averages
        if 'personId' in df.columns and self.player_recent is not None:
            # Merge player recent stats
            df = df.merge(
                self.player_recent[['personId', 'gameDate', 'pts_r10', 'reb_r10', 'ast_r10']],
                left_on=['personId', 'gameDate'],
                right_on=['personId', 'gameDate'],
                how='left',
                suffixes=('', '_recent')
            )
            
            # Fill missing values with 0
            df['pts_r10'] = df['pts_r10'].fillna(0)
            df['reb_r10'] = df['reb_r10'].fillna(0)
            df['ast_r10'] = df['ast_r10'].fillna(0)
        else:
            df['pts_r10'] = 0
            df['reb_r10'] = 0
            df['ast_r10'] = 0
        
        # Per-player context: stats for specific teammates and opponents
        # This is slower but more granular than team aggregates
        if 'playerteamName' in df.columns and self.full_dataset is not None:
            player_id = df['personId'].iloc[0] if 'personId' in df.columns else None
            
            if player_id is not None:
                teammate_stats = []
                opponent_stats = []
                
                for idx, row in df.iterrows():
                    game_date = row['date']
                    player_team = row.get('playerteamName', '')
                    opponent_team = row.get('opponentteamName', '')
                    
                    # Get top 8 teammates by minutes in last 5 games
                    teammate_games = self.full_dataset[
                        (self.full_dataset['playerteamName'] == player_team) &
                        (self.full_dataset['gameDate'] < game_date) &
                        (self.full_dataset['personId'] != player_id)
                    ].tail(80)  # Last 80 games (~8 games per player)
                    
                    if len(teammate_games) > 0:
                        # Get top 8 teammates by minutes
                        teammate_mp = pd.to_numeric(teammate_games['numMinutes'], errors='coerce').fillna(0)
                        top_teammates = teammate_games.loc[teammate_mp.nlargest(8).index]
                    
                        # Aggregate their stats
                        teammate_stats.append({
                            'top_teammate_pts_avg': pd.to_numeric(top_teammates['points'], errors='coerce').fillna(0).mean(),
                            'top_teammate_reb_avg': pd.to_numeric(top_teammates['reboundsTotal'], errors='coerce').fillna(0).mean(),
                            'top_teammate_ast_avg': pd.to_numeric(top_teammates['assists'], errors='coerce').fillna(0).mean(),
                            'top_teammate_stl_avg': pd.to_numeric(top_teammates['steals'], errors='coerce').fillna(0).mean(),
                            'top_teammate_blk_avg': pd.to_numeric(top_teammates['blocks'], errors='coerce').fillna(0).mean(),
                            'top_teammate_tov_avg': pd.to_numeric(top_teammates['turnovers'], errors='coerce').fillna(0).mean(),
                            'top_teammate_mp_avg': pd.to_numeric(top_teammates['numMinutes'], errors='coerce').fillna(0).mean(),
                            'top_teammate_fg_pct_avg': pd.to_numeric(top_teammates['fieldGoalsPercentage'], errors='coerce').fillna(0).mean(),
                            'top_teammate_pf_avg': pd.to_numeric(top_teammates['foulsPersonal'], errors='coerce').fillna(0).mean(),
                            })
                    else:
                        teammate_stats.append({
                        'top_teammate_pts_avg': 0,
                        'top_teammate_reb_avg': 0,
                        'top_teammate_ast_avg': 0,
                        'top_teammate_stl_avg': 0,
                        'top_teammate_blk_avg': 0,
                        'top_teammate_tov_avg': 0,
                        'top_teammate_mp_avg': 0,
                        'top_teammate_fg_pct_avg': 0,
                            'top_teammate_pf_avg': 0,
                        })
                    
                    # Get top 8 opponents by minutes in last 5 games
                    opponent_games = self.full_dataset[
                        (self.full_dataset['playerteamName'] == opponent_team) &
                        (self.full_dataset['gameDate'] < game_date)
                    ].tail(80)  # Last 80 games
                    
                    if len(opponent_games) > 0:
                        # Get top 8 opponents by minutes
                        opponent_mp = pd.to_numeric(opponent_games['numMinutes'], errors='coerce').fillna(0)
                        top_opponents = opponent_games.loc[opponent_mp.nlargest(8).index]
                    
                        # Aggregate their stats
                        opponent_stats.append({
                            'top_opponent_pts_avg': pd.to_numeric(top_opponents['points'], errors='coerce').fillna(0).mean(),
                            'top_opponent_reb_avg': pd.to_numeric(top_opponents['reboundsTotal'], errors='coerce').fillna(0).mean(),
                            'top_opponent_ast_avg': pd.to_numeric(top_opponents['assists'], errors='coerce').fillna(0).mean(),
                            'top_opponent_stl_avg': pd.to_numeric(top_opponents['steals'], errors='coerce').fillna(0).mean(),
                            'top_opponent_blk_avg': pd.to_numeric(top_opponents['blocks'], errors='coerce').fillna(0).mean(),
                            'top_opponent_tov_avg': pd.to_numeric(top_opponents['turnovers'], errors='coerce').fillna(0).mean(),
                            'top_opponent_pf_avg': pd.to_numeric(top_opponents['foulsPersonal'], errors='coerce').fillna(0).mean(),
                            'top_opponent_mp_avg': pd.to_numeric(top_opponents['numMinutes'], errors='coerce').fillna(0).mean(),
                            'top_opponent_fg_pct_avg': pd.to_numeric(top_opponents['fieldGoalsPercentage'], errors='coerce').fillna(0).mean(),
                        })
                    else:
                        opponent_stats.append({
                        'top_opponent_pts_avg': 0,
                        'top_opponent_reb_avg': 0,
                        'top_opponent_ast_avg': 0,
                        'top_opponent_stl_avg': 0,
                        'top_opponent_blk_avg': 0,
                        'top_opponent_tov_avg': 0,
                        'top_opponent_pf_avg': 0,
                        'top_opponent_mp_avg': 0,
                            'top_opponent_fg_pct_avg': 0,
                        })
                
                # Add teammate and opponent stats to dataframe
                teammate_df = pd.DataFrame(teammate_stats, index=df.index)
                opponent_df = pd.DataFrame(opponent_stats, index=df.index)
                df = pd.concat([df, teammate_df, opponent_df], axis=1)
            else:
                for col in ['top_teammate_pts_avg', 'top_teammate_reb_avg', 'top_teammate_ast_avg',
                           'top_opponent_pts_avg', 'top_opponent_reb_avg', 'top_opponent_ast_avg']:
                    df[col] = 0
        else:
            for col in ['top_teammate_pts_avg', 'top_teammate_reb_avg', 'top_teammate_ast_avg',
                       'top_opponent_pts_avg', 'top_opponent_reb_avg', 'top_opponent_ast_avg']:
                df[col] = 0
        
        # Rolling averages (shifted to avoid leakage)
        for window in [3, 5, 10]:
            for stat in TARGETS:
                df[f'{stat}_r{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()
        
        # Season averages (shifted)
        for stat in TARGETS:
            df[f'{stat}_season_avg'] = df[stat].shift(1).expanding().mean()
        
        # Recent form
        df['mp_form'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP_season_avg']
        
        # Minutes trend
        df['mp_trend'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP'].shift(1).rolling(10, min_periods=1).mean()
        
        # High usage games
        df['high_mp_games_r10'] = (df['MP'] > 25).shift(1).rolling(10, min_periods=1).sum()
        
        return df
    
    def train_player(self, player_slug: str) -> Optional[Dict]:
        """Train a single player's model."""
        logger.info(f"\n{'='*70}")
        logger.info(f"Training {player_slug}")
        logger.info(f"{'='*70}")
        
        # Load player games
        df = self.get_player_games(player_slug)
        
        if len(df) < MIN_GAMES:
            logger.warning(f"Skipping {player_slug}: only {len(df)} games (need {MIN_GAMES})")
            return None
        
        # Sort by date
        df = df.sort_values('gameDate').reset_index(drop=True)
        
        # Use shared feature engineering module
        df = engineer_features(
            df,
            team_aggregates=self.team_aggregates,
            player_recent=self.player_recent,
            full_dataset=self.full_dataset
        )
        
        # Define features (exclude targets and metadata)
        feature_cols = get_feature_columns(df)
        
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
            'dataset_manifest_hash': self.dataset_manifest_hash,
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save metrics
        metrics_path = METRICS_DIR / f'{player_slug}_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save model metadata with provenance
        metadata_path = MODEL_METADATA_DIR / f'{player_slug}.json'
        metadata = {
            'player_slug': player_slug,
            'model_type': 'rf',
            'trained_at': datetime.now().isoformat(),
            'train_games': len(train_df),
            'val_games': len(val_df),
            'total_games': len(df),
            'n_features': len(feature_cols),
            'feature_cols': feature_cols,
            'target_cols': TARGETS,
            'dataset_manifest_hash': self.dataset_manifest_hash,
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"✓ Trained model for {player_slug}")
        logger.info(f"  Total games: {len(df)}")
        logger.info(f"  Train games: {len(train_df)}")
        logger.info(f"  Val games: {len(val_df)}")
        logger.info(f"  Features: {len(feature_cols)}")
        logger.info(f"  Dataset manifest: {self.dataset_manifest_hash}")
        logger.info(f"  Model saved: {model_path}")
        
        return {
            'player_slug': player_slug,
            'total_games': len(df),
            'train_games': len(train_df),
            'val_games': len(val_df),
            'model_path': str(model_path),
            'metrics': metrics,
        }
    
    def train_all(self):
        """Train all roster players."""
        logger.info(f"\n{'='*70}")
        logger.info(f"BATCH TRAINING: {len(ROSTER_PLAYERS)} players")
        logger.info(f"{'='*70}\n")
        
        # Load full dataset once
        self.load_full_dataset()
        
        # Load pre-computed aggregates
        self.load_precomputed_aggregates()
        
        results = []
        for player_slug in ROSTER_PLAYERS:
            result = self.train_player(player_slug)
            if result:
                results.append(result)
        
        logger.info(f"\n{'='*70}")
        logger.info(f"BATCH TRAINING COMPLETE: {len(results)}/{len(ROSTER_PLAYERS)} players trained")
        logger.info(f"{'='*70}\n")
        
        return results


def main():
    """Main entry point."""
    trainer = BatchTrainer()
    results = trainer.train_all()
    
    # Print summary
    print("\n=== TRAINING SUMMARY ===")
    for result in results:
        avg_r2 = np.mean([m['r2'] for m in result['metrics'].values()])
        print(f"{result['player_slug']}: {result['total_games']} games, avg R² = {avg_r2:.3f}")


if __name__ == '__main__':
    main()