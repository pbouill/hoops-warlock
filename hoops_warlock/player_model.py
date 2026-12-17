#!/usr/bin/env python3
"""
Per-player predictive models with incremental training.
Each player gets their own model that improves with each game.

Architecture:
- PlayerModel: Wraps sklearn model with feature engineering
- ModelTrainer: Manages training, evaluation, and persistence
- Incremental updates: New games trigger retraining

Usage:
    from hoops_warlock.player_model import PlayerModel, ModelTrainer
    
    # Train a new model
    trainer = ModelTrainer('gordoa01')
    trainer.train()
    
    # Predict next game
    prediction = trainer.predict()
    
    # Incrementally update after game
    trainer.update_with_game(game_data)
"""

import os
import pickle
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

# Model persistence directory
MODEL_DIR = Path('./models')
MODEL_DIR.mkdir(exist_ok=True)

FANTASY_WEIGHTS = {'pts': 1.0, 'trb': 1.2, 'ast': 1.5, 'stl': 3.0, 'blk': 3.0, 'tov': -1.0}


class PlayerModel:
    """Per-player predictive model with feature engineering."""
    
    def __init__(self, player_slug: str, model_type: str = 'rf'):
        self.player_slug = player_slug
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = []
        self.targets = ['MP', 'PTS', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'FANTASY']
        self.training_history = []
        self.last_trained = None
        
    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build feature set from raw game data."""
        df = df.copy()
        
        # Temporal features
        df['DAYS_REST'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
        df['BACK_TO_BACK'] = (df['DAYS_REST'] <= 1).astype(int)
        df['GAME_NUM'] = range(1, len(df) + 1)
        df['SEASON_PCT'] = df['GAME_NUM'] / 82.0
        df['DOW'] = df['date'].dt.dayofweek
        
        # Rolling features (shifted to avoid leakage)
        for window in [3, 5, 10]:
            for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
                df[f'{stat}_R{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()
        
        # Season averages (shifted)
        for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
            df[f'{stat}_SEASON_AVG'] = df[stat].shift(1).expanding().mean()
        
        # Enhanced features
        df['WIN_STREAK'] = df['WON'].groupby((df['WON'] != df['WON'].shift()).cumsum()).cumcount() + 1
        df['WIN_STREAK'] = df['WIN_STREAK'] * df['WON']
        df['HIGH_MIN_GAMES_R10'] = (df['MP'] > 20).shift(1).rolling(10, min_periods=1).sum()
        df['MP_TREND'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP'].shift(1).rolling(10, min_periods=1).mean()
        df['PTS_VS_AVG'] = df['PTS'].shift(1) - df['PTS_SEASON_AVG']
        df['MP_VS_AVG'] = df['MP'].shift(1) - df['MP_SEASON_AVG']
        df['PT_DIFF_MOMENTUM'] = df['PT_DIFF'].shift(1).rolling(3, min_periods=1).mean()
        
        return df
    
    def _get_feature_cols(self, df: pd.DataFrame) -> list:
        """Identify feature columns."""
        exclude = {'date', 'opponent', 'result', 'OPP_CODE'} | set(self.targets)
        return [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, int, float)]
    
    def train(self, df: pd.DataFrame, validate: bool = True):
        """Train the model on game data."""
        logger.info(f'Training {self.model_type} model for {self.player_slug}')
        
        # Build features
        df = self._build_features(df)
        self.feature_cols = self._get_feature_cols(df)
        
        X = df[self.feature_cols].values
        y = df[self.targets].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        if self.model_type == 'rf':
            base_model = RandomForestRegressor(
                n_estimators=150,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gb':
            base_model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f'Unknown model type: {self.model_type}')
        
        self.model = MultiOutputRegressor(base_model)
        self.model.fit(X_scaled, y)
        
        self.last_trained = datetime.now()
        self.training_history.append({
            'timestamp': self.last_trained.isoformat(),
            'n_games': len(df),
            'n_features': len(self.feature_cols),
        })
        
        logger.info(f'Trained on {len(df)} games, {len(self.feature_cols)} features')
        
        # Validate if requested
        if validate and len(df) > 20:
            self._validate(df)
    
    def _validate(self, df: pd.DataFrame, min_train: int = 20):
        """Validate model using expanding window."""
        logger.info('Validating model...')
        
        X = df[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        
        results = {t: {'pred': [], 'actual': []} for t in self.targets}
        
        for t in range(min_train, len(df)):
            X_train, y_train = X_scaled[:t], df[self.targets].iloc[:t].values
            X_test = X_scaled[t:t+1]
            actual = df[self.targets].iloc[t].values.astype(float)
            
            # Retrain on subset
            if self.model_type == 'rf':
                base_model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
            else:
                base_model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
            
            model = MultiOutputRegressor(base_model)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)[0]
            
            for i, target in enumerate(self.targets):
                results[target]['pred'].append(pred[i])
                results[target]['actual'].append(actual[i])
        
        # Print metrics
        print(f'\n{"Target":<10} {"MAE":>7} {"RMSE":>7} {"R2":>8}')
        for target in self.targets:
            pred = np.array(results[target]['pred'])
            actual = np.array(results[target]['actual'])
            
            mae = np.mean(np.abs(pred - actual))
            rmse = np.sqrt(np.mean((pred - actual) ** 2))
            ss_res = np.sum((actual - pred) ** 2)
            ss_tot = np.sum((actual - actual.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            
            print(f'{target:<10} {mae:>7.2f} {rmse:>7.2f} {r2:>8.3f}')
    
    def predict(self, df: pd.DataFrame) -> dict:
        """Predict next game stats."""
        if self.model is None:
            raise RuntimeError('Model not trained')
        
        # Build features
        df = self._build_features(df)
        
        # Get last row (most recent game)
        last_row = df.iloc[-1:]
        X = last_row[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        
        # Predict
        pred = self.model.predict(X_scaled)[0]
        
        return dict(zip(self.targets, pred))
    
    def save(self, path: Optional[str] = None):
        """Save model to disk."""
        if path is None:
            path = MODEL_DIR / f'{self.player_slug}_{self.model_type}.pkl'
        
        with open(path, 'wb') as f:
            pickle.dump({
                'player_slug': self.player_slug,
                'model_type': self.model_type,
                'model': self.model,
                'scaler': self.scaler,
                'feature_cols': self.feature_cols,
                'targets': self.targets,
                'training_history': self.training_history,
                'last_trained': self.last_trained,
            }, f)
        
        logger.info(f'Saved model to {path}')
    
    @classmethod
    def load(cls, player_slug: str, model_type: str = 'rf', path: Optional[str] = None):
        """Load model from disk."""
        if path is None:
            path = MODEL_DIR / f'{player_slug}_{model_type}.pkl'
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls(player_slug, model_type)
        instance.model = data['model']
        instance.scaler = data['scaler']
        instance.feature_cols = data['feature_cols']
        instance.targets = data['targets']
        instance.training_history = data['training_history']
        instance.last_trained = data['last_trained']
        
        return instance


class ModelTrainer:
    """Manages training, evaluation, and incremental updates."""
    
    def __init__(self, player_slug: str, model_type: str = 'rf'):
        self.player_slug = player_slug
        self.model_type = model_type
        self.model = PlayerModel(player_slug, model_type)
        self.games = []
        
    def load_games(self, season: int = 2024) -> pd.DataFrame:
        """Load games from cache."""
        with SessionLocal() as session:
            games = session.query(PlayerGameStats).filter_by(
                player_slug=self.player_slug,
                season=season
            ).order_by(PlayerGameStats.game_date).all()
            
            # Filter to game-level data only
            games = [g for g in games if 'season' not in g.game_date]
            
            if not games:
                raise RuntimeError(f'No cached games for {self.player_slug} season {season}')
            
            data = []
            for g in games:
                data.append({
                    'date': pd.Timestamp(g.game_date),
                    'opponent': g.opponent,
                    'is_home': g.is_home,
                    'result': g.result,
                    'MP': g.mp,
                    'GS': g.gs,
                    'PTS': g.pts,
                    'TRB': g.trb,
                    'AST': g.ast,
                    'STL': g.stl,
                    'BLK': g.blk,
                    'TOV': g.tov,
                    'PF': g.pf,
                    'FG': g.fg,
                    'FGA': g.fga,
                    '3P': g.three_pt,
                    'FT': g.ft,
                    'ORB': g.orb,
                    'DRB': g.drb,
                    'GmSc': g.gmsc,
                    'FANTASY': g.fantasy_points,
                    'TEAM_PTS': g.team_pts,
                    'OPP_PTS': g.opp_pts,
                    'PT_DIFF': g.pt_diff,
                    'WON': g.won,
                })
            
            df = pd.DataFrame(data)
            self.games = df
            return df
    
    def train(self, validate: bool = True):
        """Train model on loaded games."""
        if len(self.games) == 0:
            self.load_games()
        
        self.model.train(self.games, validate=validate)
    
    def predict(self) -> dict:
        """Predict next game."""
        return self.model.predict(self.games)
    
    def update_with_game(self, game_data: dict):
        """Incrementally update model with new game."""
        # Add game to dataset
        new_row = pd.DataFrame([game_data])
        self.games = pd.concat([self.games, new_row], ignore_index=True)
        
        # Retrain
        self.model.train(self.games, validate=False)
        
        # Save updated model
        self.model.save()
        
        logger.info(f'Updated model with new game, now trained on {len(self.games)} games')
    
    def get_status(self) -> dict:
        """Get model status."""
        return {
            'player_slug': self.player_slug,
            'model_type': self.model_type,
            'n_games': len(self.games),
            'n_features': len(self.model.feature_cols),
            'last_trained': self.model.last_trained.isoformat() if self.model.last_trained else None,
            'training_history': self.model.training_history,
        }


def main():
    """Demo: Train and predict for Aaron Gordon."""
    logging.basicConfig(level=logging.INFO)
    
    init_db()
    
    print('=' * 70)
    print('PER-PLAYER MODEL SYSTEM — Aaron Gordon Demo')
    print('=' * 70)
    
    # Train model
    trainer = ModelTrainer('gordoa01', model_type='rf')
    trainer.load_games(season=2024)
    trainer.train(validate=True)
    
    # Predict next game
    prediction = trainer.predict()
    print(f'\nNext game prediction:')
    for stat, value in prediction.items():
        print(f'  {stat}: {value:.1f}')
    
    # Save model
    trainer.model.save()
    
    # Show status
    status = trainer.get_status()
    print(f'\nModel status:')
    for key, value in status.items():
        print(f'  {key}: {value}')
    
    print('\n' + '=' * 70)
    print('DONE')


if __name__ == '__main__':
    main()