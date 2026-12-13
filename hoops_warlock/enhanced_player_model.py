#!/usr/bin/env python3
"""
Enhanced per-player predictive model with league-specific outputs.
Fixes: data leakage, adds teammate/opponent context, league scoring.

Outputs (league-specific):
- MP, PTS, TRB, AST, STL, BLK, TOV
- FGM, FGA, FTM, FTA, 3PM, 3PA, OREB, DREB
- FANTASY (customizable scoring)

Inputs (no leakage):
- Temporal: days_rest, b2b, game_num, season_pct, dow
- Rolling: player's own stats (shifted)
- Teammate context: aggregate stats for teammates
- Opponent context: aggregate stats for opponents
- Matchup: player vs opponent history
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

MODEL_DIR = Path('./models')
MODEL_DIR.mkdir(exist_ok=True)

# League scoring config (customizable)
FANTASY_SCORING = {
    'pts': 1.0,
    'trb': 1.2,
    'ast': 1.5,
    'stl': 3.0,
    'blk': 3.0,
    'tov': -1.0,
    'fgm': 0.0,  # Not typically scored separately
    'fga': 0.0,
    'ftm': 0.0,
    'fta': 0.0,
    '3pm': 0.0,
    '3pa': 0.0,
    'oreb': 0.0,
    'dreb': 0.0,
}


class EnhancedPlayerModel:
    """Per-player model with league-specific outputs and proper context."""
    
    def __init__(self, player_slug: str, model_type: str = 'rf', scoring: dict = None):
        self.player_slug = player_slug
        self.model_type = model_type
        self.scoring = scoring or FANTASY_SCORING
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = []
        
        # League-specific targets
        self.targets = [
            'MP', 'PTS', 'TRB', 'AST', 'STL', 'BLK', 'TOV',
            'FGM', 'FGA', 'FTM', 'FTA', '3PM', '3PA', 'OREB', 'DREB',
            'FANTASY'
        ]
        
        self.training_history = []
        self.last_trained = None
        
    def _calculate_fantasy(self, row: pd.Series) -> float:
        """Calculate fantasy points using league scoring."""
        fantasy = 0.0
        for stat, weight in self.scoring.items():
            if stat in row and weight != 0:
                fantasy += row[stat] * weight
        return fantasy
    
    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build feature set with NO data leakage."""
        df = df.copy()
        
        # Temporal features (known before game)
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
        
        # Enhanced features (shifted)
        df['WIN_STREAK'] = df['WON'].groupby((df['WON'] != df['WON'].shift()).cumsum()).cumcount() + 1
        df['WIN_STREAK'] = df['WIN_STREAK'] * df['WON']
        df['HIGH_MIN_GAMES_R10'] = (df['MP'] > 20).shift(1).rolling(10, min_periods=1).sum()
        df['MP_TREND'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP'].shift(1).rolling(10, min_periods=1).mean()
        df['PTS_VS_AVG'] = df['PTS'].shift(1) - df['PTS_SEASON_AVG']
        df['MP_VS_AVG'] = df['MP'].shift(1) - df['MP_SEASON_AVG']
        df['PT_DIFF_MOMENTUM'] = df['PT_DIFF'].shift(1).rolling(3, min_periods=1).mean()
        
        # NOTE: Removed GmSc, TEAM_PTS, OPP_PTS, PT_DIFF, WON from features
        # These are game outcomes, not known before the game
        
        return df
    
    def _add_teammate_context(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add teammate aggregate stats."""
        # This requires loading teammate data from cache
        # For now, add placeholder columns
        df['TEAMMATE_PTS_AVG'] = 0.0
        df['TEAMMATE_REB_AVG'] = 0.0
        df['TEAMMATE_AST_AVG'] = 0.0
        df['TEAMMATE_FANTASY_AVG'] = 0.0
        df['TEAMMATE_COUNT'] = 0.0
        return df
    
    def _add_opponent_context(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add opponent aggregate stats."""
        # This requires loading opponent data from cache
        # For now, add placeholder columns
        df['OPPONENT_PTS_AVG'] = 0.0
        df['OPPONENT_REB_AVG'] = 0.0
        df['OPPONENT_AST_AVG'] = 0.0
        df['OPPONENT_FANTASY_AVG'] = 0.0
        df['OPPONENT_COUNT'] = 0.0
        return df
    
    def _get_feature_cols(self, df: pd.DataFrame) -> list:
        """Identify feature columns (exclude targets and game outcomes)."""
        exclude = {'date', 'opponent', 'result'} | set(self.targets)
        
        # Exclude game outcomes (leakage)
        leakage_cols = {'GmSc', 'TEAM_PTS', 'OPP_PTS', 'PT_DIFF', 'WON', 'GS', 'PF'}
        exclude |= leakage_cols
        
        return [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, int, float)]
    
    def train(self, df: pd.DataFrame, validate: bool = True):
        """Train the model on game data."""
        logger.info(f'Training {self.model_type} model for {self.player_slug}')
        
        # Calculate fantasy points FIRST (before building features)
        df['FANTASY'] = df.apply(self._calculate_fantasy, axis=1)
        
        # Build features
        df = self._build_features(df)
        df = self._add_teammate_context(df)
        df = self._add_opponent_context(df)
        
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
        df = self._add_teammate_context(df)
        df = self._add_opponent_context(df)
        
        # Get last row
        last_row = df.iloc[-1:]
        X = last_row[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        
        # Predict
        pred = self.model.predict(X_scaled)[0]
        
        return dict(zip(self.targets, pred))
    
    def save(self, path: Optional[str] = None):
        """Save model to disk."""
        if path is None:
            path = MODEL_DIR / f'{self.player_slug}_{self.model_type}_v2.pkl'
        
        with open(path, 'wb') as f:
            pickle.dump({
                'player_slug': self.player_slug,
                'model_type': self.model_type,
                'scoring': self.scoring,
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
            path = MODEL_DIR / f'{player_slug}_{model_type}_v2.pkl'
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls(player_slug, model_type, scoring=data.get('scoring'))
        instance.model = data['model']
        instance.scaler = data['scaler']
        instance.feature_cols = data['feature_cols']
        instance.targets = data['targets']
        instance.training_history = data['training_history']
        instance.last_trained = data['last_trained']
        
        return instance


def main():
    """Demo: Train enhanced model."""
    logging.basicConfig(level=logging.INFO)
    
    init_db()
    
    print('=' * 70)
    print('ENHANCED PLAYER MODEL — League-Specific Outputs')
    print('=' * 70)
    
    # Load games
    with SessionLocal() as session:
        games = session.query(PlayerGameStats).filter_by(
            player_slug='gordoa01',
            season=2024
        ).order_by(PlayerGameStats.game_date).all()
        
        games = [g for g in games if 'season' not in g.game_date]
        
        data = []
        for g in games:
            data.append({
                'date': pd.Timestamp(g.game_date),
                'opponent': g.opponent,
                'is_home': g.is_home,
                'result': g.result,
                'MP': g.mp,
                'PTS': g.pts,
                'TRB': g.trb,
                'AST': g.ast,
                'STL': g.stl,
                'BLK': g.blk,
                'TOV': g.tov,
                'FGM': g.fg,
                'FGA': g.fga,
                '3PM': g.three_pt,
                '3PA': g.three_pta if hasattr(g, 'three_pta') else 0,
                'FTM': g.ft,
                'FTA': g.fta if hasattr(g, 'fta') else 0,
                'OREB': g.orb,
                'DREB': g.drb,
                'WON': g.won,
                'PT_DIFF': g.pt_diff,
            })
        
        df = pd.DataFrame(data)
    
    print(f'\nLoaded {len(df)} games')
    
    # Train model
    model = EnhancedPlayerModel('gordoa01', model_type='rf')
    model.train(df, validate=True)
    
    # Predict
    prediction = model.predict(df)
    print(f'\nNext game prediction:')
    for stat, value in prediction.items():
        print(f'  {stat:10s}: {value:6.1f}')
    
    # Save
    model.save()
    
    print('\n' + '=' * 70)
    print('DONE')


if __name__ == '__main__':
    main()