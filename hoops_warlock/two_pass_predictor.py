#!/usr/bin/env python3
"""
Two-pass prediction system using trained individual player models.
Pass 1: Predict all players' stats for a given game day using their individual models
Pass 2: Use pass 1 predictions as context features for the target player's prediction
"""

import logging
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.build_team_mapping import load_team_mapping
from hoops_warlock.player_tokenization import PlayerTokenizer

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

MODELS_DIR = Path('./trained_models')

# Targets (atomic stats)
TARGETS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']

# League average fallback
LEAGUE_AVG = {
    'MP': 20.0, 'STL': 0.5, 'BLK': 0.3, 'TOV': 1.0, 'PF': 2.0,
    'FGM': 3.0, 'FGA': 6.0, '3PM': 0.5, '3PA': 1.5,
    'FTM': 1.0, 'FTA': 1.5, 'OREB': 1.0, 'DREB': 3.0,
}


class TwoPassPredictor:
    """Two-pass prediction system using trained individual models."""
    
    def __init__(self):
        self.player_models = {}  # player_slug -> model_data
        self.tokenizer = PlayerTokenizer()
        self.team_mapping = load_team_mapping()
        self._load_models()
    
    def _load_models(self):
        """Load all trained models from disk."""
        if not MODELS_DIR.exists():
            logger.warning(f"Models directory {MODELS_DIR} does not exist")
            return
        
        for model_file in MODELS_DIR.glob('*.pkl'):
            player_slug = model_file.stem
            try:
                with open(model_file, 'rb') as f:
                    self.player_models[player_slug] = pickle.load(f)
            except Exception as e:
                logger.error(f"Failed to load model for {player_slug}: {e}")
        
        logger.info(f"Loaded {len(self.player_models)} trained models")
    
    def _get_player_history(self, player_slug: str, game_date: str) -> pd.DataFrame:
        """Get a player's game history before a given date."""
        with SessionLocal() as session:
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == player_slug,
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).order_by(PlayerGameStats.game_date).all()
            
            data = []
            for g in games:
                data.append({
                    'date': g.game_date,
                    'opponent': g.opponent,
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
            
            return pd.DataFrame(data)
    
    def _build_features_for_model(self, player_slug: str, history: pd.DataFrame, 
                                   pass1_predictions: Optional[Dict] = None) -> Optional[np.ndarray]:
        """Build feature vector for a player's model prediction."""
        if history.empty:
            return None
        
        # Check if we have a trained model for this player
        if player_slug not in self.player_models:
            return None
        
        model_data = self.player_models[player_slug]
        feature_cols = model_data['feature_cols']
        
        # Build features from history
        features = {}
        
        # Rolling averages (3, 5, 10 game)
        for window in [3, 5, 10]:
            recent = history.tail(window)
            for target in TARGETS:
                features[f'{target}_roll{window}'] = recent[target].mean()
        
        # Temporal features
        if len(history) > 0:
            last_date = pd.Timestamp(history.iloc[-1]['date'])
            # Use a reasonable current date for prediction
            current_date = pd.Timestamp('2024-11-15')  # Default
            features['days_rest'] = (current_date - last_date).days
            features['back_to_back'] = 1 if features['days_rest'] <= 1 else 0
            features['game_num'] = len(history)
            features['season_pct'] = min(len(history) / 82.0, 1.0)  # Approximate
        
        # Tokenization features (teammate/opponent aggregates)
        team = self.team_mapping.get(player_slug)
        if team and pass1_predictions:
            # Get teammates
            teammates = [p for p, t in self.team_mapping.items() if t == team and p != player_slug]
            
            if teammates:
                teammate_preds = [pass1_predictions.get(p, {}) for p in teammates]
                features['teammate_mp_avg'] = np.mean([p.get('MP', 0) for p in teammate_preds])
                features['teammate_pts_avg'] = np.mean([
                    p.get('FGM', 0) * 2 + p.get('3PM', 0) * 3 + p.get('FTM', 0) 
                    for p in teammate_preds
                ])
                features['teammate_trb_avg'] = np.mean([
                    p.get('OREB', 0) + p.get('DREB', 0) 
                    for p in teammate_preds
                ])
                features['teammate_count'] = len(teammates)
            
            # Get opponent info from the last game's opponent
            last_opponent = history.iloc[-1]['opponent'] if not history.empty else None
            if last_opponent:
                opponent_team = last_opponent.split('vs. ')[-1].split(' @ ')[-1].strip()
                opponents = [p for p, t in self.team_mapping.items() if t == opponent_team]
                
                if opponents:
                    opponent_preds = [pass1_predictions.get(p, {}) for p in opponents]
                    features['opponent_mp_avg'] = np.mean([p.get('MP', 0) for p in opponent_preds])
                    features['opponent_pts_avg'] = np.mean([
                        p.get('FGM', 0) * 2 + p.get('3PM', 0) * 3 + p.get('FTM', 0) 
                        for p in opponent_preds
                    ])
                    features['opponent_trb_avg'] = np.mean([
                        p.get('OREB', 0) + p.get('DREB', 0) 
                        for p in opponent_preds
                    ])
                    features['opponent_count'] = len(opponents)
        
        # Build feature vector in the order the model expects
        feature_vector = []
        for col in feature_cols:
            feature_vector.append(features.get(col, 0))
        
        return np.array(feature_vector).reshape(1, -1)
    
    def _predict_with_model(self, player_slug: str, feature_vector: np.ndarray) -> Dict[str, float]:
        """Use a trained model to predict stats for a player."""
        if player_slug not in self.player_models:
            return LEAGUE_AVG.copy()
        
        model_data = self.player_models[player_slug]
        model = model_data['model']
        scaler = model_data['scaler']
        
        try:
            # Scale and predict
            feature_scaled = scaler.transform(feature_vector)
            prediction = model.predict(feature_scaled)[0]
            
            # Build prediction dict
            predictions = {}
            for i, target in enumerate(TARGETS):
                predictions[target] = max(0, prediction[i])  # No negative stats
            
            return predictions
        except Exception as e:
            logger.error(f"Prediction failed for {player_slug}: {e}")
            return LEAGUE_AVG.copy()
    
    def _predict_heuristic(self, player_slug: str, game_date: str) -> Dict[str, float]:
        """Fallback: predict using simple heuristics (last 5 game average)."""
        history = self._get_player_history(player_slug, game_date)
        
        if history.empty:
            return LEAGUE_AVG.copy()
        
        recent = history.tail(5)
        predictions = {}
        for target in TARGETS:
            predictions[target] = recent[target].mean()
        
        return predictions
    
    def predict_all_players_for_game_day(self, game_date: str) -> Dict[str, Dict[str, float]]:
        """
        Pass 1: Predict stats for all players playing on a given game day.
        
        Returns: {player_slug: {stat_name: predicted_value}}
        """
        logger.info(f"Pass 1: Predicting all players for {game_date}")
        
        predictions = {}
        
        with SessionLocal() as session:
            # Get all players who played on this date
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.game_date == game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).all()
            
            player_slugs = list(set([g.player_slug for g in games]))
            
            logger.info(f"Found {len(player_slugs)} players who played on {game_date}")
            
            # For each player, predict their stats
            for player_slug in player_slugs:
                # Get history before game date
                history = self._get_player_history(player_slug, game_date)
                
                if player_slug in self.player_models:
                    # Use trained model
                    feature_vector = self._build_features_for_model(player_slug, history)
                    if feature_vector is not None:
                        predictions[player_slug] = self._predict_with_model(player_slug, feature_vector)
                    else:
                        predictions[player_slug] = self._predict_heuristic(player_slug, game_date)
                else:
                    # Fallback to heuristic
                    predictions[player_slug] = self._predict_heuristic(player_slug, game_date)
        
        logger.info(f"Pass 1 complete: {len(predictions)} players predicted")
        return predictions
    
    def predict_target_player_with_predictions(
        self, 
        target_player: str, 
        game_date: str,
        pass1_predictions: Dict[str, Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Pass 2: Predict target player's stats using pass 1 predictions as context.
        
        Args:
            target_player: Player to predict
            game_date: Game date
            pass1_predictions: Predictions from pass 1
            
        Returns:
            {stat_name: predicted_value}
        """
        logger.info(f"Pass 2: Predicting {target_player} for {game_date}")
        
        # Get target player's history
        history = self._get_player_history(target_player, game_date)
        
        if target_player in self.player_models:
            # Use trained model with pass 1 context
            feature_vector = self._build_features_for_model(
                target_player, history, pass1_predictions
            )
            if feature_vector is not None:
                prediction = self._predict_with_model(target_player, feature_vector)
                logger.info(f"Pass 2 complete: {target_player} predicted with model")
                return prediction
        
        # Fallback: use pass 1 prediction if available, otherwise heuristic
        if target_player in pass1_predictions:
            logger.info(f"Pass 2 complete: {target_player} using pass 1 prediction")
            return pass1_predictions[target_player]
        
        # Final fallback: heuristic
        logger.info(f"Pass 2 complete: {target_player} using heuristic")
        return self._predict_heuristic(target_player, game_date)
    
    def evaluate_two_pass_system(self, test_date: str, target_player: str) -> Dict:
        """
        Evaluate the two-pass system by comparing predictions to actuals.
        
        Returns metrics comparing pass 1 vs pass 2 predictions.
        """
        # Get actual stats for the target player on this date
        with SessionLocal() as session:
            actual_game = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == target_player,
                PlayerGameStats.game_date == test_date
            ).first()
        
        if not actual_game:
            return {'error': f'No actual data for {target_player} on {test_date}'}
        
        # Get actual values
        actual = {
            'MP': actual_game.mp,
            'STL': actual_game.stl,
            'BLK': actual_game.blk,
            'TOV': actual_game.tov,
            'PF': actual_game.pf if hasattr(actual_game, 'pf') else 0,
            'FGM': actual_game.fg,
            'FGA': actual_game.fga,
            '3PM': actual_game.three_pt,
            '3PA': actual_game.three_pta if hasattr(actual_game, 'three_pta') else 0,
            'FTM': actual_game.ft,
            'FTA': actual_game.fta if hasattr(actual_game, 'fta') else 0,
            'OREB': actual_game.orb,
            'DREB': actual_game.drb,
        }
        
        # Pass 1: predict all players
        pass1_predictions = self.predict_all_players_for_game_day(test_date)
        pass1_pred = pass1_predictions.get(target_player, LEAGUE_AVG.copy())
        
        # Pass 2: predict target with pass 1 context
        pass2_pred = self.predict_target_player_with_predictions(
            target_player, test_date, pass1_predictions
        )
        
        # Calculate metrics for both passes
        results = {
            'date': test_date,
            'player': target_player,
            'actual': actual,
            'pass1': pass1_pred,
            'pass2': pass2_pred,
        }
        
        # Per-stat comparison
        stat_comparison = {}
        for stat in TARGETS:
            a = actual[stat]
            p1 = pass1_pred.get(stat, 0)
            p2 = pass2_pred.get(stat, 0)
            
            p1_error = abs(a - p1)
            p2_error = abs(a - p2)
            
            stat_comparison[stat] = {
                'actual': a,
                'pass1': p1,
                'pass2': p2,
                'pass1_error': p1_error,
                'pass2_error': p2_error,
                'improvement': p1_error - p2_error,
            }
        
        results['stat_comparison'] = stat_comparison
        
        # Aggregate metrics
        p1_mae = np.mean([s['pass1_error'] for s in stat_comparison.values()])
        p2_mae = np.mean([s['pass2_error'] for s in stat_comparison.values()])
        
        results['pass1_mae'] = p1_mae
        results['pass2_mae'] = p2_mae
        results['mae_improvement'] = p1_mae - p2_mae
        
        return results


def main():
    logging.basicConfig(level=logging.INFO)
    
    print('='*70)
    print('TWO-PASS PREDICTION SYSTEM (WITH TRAINED MODELS)')
    print('='*70)
    
    # Initialize database
    init_db()
    
    # Create predictor
    predictor = TwoPassPredictor()
    
    print(f'\nLoaded {len(predictor.player_models)} trained models')
    
    # Test on a specific game day
    test_date = '2024-11-15'
    
    print(f'\n1. Pass 1: Predicting all players for {test_date}...')
    pass1_predictions = predictor.predict_all_players_for_game_day(test_date)
    print(f'   Predicted {len(pass1_predictions)} players')
    
    # Show a few predictions
    print(f'\n   Sample predictions:')
    for player in list(pass1_predictions.keys())[:5]:
        pred = pass1_predictions[player]
        print(f'   {player}: MP={pred["MP"]:.1f}, FGM={pred["FGM"]:.1f}, FGA={pred["FGA"]:.1f}')
    
    print(f'\n2. Pass 2: Predicting Aaron Gordon for {test_date}...')
    gordon_predictions = predictor.predict_target_player_with_predictions(
        'gordoa01', test_date, pass1_predictions
    )
    
    print(f'\n   Aaron Gordon predictions:')
    for stat, value in gordon_predictions.items():
        print(f'   {stat}: {value:.2f}')
    
    # Evaluate
    print(f'\n3. Evaluating two-pass system...')
    eval_results = predictor.evaluate_two_pass_system(test_date, 'gordoa01')
    
    if 'error' in eval_results:
        print(f'   {eval_results["error"]}')
    else:
        print(f'\n   Comparison for {test_date}:')
        print(f'   {"Stat":<8} {"Actual":>8} {"Pass1":>8} {"Pass2":>8} {"P1 Err":>8} {"P2 Err":>8} {"Improve":>8}')
        print(f'   {"-"*60}')
        
        for stat, comp in eval_results['stat_comparison'].items():
            print(f'   {stat:<8} {comp["actual"]:>8.1f} {comp["pass1"]:>8.1f} {comp["pass2"]:>8.1f} '
                  f'{comp["pass1_error"]:>8.1f} {comp["pass2_error"]:>8.1f} {comp["improvement"]:>+8.1f}')
        
        print(f'\n   Pass 1 MAE: {eval_results["pass1_mae"]:.2f}')
        print(f'   Pass 2 MAE: {eval_results["pass2_mae"]:.2f}')
        print(f'   MAE Improvement: {eval_results["mae_improvement"]:+.2f}')
    
    print('\n' + '='*70)
    print('DONE')


if __name__ == '__main__':
    main()