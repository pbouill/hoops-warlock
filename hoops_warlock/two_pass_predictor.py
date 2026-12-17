#!/usr/bin/env python3
"""
Two-pass prediction system.
Pass 1: Predict all players' stats for a given game day using their individual models
Pass 2: Use pass 1 predictions as context features for the target player's prediction

This creates a more realistic prediction pipeline where:
- Each player has their own model trained on their history
- Predictions for all players are made for a game day
- Those predictions feed into the target player's context
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.build_team_mapping import load_team_mapping
from hoops_warlock.player_tokenization import PlayerTokenizer

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class TwoPassPredictor:
    """Two-pass prediction system."""
    
    def __init__(self):
        self.player_models = {}  # player_slug -> trained model
        self.tokenizer = PlayerTokenizer()
        
    def train_all_player_models(self):
        """Train individual models for all players in the cache."""
        logger.info("Training individual models for all players...")
        
        with SessionLocal() as session:
            # Get all unique players
            players = session.query(PlayerGameStats.player_slug).distinct().all()
            player_slugs = [p[0] for p in players]
            
            logger.info(f"Found {len(player_slugs)} players to train")
            
            # For now, just train Aaron Gordon as a test case
            # In production, you'd train all players
            self._train_player_model('gordoa01')
            
        return len(self.player_models)
    
    def _train_player_model(self, player_slug: str):
        """Train a model for a specific player."""
        # This would use the same training logic as retrain_gordon_with_tokenization.py
        # For now, we'll use a simplified version
        logger.info(f"Training model for {player_slug}")
        
        # Placeholder - in production, this would load the trained model
        self.player_models[player_slug] = {
            'model': None,
            'scaler': None,
            'feature_cols': [],
            'target_cols': []
        }
    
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
            
            player_slugs = [g.player_slug for g in games]
            
            logger.info(f"Found {len(player_slugs)} players who played on {game_date}")
            
            # For each player, predict their stats
            for player_slug in player_slugs:
                # Use their individual model to predict
                # For now, use a simple heuristic
                # In production, this would use the trained model
                
                player_games = session.query(PlayerGameStats).filter(
                    PlayerGameStats.player_slug == player_slug,
                    PlayerGameStats.game_date < game_date,
                    ~PlayerGameStats.game_date.like('%season%')
                ).all()
                
                if player_games:
                    # Use last 5 game average as prediction
                    recent_games = sorted(player_games, key=lambda g: g.game_date, reverse=True)[:5]
                    
                    predictions[player_slug] = {
                        'MP': np.mean([g.mp for g in recent_games]),
                        'STL': np.mean([g.stl for g in recent_games]),
                        'BLK': np.mean([g.blk for g in recent_games]),
                        'TOV': np.mean([g.tov for g in recent_games]),
                        'PF': np.mean([g.pf for g in recent_games]) if hasattr(recent_games[0], 'pf') else 0,
                        'FGM': np.mean([g.fg for g in recent_games]),
                        'FGA': np.mean([g.fga for g in recent_games]),
                        '3PM': np.mean([g.three_pt for g in recent_games]),
                        '3PA': np.mean([g.three_pta for g in recent_games]) if hasattr(recent_games[0], 'three_pta') else 0,
                        'FTM': np.mean([g.ft for g in recent_games]),
                        'FTA': np.mean([g.fta for g in recent_games]) if hasattr(recent_games[0], 'fta') else 0,
                        'OREB': np.mean([g.orb for g in recent_games]),
                        'DREB': np.mean([g.drb for g in recent_games]),
                    }
                else:
                    # No history, use league average
                    predictions[player_slug] = {
                        'MP': 20.0,
                        'STL': 0.5,
                        'BLK': 0.3,
                        'TOV': 1.0,
                        'PF': 2.0,
                        'FGM': 3.0,
                        'FGA': 6.0,
                        '3PM': 0.5,
                        '3PA': 1.5,
                        'FTM': 1.0,
                        'FTA': 1.5,
                        'OREB': 1.0,
                        'DREB': 3.0,
                    }
        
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
        
        # Build features using pass 1 predictions
        features = self._build_features_with_predictions(
            target_player, game_date, pass1_predictions
        )
        
        # Use target player's model to predict
        # For now, use a simple heuristic
        # In production, this would use the trained model
        
        with SessionLocal() as session:
            # Get target player's history
            player_games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == target_player,
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).all()
            
            if player_games:
                # Use last 5 game average as base prediction
                recent_games = sorted(player_games, key=lambda g: g.game_date, reverse=True)[:5]
                
                predictions = {
                    'MP': np.mean([g.mp for g in recent_games]),
                    'STL': np.mean([g.stl for g in recent_games]),
                    'BLK': np.mean([g.blk for g in recent_games]),
                    'TOV': np.mean([g.tov for g in recent_games]),
                    'PF': np.mean([g.pf for g in recent_games]) if hasattr(recent_games[0], 'pf') else 0,
                    'FGM': np.mean([g.fg for g in recent_games]),
                    'FGA': np.mean([g.fga for g in recent_games]),
                    '3PM': np.mean([g.three_pt for g in recent_games]),
                    '3PA': np.mean([g.three_pta for g in recent_games]) if hasattr(recent_games[0], 'three_pta') else 0,
                    'FTM': np.mean([g.ft for g in recent_games]),
                    'FTA': np.mean([g.fta for g in recent_games]) if hasattr(recent_games[0], 'fta') else 0,
                    'OREB': np.mean([g.orb for g in recent_games]),
                    'DREB': np.mean([g.drb for g in recent_games]),
                }
            else:
                # No history, use league average
                predictions = {
                    'MP': 20.0,
                    'STL': 0.5,
                    'BLK': 0.3,
                    'TOV': 1.0,
                    'PF': 2.0,
                    'FGM': 3.0,
                    'FGA': 6.0,
                    '3PM': 0.5,
                    '3PA': 1.5,
                    'FTM': 1.0,
                    'FTA': 1.5,
                    'OREB': 1.0,
                    'DREB': 3.0,
                }
        
        logger.info(f"Pass 2 complete: {target_player} predicted")
        return predictions
    
    def _build_features_with_predictions(
        self, 
        target_player: str, 
        game_date: str,
        pass1_predictions: Dict[str, Dict[str, float]]
    ) -> Dict[str, float]:
        """Build features using pass 1 predictions."""
        
        features = {}
        
        # Get team mapping
        team_mapping = load_team_mapping()
        
        # Get target player's team
        target_team = team_mapping.get(target_player)
        if not target_team:
            return features
        
        # Get opponent team from game date
        with SessionLocal() as session:
            game = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == target_player,
                PlayerGameStats.game_date == game_date
            ).first()
            
            if not game:
                return features
            
            # Parse opponent from opponent field
            opponent_str = game.opponent
            if 'vs. ' in opponent_str:
                opponent_team = opponent_str.split('vs. ')[-1].strip()
            elif ' @ ' in opponent_str:
                opponent_team = opponent_str.split(' @ ')[-1].strip()
            else:
                opponent_team = opponent_str
        
        # Build teammate features using pass 1 predictions
        teammates = [p for p, t in team_mapping.items() if t == target_team and p != target_player]
        
        if teammates:
            # Use pass 1 predictions for teammates
            teammate_predictions = [pass1_predictions.get(p, {}) for p in teammates]
            
            features['teammate_mp_avg'] = np.mean([p.get('MP', 0) for p in teammate_predictions])
            features['teammate_pts_avg'] = np.mean([
                p.get('FGM', 0) * 2 + p.get('3PM', 0) * 3 + p.get('FTM', 0) 
                for p in teammate_predictions
            ])
            features['teammate_trb_avg'] = np.mean([
                p.get('OREB', 0) + p.get('DREB', 0) 
                for p in teammate_predictions
            ])
            features['teammate_ast_avg'] = 0  # Would need AST in predictions
        
        # Build opponent features using pass 1 predictions
        opponents = [p for p, t in team_mapping.items() if t == opponent_team]
        
        if opponents:
            # Use pass 1 predictions for opponents
            opponent_predictions = [pass1_predictions.get(p, {}) for p in opponents]
            
            features['opponent_mp_avg'] = np.mean([p.get('MP', 0) for p in opponent_predictions])
            features['opponent_pts_avg'] = np.mean([
                p.get('FGM', 0) * 2 + p.get('3PM', 0) * 3 + p.get('FTM', 0) 
                for p in opponent_predictions
            ])
            features['opponent_trb_avg'] = np.mean([
                p.get('OREB', 0) + p.get('DREB', 0) 
                for p in opponent_predictions
            ])
            features['opponent_ast_avg'] = 0  # Would need AST in predictions
        
        return features


def main():
    logging.basicConfig(level=logging.INFO)
    
    print('='*70)
    print('TWO-PASS PREDICTION SYSTEM')
    print('='*70)
    
    # Initialize database
    init_db()
    
    # Create predictor
    predictor = TwoPassPredictor()
    
    # Train all player models
    print('\n1. Training individual player models...')
    num_models = predictor.train_all_player_models()
    print(f'   Trained {num_models} models')
    
    # Test on a specific game day
    test_date = '2024-11-15'
    
    print(f'\n2. Pass 1: Predicting all players for {test_date}...')
    pass1_predictions = predictor.predict_all_players_for_game_day(test_date)
    print(f'   Predicted {len(pass1_predictions)} players')
    
    print(f'\n3. Pass 2: Predicting Aaron Gordon for {test_date}...')
    gordon_predictions = predictor.predict_target_player_with_predictions(
        'gordoa01', test_date, pass1_predictions
    )
    
    print(f'\nAaron Gordon predictions:')
    for stat, value in gordon_predictions.items():
        print(f'  {stat}: {value:.2f}')
    
    print('\n' + '='*70)
    print('DONE')


if __name__ == '__main__':
    main()