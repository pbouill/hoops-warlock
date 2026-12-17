#!/usr/bin/env python3
"""
Example: Using trained roster models for matchup predictions.
Demonstrates integration with the prediction system.
"""
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from hoops_warlock.central_player_index import CentralPlayerIndex
from train_roster_models import FantasyModelTrainer

MODELS_DIR = Path('./trained_models_roster')

def load_model(player_slug):
    """Load a trained player model."""
    model_path = MODELS_DIR / f'{player_slug}.pkl'
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data

def predict_player_next_game(player_slug, index):
    """Predict stats for a player's next game."""
    # Load model
    model_data = load_model(player_slug)
    
    # Load recent games
    df = index.load_player_games(player_slug)
    
    if len(df) == 0:
        raise ValueError(f"No game data for {player_slug}")
    
    # Engineer features
    trainer = FantasyModelTrainer(player_slug)
    df_features = trainer.engineer_features(df)
    
    # Get last game features
    last_row = df_features.iloc[-1:]
    X = last_row[model_data['feature_cols']].values
    X_scaled = model_data['scaler'].transform(X)
    
    # Predict
    predictions = model_data['model'].predict(X_scaled)[0]
    
    return dict(zip(model_data['targets'], predictions))

def calculate_fantasy_points(predictions, weights=None):
    """Calculate fantasy points from predictions."""
    if weights is None:
        # Standard fantasy weights
        weights = {
            'pts': 1.0,
            'reb': 1.2,
            'ast': 1.5,
            'stl': 3.0,
            'blk': 3.0,
            'tov': -1.0,
            '3pm': 0.5
        }
    
    fantasy_points = sum(
        predictions.get(stat, 0) * weight 
        for stat, weight in weights.items()
    )
    
    return fantasy_points

def main():
    """Main example."""
    print("="*80)
    print("MATCHUP PREDICTION EXAMPLE")
    print("="*80)
    print()
    
    index = CentralPlayerIndex()
    
    # Example: Predict for Aaron Gordon
    player_slug = 'gordoa01'
    print(f"Predicting next game for {player_slug}...")
    print()
    
    predictions = predict_player_next_game(player_slug, index)
    
    print("Predicted Stats:")
    print("-" * 40)
    for stat, value in sorted(predictions.items()):
        print(f"  {stat:10s}: {value:6.2f}")
    print()
    
    # Calculate fantasy points
    fantasy_points = calculate_fantasy_points(predictions)
    print(f"Predicted Fantasy Points: {fantasy_points:.1f}")
    print()
    
    # Example: Predict for multiple players
    print("\n" + "="*80)
    print("MULTI-PLAYER PREDICTIONS")
    print("="*80)
    print()
    
    roster = ['gordoa01', 'tatumj01', 'butlerji01', 'jokicni01']
    
    results = []
    for player in roster:
        try:
            preds = predict_player_next_game(player, index)
            fp = calculate_fantasy_points(preds)
            results.append({
                'player': player,
                'fantasy_points': fp,
                'pts': preds['pts'],
                'reb': preds['reb'],
                'ast': preds['ast']
            })
        except Exception as e:
            print(f"Error predicting {player}: {e}")
    
    # Sort by fantasy points
    results.sort(key=lambda x: x['fantasy_points'], reverse=True)
    
    print(f"{'Player':<15} {'FP':>8} {'PTS':>8} {'REB':>8} {'AST':>8}")
    print("-" * 55)
    for r in results:
        print(f"{r['player']:<15} {r['fantasy_points']:>8.1f} {r['pts']:>8.1f} {r['reb']:>8.1f} {r['ast']:>8.1f}")
    
    print()
    print("="*80)

if __name__ == '__main__':
    main()
