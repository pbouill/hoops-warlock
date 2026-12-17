#!/usr/bin/env python3
"""
Test the transformer-based Aaron Gordon model on held-out games
This validates the model's generalization performance
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import logging
from datetime import datetime
import sys
import os

# Add the current directory to the path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aaron_gordon_transformer import (
    FantasyBasketballTransformer, TokenizationManager, 
    PredictionTokenization, create_aaron_gordon_dataset
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_train_test_split(games: List[Dict], test_size: int = 10) -> Tuple[List[Dict], List[Dict]]:
    """Split games into training and testing sets"""
    
    # Sort games by date to ensure proper time series split
    games.sort(key=lambda x: x['date'])
    
    # Training: first (len(games) - test_size) games
    # Testing: last test_size games
    train_games = games[:-test_size]
    test_games = games[-test_size:]
    
    return train_games, test_games


def prepare_tokenized_data(games: List[Dict], tokenization_manager: TokenizationManager) -> Tuple[List[PredictionTokenization], List[Dict]]:
    """Prepare tokenized data for training or testing"""
    
    tokenized_inputs = []
    targets = []
    
    for game in games:
        # Create tokenizations
        player_token = tokenization_manager.create_player_tokenization(game['player_profile'])
        game_token = tokenization_manager.create_game_tokenization(game)
        
        # Create prediction tokenization
        prediction_token = PredictionTokenization(
            target_player=player_token,
            game_context=game_token,
            teammate_tokens=[],  # Would be populated with actual teammates
            opponent_tokens=[],  # Would be populated with actual opponents
            predicted_teammate_stats=[],  # Would come from Layer 1
            predicted_opponent_stats=[]   # Would come from Layer 1
        )
        
        tokenized_inputs.append(prediction_token)
        targets.append({
            'minutes': game['minutes'],
            'points': game['points'],
            'rebounds': game['rebounds'],
            'assists': game['assists'],
            'steals': game['steals'],
            'blocks': game['blocks'],
            'turnovers': game['turnovers'],
            'fantasy_points': game['fantasy_points']
        })
    
    return tokenized_inputs, targets


def evaluate_model(model: FantasyBasketballTransformer, test_data: List[PredictionTokenization], 
                  test_targets: List[Dict]) -> Dict[str, float]:
    """Evaluate model performance on test data"""
    
    model.eval()
    
    all_predictions = {
        'minutes': [],
        'points': [],
        'rebounds': [],
        'assists': [],
        'steals': [],
        'blocks': [],
        'turnovers': [],
        'fantasy_points': []
    }
    
    all_actuals = {
        'minutes': [],
        'points': [],
        'rebounds': [],
        'assists': [],
        'steals': [],
        'blocks': [],
        'turnovers': [],
        'fantasy_points': []
    }
    
    with torch.no_grad():
        for token, target in zip(test_data, test_targets):
            predictions = model(token)
            
            # Store predictions
            all_predictions['minutes'].append(predictions['minutes'].item())
            all_predictions['points'].append(predictions['stats'][0][0].item())
            all_predictions['rebounds'].append(predictions['stats'][0][1].item())
            all_predictions['assists'].append(predictions['stats'][0][2].item())
            all_predictions['steals'].append(predictions['stats'][0][3].item())
            all_predictions['blocks'].append(predictions['stats'][0][4].item())
            all_predictions['turnovers'].append(predictions['stats'][0][5].item())
            all_predictions['fantasy_points'].append(predictions['fantasy_points'].item())
            
            # Store actuals
            for key, value in target.items():
                all_actuals[key].append(value)
    
    # Calculate metrics
    metrics = {}
    
    for stat in all_predictions.keys():
        pred_array = np.array(all_predictions[stat])
        actual_array = np.array(all_actuals[stat])
        
        # MAE
        mae = np.mean(np.abs(pred_array - actual_array))
        
        # RMSE
        rmse = np.sqrt(np.mean((pred_array - actual_array) ** 2))
        
        # R² score
        ss_res = np.sum((actual_array - pred_array) ** 2)
        ss_tot = np.sum((actual_array - np.mean(actual_array)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        metrics[stat] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mean_pred': np.mean(pred_array),
            'mean_actual': np.mean(actual_array),
            'std_pred': np.std(pred_array),
            'std_actual': np.std(actual_array)
        }
    
    return metrics


def compare_baselines(test_targets: List[Dict], model_metrics: Dict[str, Dict]) -> Dict[str, Dict]:
    """Compare model performance against simple baselines"""
    
    baselines = {}
    
    # Season average baseline
    season_avg_metrics = {}
    for stat in ['minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fantasy_points']:
        actual_values = [target[stat] for target in test_targets]
        season_avg = np.mean(actual_values)
        
        mae = np.mean(np.abs(season_avg - actual_values))
        rmse = np.sqrt(np.mean((season_avg - actual_values) ** 2))
        
        season_avg_metrics[stat] = {
            'mae': mae,
            'rmse': rmse,
            'baseline_value': season_avg
        }
    
    baselines['season_average'] = season_avg_metrics
    
    # Last game baseline (persistence)
    last_game_metrics = {}
    for stat in ['minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fantasy_points']:
        # Use the last game's value as prediction for all test games
        last_game_value = test_targets[-1][stat]
        actual_values = np.array([target[stat] for target in test_targets])
        
        mae = np.mean(np.abs(last_game_value - actual_values))
        rmse = np.sqrt(np.mean((last_game_value - actual_values) ** 2))
        
        last_game_metrics[stat] = {
            'mae': mae,
            'rmse': rmse,
            'baseline_value': last_game_value
        }
    
    baselines['last_game'] = last_game_metrics
    
    # 2-week naive average (last 10 games)
    naive_metrics = {}
    for stat in ['minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fantasy_points']:
        # Use average of last 10 games as prediction
        naive_avg = np.mean([target[stat] for target in test_targets[-10:]])
        actual_values = np.array([target[stat] for target in test_targets])
        
        mae = np.mean(np.abs(naive_avg - actual_values))
        rmse = np.sqrt(np.mean((naive_avg - actual_values) ** 2))
        
        naive_metrics[stat] = {
            'mae': mae,
            'rmse': rmse,
            'baseline_value': naive_avg
        }
    
    baselines['2week_naive'] = naive_metrics
    
    return baselines


def test_transformer_model():
    """Test the transformer model on held-out data"""
    
    print("🧪 Testing Transformer Model on Held-Out Games")
    print("=" * 60)
    
    # Create dataset
    games = create_aaron_gordon_dataset()
    print(f"Created dataset with {len(games)} games")
    
    # Split into train and test
    train_games, test_games = create_train_test_split(games, test_size=10)
    print(f"Training games: {len(train_games)}")
    print(f"Testing games: {len(test_games)}")
    
    # Initialize tokenization manager
    tokenization_manager = TokenizationManager()
    print(f"Vocabulary sizes: {tokenization_manager.vocab_sizes}")
    
    # Prepare training data
    train_data, train_targets = prepare_tokenized_data(train_games, tokenization_manager)
    print(f"Prepared {len(train_data)} training samples")
    
    # Prepare test data
    test_data, test_targets = prepare_tokenized_data(test_games, tokenization_manager)
    print(f"Prepared {len(test_data)} test samples")
    
    # Initialize model
    model = FantasyBasketballTransformer(tokenization_manager.vocab_sizes)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    print("\n🔄 Training transformer model...")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        
        for token, target in zip(train_data, train_targets):
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(token)
            
            # Calculate loss
            minutes_loss = criterion(predictions['minutes'], torch.tensor([[target['minutes']]]))
            stats_loss = criterion(predictions['stats'], torch.tensor([[
                target['points'], target['rebounds'], target['assists'],
                target['steals'], target['blocks'], target['turnovers']
            ]]))
            fantasy_loss = criterion(predictions['fantasy_points'], torch.tensor([[target['fantasy_points']]]))
            
            # Combined loss
            loss = minutes_loss + stats_loss + fantasy_loss
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_data)
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
    
    print("✅ Training complete!")
    
    # Evaluate on test data
    print("\n📊 Evaluating on held-out test data...")
    
    model_metrics = evaluate_model(model, test_data, test_targets)
    
    print("\n🎯 MODEL PERFORMANCE ON TEST DATA:")
    print("-" * 50)
    
    for stat, metrics in model_metrics.items():
        print(f"\n{stat.upper()}:")
        print(f"  MAE: {metrics['mae']:.2f}")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  R²: {metrics['r2']:.3f}")
        print(f"  Mean Prediction: {metrics['mean_pred']:.2f}")
        print(f"  Mean Actual: {metrics['mean_actual']:.2f}")
        print(f"  Std Prediction: {metrics['std_pred']:.2f}")
        print(f"  Std Actual: {metrics['std_actual']:.2f}")
    
    # Compare against baselines
    print("\n📈 BASELINE COMPARISONS:")
    print("-" * 50)
    
    baselines = compare_baselines(test_targets, model_metrics)
    
    for baseline_name, baseline_metrics in baselines.items():
        print(f"\n{baseline_name.replace('_', ' ').upper()}:")
        for stat, metrics in baseline_metrics.items():
            model_mae = model_metrics[stat]['mae']
            baseline_mae = metrics['mae']
            improvement = ((baseline_mae - model_mae) / baseline_mae * 100) if baseline_mae > 0 else 0
            
            print(f"  {stat}: Model MAE {model_mae:.2f} vs Baseline {baseline_mae:.2f} ({improvement:+.1f}%)")
    
    # Detailed analysis
    print("\n🔍 DETAILED ANALYSIS:")
    print("-" * 50)
    
    # Check if model beats baselines
    minutes_improvement = ((baselines['2week_naive']['minutes']['mae'] - model_metrics['minutes']['mae']) / 
                          baselines['2week_naive']['minutes']['mae'] * 100)
    fantasy_improvement = ((baselines['2week_naive']['fantasy_points']['mae'] - model_metrics['fantasy_points']['mae']) / 
                          baselines['2week_naive']['fantasy_points']['mae'] * 100)
    
    print(f"Minutes improvement over 2-week naive: {minutes_improvement:+.1f}%")
    print(f"Fantasy points improvement over 2-week naive: {fantasy_improvement:+.1f}%")
    
    # Check R² scores
    positive_r2_count = sum(1 for metrics in model_metrics.values() if metrics['r2'] > 0)
    print(f"Stats with positive R²: {positive_r2_count}/{len(model_metrics)}")
    
    # Overall assessment
    print("\n🏆 OVERALL ASSESSMENT:")
    print("-" * 50)
    
    if minutes_improvement > 10 and fantasy_improvement > 10:
        print("✅ Model significantly outperforms baselines")
    elif minutes_improvement > 0 and fantasy_improvement > 0:
        print("⚠️  Model slightly outperforms baselines")
    else:
        print("❌ Model underperforms baselines")
    
    if positive_r2_count >= len(model_metrics) * 0.7:
        print("✅ Good generalization (most R² scores positive)")
    elif positive_r2_count >= len(model_metrics) * 0.5:
        print("⚠️  Moderate generalization (some R² scores positive)")
    else:
        print("❌ Poor generalization (most R² scores negative)")
    
    print("\n" + "=" * 60)
    print("🎉 Transformer model validation complete!")


if __name__ == "__main__":
    test_transformer_model()