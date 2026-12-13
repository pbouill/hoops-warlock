#!/usr/bin/env python3
"""
CLI for managing per-player predictive models.

Usage:
    # Train a new model
    python manage_models.py train gordoa01 --season 2024
    
    # Predict next game
    python manage_models.py predict gordoa01
    
    # Update model with new game
    python manage_models.py update gordoa01 --game '{"date": "2024-11-15", "PTS": 25, ...}'
    
    # List all models
    python manage_models.py list
    
    # Show model status
    python manage_models.py status gordoa01
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from hoops_warlock.player_model import ModelTrainer, PlayerModel
from hoops_warlock.stats_cache import init_db

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

MODEL_DIR = Path('./models')


def cmd_train(args):
    """Train a new model."""
    init_db()
    
    trainer = ModelTrainer(args.player, model_type=args.model_type)
    trainer.load_games(season=args.season)
    trainer.train(validate=not args.no_validate)
    
    # Save model
    trainer.model.save()
    
    print(f'\n✅ Trained {args.model_type} model for {args.player}')
    print(f'   Games: {len(trainer.games)}')
    print(f'   Features: {len(trainer.model.feature_cols)}')
    print(f'   Saved to: {MODEL_DIR / f"{args.player}_{args.model_type}.pkl"}')


def cmd_predict(args):
    """Predict next game."""
    model_path = MODEL_DIR / f'{args.player}_{args.model_type}.pkl'
    
    if not model_path.exists():
        print(f'❌ Model not found: {model_path}')
        print(f'   Train first: python manage_models.py train {args.player}')
        sys.exit(1)
    
    # Load model
    model = PlayerModel.load(args.player, args.model_type)
    
    # Load games from cache
    trainer = ModelTrainer(args.player, args.model_type)
    trainer.load_games(season=args.season)
    
    # Predict
    prediction = model.predict(trainer.games)
    
    print(f'\n🔮 Next game prediction for {args.player}:')
    print(f'   Model: {args.model_type}')
    print(f'   Trained on: {len(trainer.games)} games')
    print()
    
    for stat, value in prediction.items():
        print(f'   {stat:10s}: {value:6.1f}')


def cmd_update(args):
    """Update model with new game."""
    model_path = MODEL_DIR / f'{args.player}_{args.model_type}.pkl'
    
    if not model_path.exists():
        print(f'❌ Model not found: {model_path}')
        sys.exit(1)
    
    # Parse game data
    try:
        game_data = json.loads(args.game)
    except json.JSONDecodeError as e:
        print(f'❌ Invalid JSON: {e}')
        sys.exit(1)
    
    # Load trainer
    trainer = ModelTrainer(args.player, args.model_type)
    trainer.load_games(season=args.season)
    
    # Update
    trainer.update_with_game(game_data)
    
    print(f'\n✅ Updated model with new game')
    print(f'   Now trained on: {len(trainer.games)} games')


def cmd_list(args):
    """List all models."""
    if not MODEL_DIR.exists():
        print('No models found')
        return
    
    models = list(MODEL_DIR.glob('*.pkl'))
    
    if not models:
        print('No models found')
        return
    
    print(f'\n📦 Models ({len(models)}):')
    for model_path in sorted(models):
        # Parse filename
        parts = model_path.stem.split('_')
        if len(parts) >= 2:
            player = parts[0]
            model_type = parts[1]
            
            # Load to get status
            try:
                model = PlayerModel.load(player, model_type)
                print(f'   {player:15s} {model_type:5s}  {len(model.training_history)} training runs')
            except:
                print(f'   {player:15s} {model_type:5s}  (error loading)')


def cmd_status(args):
    """Show model status."""
    model_path = MODEL_DIR / f'{args.player}_{args.model_type}.pkl'
    
    if not model_path.exists():
        print(f'❌ Model not found: {model_path}')
        sys.exit(1)
    
    # Load model
    model = PlayerModel.load(args.player, args.model_type)
    
    print(f'\n📊 Model status for {args.player}:')
    print(f'   Type: {args.model_type}')
    print(f'   Features: {len(model.feature_cols)}')
    print(f'   Targets: {", ".join(model.targets)}')
    print(f'   Last trained: {model.last_trained}')
    print(f'   Training runs: {len(model.training_history)}')
    
    if model.training_history:
        print(f'\n   Training history:')
        for run in model.training_history[-5:]:  # Last 5 runs
            print(f'     {run["timestamp"]}: {run["n_games"]} games, {run["n_features"]} features')


def main():
    parser = argparse.ArgumentParser(description='Manage per-player predictive models')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new model')
    train_parser.add_argument('player', help='Player slug (e.g., gordoa01)')
    train_parser.add_argument('--season', type=int, default=2024, help='Season year')
    train_parser.add_argument('--model-type', default='rf', choices=['rf', 'gb'], help='Model type')
    train_parser.add_argument('--no-validate', action='store_true', help='Skip validation')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict next game')
    predict_parser.add_argument('player', help='Player slug')
    predict_parser.add_argument('--season', type=int, default=2024, help='Season year')
    predict_parser.add_argument('--model-type', default='rf', choices=['rf', 'gb'], help='Model type')
    
    # Update command
    update_parser = subparsers.add_parser('update', help='Update model with new game')
    update_parser.add_argument('player', help='Player slug')
    update_parser.add_argument('--game', required=True, help='Game data as JSON')
    update_parser.add_argument('--season', type=int, default=2024, help='Season year')
    update_parser.add_argument('--model-type', default='rf', choices=['rf', 'gb'], help='Model type')
    
    # List command
    subparsers.add_parser('list', help='List all models')
    
    # Status command
    status_parser = subparsers.add_parser('status', help='Show model status')
    status_parser.add_argument('player', help='Player slug')
    status_parser.add_argument('--model-type', default='rf', choices=['rf', 'gb'], help='Model type')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'predict':
        cmd_predict(args)
    elif args.command == 'update':
        cmd_update(args)
    elif args.command == 'list':
        cmd_list(args)
    elif args.command == 'status':
        cmd_status(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()