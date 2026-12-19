#!/usr/bin/env python3
"""
Train a single player with a single model type.

This is the atomic training job that can be dispatched independently.
Usage:
    train_player.py --player gordoa01 --model rf --out ./output/gordoa01_rf
    train_player.py --player gordoa01 --model transformer --out ./output/gordoa01_transformer
    train_player.py --player gordoa01 --model lstm --out ./output/gordoa01_lstm

Outputs:
    - model.pkl (or model.pt for transformer/lstm)
    - metrics.json
    - training_log.txt
"""

import argparse
import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

from hoops_warlock.central_player_index import CentralPlayerIndex
from hoops_warlock.feature_engineering import engineer_features, get_feature_columns, TARGETS
from hoops_warlock.remote_training import (
    dispatch_job,
    rf_arrays_from_games,
    run_server,
    sequence_arrays_from_games,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

SEQUENCE_LENGTH = 10
TRAIN_SPLIT = 0.8
MIN_GAMES = 50


class GameSequenceDataset(torch.utils.data.Dataset):
    """Dataset for sequential game modeling."""
    
    def __init__(self, games: pd.DataFrame, sequence_length: int = SEQUENCE_LENGTH):
        self.games = games.sort_values('date').reset_index(drop=True)
        self.sequence_length = sequence_length
        self.seq_feature_cols = [
            'points', 'reboundsTotal', 'assists', 'steals', 'blocks', 'turnovers', 'MP',
            'days_rest', 'is_home', 'back_to_back',
            'team_pts_avg', 'team_reb_avg', 'team_ast_avg',
        ]
        for col in self.seq_feature_cols:
            self.games[col] = pd.to_numeric(self.games[col], errors='coerce')
        self.games[self.seq_feature_cols] = self.games[self.seq_feature_cols].fillna(0.0)
        self.games[TARGETS] = self.games[TARGETS].fillna(0.0)
        
    def __len__(self):
        return max(0, len(self.games) - self.sequence_length)
    
    def __getitem__(self, idx):
        seq_games = self.games.iloc[idx:idx + self.sequence_length]
        features = seq_games[self.seq_feature_cols].values.astype(np.float32)
        target_game = self.games.iloc[idx + self.sequence_length]
        targets = target_game[TARGETS].values.astype(np.float32)
        return torch.FloatTensor(features), torch.FloatTensor(targets)


class TransformerModel(nn.Module):
    """Transformer for sequential game prediction."""
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2, output_dim: int = len(TARGETS)):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(SEQUENCE_LENGTH, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(d_model, output_dim)
        
    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape
        x = self.input_projection(x)
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        x = self.transformer(x)
        x = x[:, -1, :]  # Take last timestep
        return self.output_head(x)


class LSTMModel(nn.Module):
    """LSTM for sequential game prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, 
                 num_layers: int = 2, output_dim: int = len(TARGETS)):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=0.1 if num_layers > 1 else 0
        )
        self.output_head = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.output_head(lstm_out[:, -1, :])


def load_player_data(player_slug: str) -> pd.DataFrame:
    """Load and engineer features for a single player."""
    logger.info(f"Loading data for {player_slug}...")
    
    central_index = CentralPlayerIndex()
    
    # Get player info to find kaggle_person_id
    player_info = central_index.get_player_by_slug(player_slug)
    if not player_info:
        raise ValueError(f"Player {player_slug} not found in database")
    
    kaggle_person_id = player_info.get('kaggle_person_id')
    if not kaggle_person_id:
        raise ValueError(f"Player {player_slug} has no kaggle_person_id mapping")
    
    games_df = central_index.load_kaggle_data_in_memory('PlayerStatistics.csv')

    # Filter to player. The Kaggle CSV stores personId as float64 while the DB
    # maps kaggle_person_id as text, so compare on a normalized float to avoid
    # a silent float==str mismatch that yields zero games. (Float comparison is
    # safe here: personIds are small integers well within float64's exact range,
    # and the column may contain NaN rows that int64 casting would reject.)
    try:
        person_id = float(kaggle_person_id)
    except (TypeError, ValueError):
        raise ValueError(f"Player {player_slug} has an invalid kaggle_person_id: {kaggle_person_id!r}")
    player_games = games_df[games_df['personId'] == person_id].copy()
    
    if len(player_games) < MIN_GAMES:
        raise ValueError(f"Player {player_slug} has only {len(player_games)} games, need {MIN_GAMES}")
    
    # Engineer features. Pass the full Kaggle frame as full_dataset so the
    # head-to-head (and team-context) features can be computed in this
    # single-player/remote-dispatch path too. NOTE: this makes engineer_features
    # O(n_player_games x len(games_df)) for the context loops — significantly
    # slower than the previous no-full_dataset path for large frames.
    player_games = engineer_features(player_games, full_dataset=games_df, enable_topn=True)
    
    logger.info(f"Loaded {len(player_games)} games for {player_slug}")
    return player_games


def train_random_forest(games_df: pd.DataFrame) -> Dict:
    """Train RandomForest model."""
    logger.info("Training RandomForest...")
    
    feature_cols = get_feature_columns(games_df)
    X = games_df[feature_cols].values
    y = games_df[TARGETS].values
    
    # Split
    split_idx = int(len(X) * TRAIN_SPLIT)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_val_scaled)
    metrics = {}
    for i, target in enumerate(TARGETS):
        mae = mean_absolute_error(y_val[:, i], y_pred[:, i])
        r2 = r2_score(y_val[:, i], y_pred[:, i])
        metrics[target] = {'mae': float(mae), 'r2': float(r2)}
    
    return {
        'model': model,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'metrics': metrics,
        'train_games': len(X_train),
        'val_games': len(X_val),
    }


def train_transformer(games_df: pd.DataFrame) -> Dict:
    """Train Transformer model."""
    logger.info("Training Transformer...")
    
    dataset = GameSequenceDataset(games_df)
    if len(dataset) == 0:
        raise ValueError(f"Not enough games for sequence modeling (need > {SEQUENCE_LENGTH})")
    
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Get input dimension from first batch
    sample_seq, _ = dataset[0]
    input_dim = sample_seq.shape[1]
    
    model = TransformerModel(input_dim=input_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Train
    model.train()
    for epoch in range(50):
        total_loss = 0
        for seq, targets in dataloader:
            optimizer.zero_grad()
            predictions = model(seq)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch + 1}/50, Loss: {total_loss / len(dataloader):.4f}")
    
    # Evaluate on last 20% of sequences
    eval_size = max(1, len(dataset) // 5)
    eval_dataset = torch.utils.data.Subset(dataset, range(len(dataset) - eval_size, len(dataset)))
    eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=32, shuffle=False)
    
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for seq, targets in eval_loader:
            preds = model(seq)
            all_preds.append(preds.numpy())
            all_targets.append(targets.numpy())
    
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    metrics = {}
    for i, target in enumerate(TARGETS):
        mae = mean_absolute_error(all_targets[:, i], all_preds[:, i])
        r2 = r2_score(all_targets[:, i], all_preds[:, i])
        metrics[target] = {'mae': float(mae), 'r2': float(r2)}
    
    return {
        'model': model,
        'metrics': metrics,
        'train_games': len(dataset) - eval_size,
        'val_games': eval_size,
    }


def train_lstm(games_df: pd.DataFrame) -> Dict:
    """Train LSTM model."""
    logger.info("Training LSTM...")
    
    dataset = GameSequenceDataset(games_df)
    if len(dataset) == 0:
        raise ValueError(f"Not enough games for sequence modeling (need > {SEQUENCE_LENGTH})")
    
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    sample_seq, _ = dataset[0]
    input_dim = sample_seq.shape[1]
    
    model = LSTMModel(input_dim=input_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Train
    model.train()
    for epoch in range(50):
        total_loss = 0
        for seq, targets in dataloader:
            optimizer.zero_grad()
            predictions = model(seq)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch + 1}/50, Loss: {total_loss / len(dataloader):.4f}")
    
    # Evaluate
    eval_size = max(1, len(dataset) // 5)
    eval_dataset = torch.utils.data.Subset(dataset, range(len(dataset) - eval_size, len(dataset)))
    eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=32, shuffle=False)
    
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for seq, targets in eval_loader:
            preds = model(seq)
            all_preds.append(preds.numpy())
            all_targets.append(targets.numpy())
    
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    metrics = {}
    for i, target in enumerate(TARGETS):
        mae = mean_absolute_error(all_targets[:, i], all_preds[:, i])
        r2 = r2_score(all_targets[:, i], all_preds[:, i])
        metrics[target] = {'mae': float(mae), 'r2': float(r2)}
    
    return {
        'model': model,
        'metrics': metrics,
        'train_games': len(dataset) - eval_size,
        'val_games': eval_size,
    }


def _build_remote_payload(args, games_df) -> Dict:
    """Build the RPC payload for the selected model type."""
    if args.model == 'rf':
        arrays = rf_arrays_from_games(games_df)
    else:
        arrays = sequence_arrays_from_games(games_df)
    return {'model_type': args.model, 'player': args.player, **arrays}


def _save_remote_result(out_dir: Path, result: Dict) -> None:
    """Write a dispatched training result (artifact + metrics) to disk."""
    model_path = out_dir / f"model{result['artifact_ext']}"
    with open(model_path, 'wb') as f:
        f.write(result['artifact'])

    metrics_path = out_dir / 'metrics.json'
    metrics_data = {
        'player': result['player'],
        'model_type': result['model_type'],
        'timestamp': result['timestamp'],
        'train_games': result['train_games'],
        'val_games': result['val_games'],
        'device': result.get('device'),
        'torch_version': result.get('torch_version'),
        'dispatched': True,
        'metrics': result['metrics'],
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)

    logger.info("✓ Remote training complete")
    logger.info(f"  Model: {model_path}")
    logger.info(f"  Metrics: {metrics_path}")
    logger.info(f"  Device: {result.get('device')}")


def main():
    parser = argparse.ArgumentParser(description="Train a single player with a single model")
    parser.add_argument('--player', help="Player slug (e.g., gordoa01)")
    parser.add_argument('--model', choices=['rf', 'transformer', 'lstm'],
                        help="Model type to train")
    parser.add_argument('--out', help="Output directory for artifacts")
    parser.add_argument('--remote', metavar='HOST:PORT',
                        help="Dispatch training to a remote RPC worker instead of training locally")
    parser.add_argument('--serve', action='store_true',
                        help="Run as a remote training RPC server (worker mode)")
    parser.add_argument('--bind', default='0.0.0.0:29500',
                        help="Bind address for --serve (default: %(default)s)")

    args = parser.parse_args()

    # Worker mode: serve training jobs over RPC. Data preparation happens on
    # the dispatcher, so the worker needs no database access.
    if args.serve:
        run_server(bind=args.bind)
        return

    if not (args.player and args.model and args.out):
        parser.error("--player, --model, and --out are required (unless --serve)")

    # Create output directory
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Training {args.model} model for {args.player}")
    logger.info(f"Output directory: {out_dir}")

    # Load data (always local — the remote worker receives prepared arrays)
    try:
        games_df = load_player_data(args.player)
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)

    # Remote dispatch mode
    if args.remote:
        logger.info(f"Dispatching to remote worker {args.remote}")
        try:
            payload = _build_remote_payload(args, games_df)
            result = dispatch_job(args.remote, payload)
        except Exception as e:
            logger.error(f"Remote training failed: {e}")
            sys.exit(1)
        _save_remote_result(out_dir, result)
        return

    # Local training mode
    try:
        if args.model == 'rf':
            result = train_random_forest(games_df)
        elif args.model == 'transformer':
            result = train_transformer(games_df)
        elif args.model == 'lstm':
            result = train_lstm(games_df)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)
    
    # Save artifacts
    timestamp = datetime.now().isoformat()
    
    if args.model == 'rf':
        model_path = out_dir / 'model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': result['model'],
                'scaler': result['scaler'],
                'feature_cols': result['feature_cols'],
            }, f)
    else:
        model_path = out_dir / 'model.pt'
        torch.save(result['model'].state_dict(), model_path)
    
    # Save metrics
    metrics_path = out_dir / 'metrics.json'
    metrics_data = {
        'player': args.player,
        'model_type': args.model,
        'timestamp': timestamp,
        'train_games': result['train_games'],
        'val_games': result['val_games'],
        'metrics': result['metrics'],
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)
    
    logger.info(f"✓ Training complete")
    logger.info(f"  Model: {model_path}")
    logger.info(f"  Metrics: {metrics_path}")


if __name__ == '__main__':
    main()