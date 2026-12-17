#!/usr/bin/env python3
"""
Benchmark: Transformer vs Random Forest for player performance prediction.

Compares:
1. Random Forest with team aggregates (current production)
2. Transformer with temporal sequence modeling
3. LSTM for sequential game patterns

All models use the same data and evaluation protocol.
Uses shared feature engineering module to ensure consistency with production.
"""

import pickle
import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import math

from hoops_warlock.central_player_index import CentralPlayerIndex
from hoops_warlock.feature_engineering import engineer_features, get_feature_columns, TARGETS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
MODELS_DIR = Path('./trained_models')
METRICS_DIR = Path('./training_metrics')
AGGREGATES_DIR = Path('./precomputed_aggregates')
MODELS_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)
AGGREGATES_DIR.mkdir(exist_ok=True)

TARGETS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
MIN_GAMES = 50
TRAIN_SPLIT = 0.8
SEQUENCE_LENGTH = 10  # Use last 10 games as input sequence

ROSTER_PLAYERS = [
    'vanvlefr01', 'wigginsa01', 'reavesau01', 'tatumj01', 'wilzi01',
    'kumingaj', 'sabonis01', 'barnes01', 'brooksd', 'barrettR01',
    'morantja01', 'ingrambr01', 'deroznde01', 'gordoa01', 'brownj01',
    'banchero01'
]


class GameSequenceDataset(Dataset):
    """Dataset for sequential game modeling."""
    
    def __init__(self, games: pd.DataFrame, sequence_length: int = SEQUENCE_LENGTH):
        self.games = games.sort_values('date').reset_index(drop=True)
        self.sequence_length = sequence_length
        # Columns used per game in the sequence (must exist and be numeric)
        self.seq_feature_cols = [
            'points', 'reboundsTotal', 'assists', 'steals', 'blocks', 'turnovers', 'MP',
            'days_rest', 'is_home', 'back_to_back',
            'team_pts_avg', 'team_reb_avg', 'team_ast_avg',
        ]
        # Coerce all sequence columns to numeric once, up front
        for col in self.seq_feature_cols:
            self.games[col] = pd.to_numeric(self.games[col], errors='coerce')
        # Sanitize: any NaN in sequence columns -> 0 (games with missing box scores)
        self.games[self.seq_feature_cols] = self.games[self.seq_feature_cols].fillna(0.0)
        # Sanitize targets too
        self.games[TARGETS] = self.games[TARGETS].fillna(0.0)
        
    def __len__(self):
        return max(0, len(self.games) - self.sequence_length)
    
    def __getitem__(self, idx):
        # Input: sequence of games
        seq_games = self.games.iloc[idx:idx + self.sequence_length]
        
        # Features: numeric matrix (seq_len, n_features), NaN-free by construction
        features = seq_games[self.seq_feature_cols].values.astype(np.float32)
        
        # Target: next game stats
        target_game = self.games.iloc[idx + self.sequence_length]
        targets = target_game[TARGETS].values.astype(np.float32)
        
        # Return as 2D tensor: (sequence_length, features_per_game)
        # The model will handle batching
        return torch.FloatTensor(features), torch.FloatTensor(targets)
    
class TransformerModel(nn.Module):
    """Transformer for sequential game prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2, 
                 num_heads: int = 4, num_targets: int = len(TARGETS)):
        super().__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output heads
        self.stats_head = nn.Linear(hidden_dim, num_targets)
        
        self.hidden_dim = hidden_dim
        
    def forward(self, x):
        # x: (batch, seq_len, features)
        # Input shape should be (batch_size, sequence_length, num_features)
        batch_size, seq_len, num_features = x.shape
        
        # Project input: (batch, seq_len, features) -> (batch, seq_len, hidden_dim)
        h = self.input_projection(x)
        
        # Add positional encoding
        # Create position indices: (seq_len,)
        position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)  # (seq_len, 1)
        
        # Create division term for sinusoidal encoding
        div_term = torch.exp(torch.arange(0, self.hidden_dim, 2, dtype=torch.float32) * 
                           -(math.log(10000.0) / self.hidden_dim))
        
        # Apply sinusoidal encoding: (seq_len, hidden_dim)
        pos_encoding = torch.zeros(seq_len, self.hidden_dim)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        
        # Add to hidden state: (batch, seq_len, hidden_dim)
        h = h + pos_encoding.unsqueeze(0)
        
        # Transformer
        transformer_out = self.transformer(h)
        
        # Global average pooling
        pooled = transformer_out.mean(dim=1)
        
        # Predict stats
        stats_pred = self.stats_head(pooled)
        
        return stats_pred


class LSTMModel(nn.Module):
    """LSTM for sequential game prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2,
                 num_targets: int = len(TARGETS)):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        self.stats_head = nn.Linear(hidden_dim, num_targets)
        
    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)
        
        # Use last hidden state
        last_output = lstm_out[:, -1, :]
        
        stats_pred = self.stats_head(last_output)
        
        return stats_pred


class BenchmarkTrainer:
    """Benchmark different model architectures."""
    
    def __init__(self):
        self.central_index = CentralPlayerIndex()
        self.full_dataset = None
        self.team_aggregates = None
        self.player_recent = None
        self.results = {}
        
    def load_full_dataset(self):
        """Load the full Kaggle dataset once."""
        logger.info("Loading full Kaggle dataset...")
        
        if self.full_dataset is None:
            cache_file = AGGREGATES_DIR / 'full_dataset_cache.pkl'
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    self.full_dataset = pickle.load(f)
                logger.info(f"Loaded cached dataset: {len(self.full_dataset)} rows")
            else:
                # Load from Kaggle using load_kaggle_data_in_memory
                logger.info("Loading from Kaggle...")
                self.full_dataset = self.central_index.load_kaggle_data_in_memory('games.csv')
                with open(cache_file, 'wb') as f:
                    pickle.dump(self.full_dataset, f)
                logger.info(f"Loaded and cached dataset: {len(self.full_dataset)} rows")
        
        return self.full_dataset
    
    def load_aggregates(self):
        """Load pre-computed aggregates."""
        logger.info("Loading pre-computed aggregates...")
        
        try:
            with open(AGGREGATES_DIR / 'team_aggregates.pkl', 'rb') as f:
                self.team_aggregates = pickle.load(f)['team_aggregates']
            
            with open(AGGREGATES_DIR / 'player_recent.pkl', 'rb') as f:
                self.player_recent = pickle.load(f)['player_recent']
            
            logger.info(f"Loaded team aggregates: {len(self.team_aggregates)} rows")
            logger.info(f"Loaded player recent stats: {len(self.player_recent)} rows")
            
        except FileNotFoundError:
            logger.warning("Pre-computed aggregates not found. Using None for aggregates.")
            self.team_aggregates = None
            self.player_recent = None
    
    def load_player_games(self, player_slug: str) -> pd.DataFrame:
        """Load games for a specific player."""
        logger.info(f"Loading games for {player_slug}...")
        
        # Use CentralPlayerIndex to load player games
        games = self.central_index.load_player_games(player_slug)
        
        if games.empty:
            logger.warning(f"No games found for {player_slug}")
            return pd.DataFrame()
        
        logger.info(f"Loaded {len(games)} games for {player_slug}")
        
        return games
    
    def prepare_player_data(self, player_slug: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare train/val data for a player using shared feature engineering."""
        logger.info(f"Preparing data for {player_slug}...")
        
        # Load player games
        games = self.load_player_games(player_slug)
        
        if games.empty or len(games) < MIN_GAMES:
            logger.warning(f"Skipping {player_slug}: only {len(games)} games")
            return None, None
        
        # Sort by date
        games = games.sort_values('gameDate').reset_index(drop=True)
        
        # Use shared feature engineering module
        games = engineer_features(
            games,
            team_aggregates=self.team_aggregates,
            player_recent=self.player_recent,
            full_dataset=self.full_dataset
        )
        
        # Train/val split
        split_idx = int(len(games) * TRAIN_SPLIT)
        train_games = games.iloc[:split_idx].copy()
        val_games = games.iloc[split_idx:].copy()
        
        logger.info(f"{player_slug}: {len(train_games)} train, {len(val_games)} val games")
        
        return train_games, val_games
    
    def train_random_forest(self, train_games: pd.DataFrame, val_games: pd.DataFrame,
                          player_slug: str) -> Dict:
        """Train Random Forest using shared feature engineering."""
        logger.info(f"Training Random Forest for {player_slug}...")
        
        # Use shared feature engineering - features are already engineered
        # Just extract the feature columns and targets
        feature_cols = get_feature_columns(train_games)
        
        X_train = train_games[feature_cols].values
        y_train = train_games[TARGETS].values
        X_val = val_games[feature_cols].values
        y_val = val_games[TARGETS].values
        
        if len(X_train) == 0 or len(X_val) == 0:
            logger.warning(f"Not enough data for {player_slug}")
            return {}
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Train model
        start_time = time.time()
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - start_time
        
        # Predict
        y_pred = model.predict(X_val_scaled)
        
        # Metrics
        metrics = {
            'model_type': 'random_forest',
            'player': player_slug,
            'train_time': train_time,
            'num_features': X_train.shape[1],
            'num_train_samples': len(X_train),
            'num_val_samples': len(X_val),
        }
        
        # Per-target metrics
        for i, target in enumerate(TARGETS):
            metrics[f'{target}_r2'] = r2_score(y_val[:, i], y_pred[:, i])
            metrics[f'{target}_mae'] = mean_absolute_error(y_val[:, i], y_pred[:, i])
        
        # Average metrics
        metrics['avg_r2'] = np.mean([metrics[f'{t}_r2'] for t in TARGETS])
        metrics['avg_mae'] = np.mean([metrics[f'{t}_mae'] for t in TARGETS])
        
        logger.info(f"{player_slug} RF: avg R² {metrics['avg_r2']:.3f}, avg MAE {metrics['avg_mae']:.3f}")
        
        return metrics
    
    def train_transformer(self, train_games: pd.DataFrame, val_games: pd.DataFrame,
                        player_slug: str) -> Dict:
        """Train Transformer model with tuned hyperparameters."""
        logger.info(f"Training Transformer for {player_slug}...")
        
        # Combine train and val for sequence dataset
        all_games = pd.concat([train_games, val_games], ignore_index=True)
        
        # Create dataset
        dataset = GameSequenceDataset(all_games)
        
        if len(dataset) == 0:
            logger.warning(f"Not enough sequences for {player_slug}")
            return {}
        
        # Split into train/val sequences
        split_idx = int(len(dataset) * TRAIN_SPLIT)
        train_indices = list(range(split_idx))
        val_indices = list(range(split_idx, len(dataset)))
        
        logger.info(f"Transformer training: {len(train_indices)} train, {len(val_indices)} val sequences")
        
        # Create data loaders
        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        val_dataset = torch.utils.data.Subset(dataset, val_indices)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  # Smaller batch for stability
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        # Get input dimension from first batch
        sample_input, _ = dataset[0]
        # sample_input shape: (seq_len, features_per_game) = (10, 13)
        # After batching: (batch, seq_len, features) = (batch, 10, 13)
        seq_len, features_per_game = sample_input.shape
        input_dim = features_per_game  # This is what input_projection expects
        
        # Normalize features using StandardScaler
        # Collect all features from training set for normalization
        all_features = []
        for idx in train_indices:
            feat, _ = dataset[idx]
            # Flatten each sample: (seq_len, features_per_game) -> (seq_len * features_per_game,)
            all_features.append(feat.numpy().flatten())
        
        all_features = np.vstack(all_features)  # (num_samples, seq_len * features_per_game)
        feature_scaler = StandardScaler()
        feature_scaler.fit(all_features)
        
        # Check for NaNs after scaling
        scaled_features = feature_scaler.transform(all_features)
        nan_count = np.isnan(scaled_features).sum()
        if nan_count > 0:
            logger.warning(f"Transformer: {nan_count} NaNs after scaling, applying nan_to_num")
            scaled_features = np.nan_to_num(scaled_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Initialize model with tuned hyperparameters
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = TransformerModel(input_dim=input_dim).to(device)
        
        # Tuned hyperparameters for stability
        learning_rate = 0.0003  # Higher LR for faster convergence
        num_epochs = 300  # More epochs for better convergence
        weight_decay = 0.0001  # L2 regularization
        
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        criterion = nn.MSELoss()
        
        # Train with comprehensive logging
        start_time = time.time()
        model.train()
        best_val_loss = float('inf')
        patience = 30  # Early stopping patience (more lenient)
        patience_counter = 0
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                # Normalize features on-the-fly
                # Reshape to (batch, seq_len * features) for scaling
                batch_size, seq_len, num_features = batch_x.shape
                batch_x_flat = batch_x.reshape(batch_size, -1)
                batch_x_flat = feature_scaler.transform(batch_x_flat)
                # NaN guard: scaler can emit NaN if a column had zero variance
                batch_x_flat = np.nan_to_num(batch_x_flat, nan=0.0, posinf=0.0, neginf=0.0)
                batch_x = torch.FloatTensor(batch_x_flat).reshape(batch_size, seq_len, num_features).to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                # Gradient clipping for transformer stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / num_batches
            
            # Evaluate every 10 epochs
            if epoch % 10 == 0:
                model.eval()
                val_loss = 0.0
                num_val_batches = 0
                
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x = batch_x.to(device)
                        
                        # Normalize features
                        batch_size, seq_len, num_features = batch_x.shape
                        batch_x_flat = batch_x.reshape(batch_size, -1)
                        batch_x_flat = feature_scaler.transform(batch_x_flat)
                        batch_x_flat = np.nan_to_num(batch_x_flat, nan=0.0, posinf=0.0, neginf=0.0)
                        batch_x = torch.FloatTensor(batch_x_flat).reshape(batch_size, seq_len, num_features).to(device)
                        
                        outputs = model(batch_x)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                        num_val_batches += 1
                
                avg_val_loss = val_loss / num_val_batches
                logger.info(f"Transformer epoch {epoch}: train_loss={avg_epoch_loss:.4f}, val_loss={avg_val_loss:.4f}")
                
                # Early stopping check
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Transformer early stopping at epoch {epoch}")
                        break
                
                model.train()
        
        train_time = time.time() - start_time
        
        # Evaluate
        model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                
                # Normalize features
                batch_size, seq_len, num_features = batch_x.shape
                batch_x_flat = batch_x.reshape(batch_size, -1)
                batch_x_flat = feature_scaler.transform(batch_x_flat)
                batch_x_flat = np.nan_to_num(batch_x_flat, nan=0.0, posinf=0.0, neginf=0.0)
                batch_x = torch.FloatTensor(batch_x_flat).reshape(batch_size, seq_len, num_features).to(device)
                
                outputs = model(batch_x)
                predictions.append(outputs.cpu().numpy())
                targets.append(batch_y.cpu().numpy())
        
        y_pred = np.vstack(predictions)
        y_val = np.vstack(targets)
        
        # Metrics
        metrics = {
            'model_type': 'transformer',
            'player': player_slug,
            'train_time': train_time,
            'num_features': input_dim,
            'num_train_samples': len(train_dataset),
            'num_val_samples': len(val_dataset),
            'best_val_loss': best_val_loss,
            'final_epoch': epoch,
        }
        
        # Per-target metrics
        for i, target in enumerate(TARGETS):
            metrics[f'{target}_r2'] = r2_score(y_val[:, i], y_pred[:, i])
            metrics[f'{target}_mae'] = mean_absolute_error(y_val[:, i], y_pred[:, i])
        
        # Average metrics
        metrics['avg_r2'] = np.mean([metrics[f'{t}_r2'] for t in TARGETS])
        metrics['avg_mae'] = np.mean([metrics[f'{t}_mae'] for t in TARGETS])
        
        logger.info(f"{player_slug} Transformer: avg R² {metrics['avg_r2']:.3f}, avg MAE {metrics['avg_mae']:.3f}")
        
        return metrics
    
    def train_lstm(self, train_games: pd.DataFrame, val_games: pd.DataFrame,
                   player_slug: str) -> Dict:
        """Train LSTM model with tuned hyperparameters."""
        logger.info(f"Training LSTM for {player_slug}...")
        
        # Combine train and val for sequence dataset
        all_games = pd.concat([train_games, val_games], ignore_index=True)
        
        # Create dataset
        dataset = GameSequenceDataset(all_games)
        
        if len(dataset) == 0:
            logger.warning(f"Not enough sequences for {player_slug}")
            return {}
        
        # Split into train/val sequences
        split_idx = int(len(dataset) * TRAIN_SPLIT)
        train_indices = list(range(split_idx))
        val_indices = list(range(split_idx, len(dataset)))
        
        logger.info(f"LSTM training: {len(train_indices)} train, {len(val_indices)} val sequences")
        
        # Create data loaders
        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        val_dataset = torch.utils.data.Subset(dataset, val_indices)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  # Smaller batch for stability
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        # Get input dimension from first batch
        sample_input, _ = dataset[0]
        # sample_input shape: (seq_len, features_per_game) = (10, 13)
        # After batching: (batch, seq_len, features) = (batch, 10, 13)
        seq_len, features_per_game = sample_input.shape
        input_dim = features_per_game  # This is what LSTM expects
        
        # Normalize features using StandardScaler
        # Collect all features from training set for normalization
        all_features = []
        for idx in train_indices:
            feat, _ = dataset[idx]
            # Flatten each sample: (seq_len, features_per_game) -> (seq_len * features_per_game,)
            all_features.append(feat.numpy().flatten())
        
        all_features = np.vstack(all_features)  # (num_samples, seq_len * features_per_game)
        feature_scaler = StandardScaler()
        feature_scaler.fit(all_features)
        
        # Check for NaNs after scaling
        scaled_features = feature_scaler.transform(all_features)
        nan_count = np.isnan(scaled_features).sum()
        if nan_count > 0:
            logger.warning(f"LSTM: {nan_count} NaNs after scaling, applying nan_to_num")
            scaled_features = np.nan_to_num(scaled_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Initialize model with tuned hyperparameters
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LSTMModel(input_dim=input_dim).to(device)
        
        # Tuned hyperparameters for stability
        learning_rate = 0.0003  # Higher LR for faster convergence
        num_epochs = 300  # More epochs for better convergence
        weight_decay = 0.0001  # L2 regularization
        
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        criterion = nn.MSELoss()
        
        # Train with comprehensive logging
        start_time = time.time()
        model.train()
        best_val_loss = float('inf')
        patience = 30  # Early stopping patience (more lenient)
        patience_counter = 0
        final_epoch = 0
        
        for epoch in range(num_epochs):
            final_epoch = epoch
            epoch_loss = 0.0
            num_batches = 0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                # Normalize features on-the-fly
                # Reshape to (batch, seq_len * features) for scaling
                batch_size, seq_len, num_features = batch_x.shape
                batch_x_flat = batch_x.reshape(batch_size, -1)
                batch_x_flat = feature_scaler.transform(batch_x_flat)
                # NaN guard: scaler can emit NaN if a column had zero variance
                batch_x_flat = np.nan_to_num(batch_x_flat, nan=0.0, posinf=0.0, neginf=0.0)
                batch_x = torch.FloatTensor(batch_x_flat).reshape(batch_size, seq_len, num_features).to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                # Gradient clipping for LSTM stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / num_batches
            
            # Evaluate every 10 epochs
            if epoch % 10 == 0:
                model.eval()
                val_loss = 0.0
                num_val_batches = 0
                
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x = batch_x.to(device)
                        
                        # Normalize features
                        batch_size, seq_len, num_features = batch_x.shape
                        batch_x_flat = batch_x.reshape(batch_size, -1)
                        batch_x_flat = feature_scaler.transform(batch_x_flat)
                        batch_x_flat = np.nan_to_num(batch_x_flat, nan=0.0, posinf=0.0, neginf=0.0)
                        batch_x = torch.FloatTensor(batch_x_flat).reshape(batch_size, seq_len, num_features).to(device)
                        
                        outputs = model(batch_x)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                        num_val_batches += 1
                
                avg_val_loss = val_loss / num_val_batches
                logger.info(f"LSTM epoch {epoch}: train_loss={avg_epoch_loss:.4f}, val_loss={avg_val_loss:.4f}")
                
                # Early stopping check
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"LSTM early stopping at epoch {epoch}")
                        break
                
                model.train()
        
        train_time = time.time() - start_time
        
        # Evaluate
        model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                
                # Normalize features
                batch_size, seq_len, num_features = batch_x.shape
                batch_x_flat = batch_x.reshape(batch_size, -1)
                batch_x_flat = feature_scaler.transform(batch_x_flat)
                batch_x_flat = np.nan_to_num(batch_x_flat, nan=0.0, posinf=0.0, neginf=0.0)
                batch_x = torch.FloatTensor(batch_x_flat).reshape(batch_size, seq_len, num_features).to(device)
                
                outputs = model(batch_x)
                predictions.append(outputs.cpu().numpy())
                targets.append(batch_y.cpu().numpy())
        
        y_pred = np.vstack(predictions)
        y_val = np.vstack(targets)
        
        # Metrics
        metrics = {
            'model_type': 'lstm',
            'player': player_slug,
            'train_time': train_time,
            'num_features': input_dim,
            'num_train_samples': len(train_dataset),
            'num_val_samples': len(val_dataset),
            'best_val_loss': best_val_loss,
            'final_epoch': final_epoch,
        }
        
        # Per-target metrics
        for i, target in enumerate(TARGETS):
            metrics[f'{target}_r2'] = r2_score(y_val[:, i], y_pred[:, i])
            metrics[f'{target}_mae'] = mean_absolute_error(y_val[:, i], y_pred[:, i])
        
        # Average metrics
        metrics['avg_r2'] = np.mean([metrics[f'{t}_r2'] for t in TARGETS])
        metrics['avg_mae'] = np.mean([metrics[f'{t}_mae'] for t in TARGETS])
        
        logger.info(f"{player_slug} LSTM: avg R² {metrics['avg_r2']:.3f}, avg MAE {metrics['avg_mae']:.3f}")
        
        return metrics
    
    def benchmark_player(self, player_slug: str):
        """Benchmark all models for a single player."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmarking {player_slug}")
        logger.info(f"{'='*60}")
        
        # Prepare data
        train_games, val_games = self.prepare_player_data(player_slug)
        
        if train_games is None:
            return
        
        results = {}
        
        # Train Random Forest
        rf_metrics = self.train_random_forest(train_games, val_games, player_slug)
        if rf_metrics:
            results['random_forest'] = rf_metrics
        
        # Train Transformer
        transformer_metrics = self.train_transformer(train_games, val_games, player_slug)
        if transformer_metrics:
            results['transformer'] = transformer_metrics
        
        # Train LSTM
        lstm_metrics = self.train_lstm(train_games, val_games, player_slug)
        if lstm_metrics:
            results['lstm'] = lstm_metrics
        
        self.results[player_slug] = results
        
        # Save individual player results
        results_file = METRICS_DIR / f'benchmark_{player_slug}.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    def run_benchmark(self):
        """Run benchmark for all roster players."""
        logger.info("Loading full dataset...")
        self.load_full_dataset()
        
        logger.info("Loading pre-computed aggregates...")
        self.load_aggregates()
        
        logger.info(f"\nStarting benchmark for {len(ROSTER_PLAYERS)} players...")
        
        for i, player_slug in enumerate(ROSTER_PLAYERS, 1):
            logger.info(f"\n[{i}/{len(ROSTER_PLAYERS)}] Processing {player_slug}")
            try:
                self.benchmark_player(player_slug)
            except Exception as e:
                logger.error(f"Error benchmarking {player_slug}: {e}")
                continue
        
        # Aggregate results
        self.aggregate_results()
    
    def aggregate_results(self):
        """Aggregate results across all players."""
        logger.info("\n" + "="*60)
        logger.info("AGGREGATED RESULTS")
        logger.info("="*60)
        
        if not self.results:
            logger.warning("No results to aggregate")
            return
        
        # Collect metrics by model type
        model_metrics = {}
        
        for player, results in self.results.items():
            for model_type, metrics in results.items():
                if model_type not in model_metrics:
                    model_metrics[model_type] = []
                model_metrics[model_type].append(metrics)
        
        # Print summary
        summary = {}
        
        for model_type, metrics_list in model_metrics.items():
            avg_r2 = np.mean([m['avg_r2'] for m in metrics_list])
            avg_mae = np.mean([m['avg_mae'] for m in metrics_list])
            avg_train_time = np.mean([m['train_time'] for m in metrics_list])
            
            summary[model_type] = {
                'avg_r2': avg_r2,
                'avg_mae': avg_mae,
                'avg_train_time': avg_train_time,
                'num_players': len(metrics_list),
            }
            
            logger.info(f"\n{model_type.upper()}:")
            logger.info(f"  Average R²: {avg_r2:.3f}")
            logger.info(f"  Average MAE: {avg_mae:.3f}")
            logger.info(f"  Average train time: {avg_train_time:.2f}s")
            logger.info(f"  Players trained: {len(metrics_list)}")
        
        # Save summary
        summary_file = METRICS_DIR / 'benchmark_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"\nSummary saved to {summary_file}")
        
        # Save full results
        results_file = METRICS_DIR / 'benchmark_full_results.json'
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"Full results saved to {results_file}")


def main():
    """Main entry point."""
    trainer = BenchmarkTrainer()
    trainer.run_benchmark()


if __name__ == '__main__':
    main()