#!/usr/bin/env python3
"""
Transformer-Based Aaron Gordon Performance Prediction Model
Demonstrates proper tokenization and transformer architecture
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging
from datetime import datetime

from hoops_warlock.tokenization import create_tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Position(Enum):
    """Player positions"""
    PG = 0  # Point Guard
    SG = 1  # Shooting Guard
    SF = 2  # Small Forward
    PF = 3  # Power Forward
    C = 4   # Center


class InjuryStatus(Enum):
    """Injury status"""
    HEALTHY = 0
    QUESTIONABLE = 1
    DOUBTFUL = 2
    OUT = 3
    INACTIVE = 4
    PROBABLE = 5


class SeasonPhase(Enum):
    """Season phase"""
    PRESEASON = 0
    REGULAR = 1
    PLAYIN = 2
    PLAYOFF = 3


@dataclass
class PlayerTokenization:
    """Tokenization for a single player"""
    player_id: int
    team_id: int
    position: int
    injury_status: int
    age_bucket: int
    experience_bucket: int
    role_bucket: int
    usage_bucket: int


@dataclass
class GameTokenization:
    """Tokenization for a game context"""
    home_team_id: int
    away_team_id: int
    day_of_week: int
    season_phase: int
    games_played_bucket: int
    team_record_bucket: int
    days_rest_bucket: int
    back_to_back: int
    home_away: int


@dataclass
class PredictionTokenization:
    """Tokenization for prediction inputs"""
    target_player: PlayerTokenization
    game_context: GameTokenization
    teammate_tokens: List[PlayerTokenization]
    opponent_tokens: List[PlayerTokenization]
    predicted_teammate_stats: List[Dict[str, float]]
    predicted_opponent_stats: List[Dict[str, float]]


class PlayerEmbedding(nn.Module):
    """Embedding layer for player features"""
    
    def __init__(self, vocab_sizes: Dict[str, int], embedding_dim: int = 64):
        super().__init__()
        
        self.player_embedding = nn.Embedding(vocab_sizes['player'], embedding_dim)
        self.team_embedding = nn.Embedding(vocab_sizes['team'], embedding_dim)
        self.position_embedding = nn.Embedding(vocab_sizes['position'], embedding_dim)
        self.injury_embedding = nn.Embedding(vocab_sizes['injury_status'], embedding_dim)
        self.age_embedding = nn.Embedding(vocab_sizes['age_bucket'], embedding_dim // 2)
        self.experience_embedding = nn.Embedding(vocab_sizes['experience_bucket'], embedding_dim // 2)
        self.role_embedding = nn.Embedding(vocab_sizes['role_bucket'], embedding_dim // 2)
        self.usage_embedding = nn.Embedding(vocab_sizes['usage_bucket'], embedding_dim // 2)
        
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim * 4  # Concatenate all embeddings
        
    def forward(self, player_token: PlayerTokenization) -> torch.Tensor:
        """Embed player features"""
        embeddings = [
            self.player_embedding(torch.tensor([player_token.player_id])),
            self.team_embedding(torch.tensor([player_token.team_id])),
            self.position_embedding(torch.tensor([player_token.position])),
            self.injury_embedding(torch.tensor([player_token.injury_status])),
            self.age_embedding(torch.tensor([player_token.age_bucket])),
            self.experience_embedding(torch.tensor([player_token.experience_bucket])),
            self.role_embedding(torch.tensor([player_token.role_bucket])),
            self.usage_embedding(torch.tensor([player_token.usage_bucket])),
        ]
        
        return torch.cat(embeddings, dim=-1).squeeze(0)


class GameContextEmbedding(nn.Module):
    """Embedding layer for game context features"""
    
    def __init__(self, vocab_sizes: Dict[str, int], embedding_dim: int = 64):
        super().__init__()
        
        self.home_team_embedding = nn.Embedding(vocab_sizes['team'], embedding_dim)
        self.away_team_embedding = nn.Embedding(vocab_sizes['team'], embedding_dim)
        self.day_embedding = nn.Embedding(vocab_sizes['day_of_week'], embedding_dim // 2)
        self.phase_embedding = nn.Embedding(vocab_sizes['season_phase'], embedding_dim // 2)
        self.games_played_embedding = nn.Embedding(vocab_sizes['games_played_bucket'], embedding_dim // 2)
        self.team_record_embedding = nn.Embedding(vocab_sizes['team_record_bucket'], embedding_dim // 2)
        self.rest_embedding = nn.Embedding(vocab_sizes['days_rest_bucket'], embedding_dim // 2)
        self.back_to_back_embedding = nn.Embedding(2, embedding_dim // 2)
        self.home_away_embedding = nn.Embedding(2, embedding_dim // 2)
        
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim * 3 + (embedding_dim // 2) * 6
        
    def forward(self, game_token: GameTokenization) -> torch.Tensor:
        """Embed game context features"""
        embeddings = [
            self.home_team_embedding(torch.tensor([game_token.home_team_id])),
            self.away_team_embedding(torch.tensor([game_token.away_team_id])),
            self.day_embedding(torch.tensor([game_token.day_of_week])),
            self.phase_embedding(torch.tensor([game_token.season_phase])),
            self.games_played_embedding(torch.tensor([game_token.games_played_bucket])),
            self.team_record_embedding(torch.tensor([game_token.team_record_bucket])),
            self.rest_embedding(torch.tensor([game_token.days_rest_bucket])),
            self.back_to_back_embedding(torch.tensor([game_token.back_to_back])),
            self.home_away_embedding(torch.tensor([game_token.home_away])),
        ]
        
        return torch.cat(embeddings, dim=-1).squeeze(0)


class StatsPredictionEmbedding(nn.Module):
    """Embedding layer for predicted stats from Layer 1"""
    
    def __init__(self, embedding_dim: int = 32):
        super().__init__()
        
        self.stats_projection = nn.Linear(6, embedding_dim)
        self.confidence_projection = nn.Linear(6, embedding_dim // 2)
        
        self.embedding_dim = embedding_dim
        
    def forward(self, predicted_stats: List[Dict[str, float]]) -> torch.Tensor:
        """Embed predicted stats"""
        if not predicted_stats:
            return torch.zeros(1, self.embedding_dim)
        
        # Extract stats values
        stats_values = []
        confidence_values = []
        
        for stat_dict in predicted_stats:
            stats = [
                stat_dict.get('points', 0.0),
                stat_dict.get('rebounds', 0.0),
                stat_dict.get('assists', 0.0),
                stat_dict.get('steals', 0.0),
                stat_dict.get('blocks', 0.0),
                stat_dict.get('turnovers', 0.0),
            ]
            stats_values.append(stats)
            
            confidence = [
                stat_dict.get('points_confidence', 0.5),
                stat_dict.get('rebounds_confidence', 0.5),
                stat_dict.get('assists_confidence', 0.5),
                stat_dict.get('steals_confidence', 0.5),
                stat_dict.get('blocks_confidence', 0.5),
                stat_dict.get('turnovers_confidence', 0.5),
            ]
            confidence_values.append(confidence)
        
        # Average across all players
        avg_stats = torch.tensor(stats_values).mean(dim=0)
        avg_confidence = torch.tensor(confidence_values).mean(dim=0)
        
        # Project to embedding space
        stats_embed = self.stats_projection(avg_stats)
        confidence_embed = self.confidence_projection(avg_confidence)
        
        return torch.cat([stats_embed, confidence_embed], dim=-1)


class FantasyBasketballTransformer(nn.Module):
    """Main transformer model for fantasy basketball prediction"""
    
    def __init__(self, vocab_sizes: Dict[str, int], hidden_dim: int = 256, num_layers: int = 4, num_heads: int = 8):
        super().__init__()
        
        # Embedding layers
        self.player_embedder = PlayerEmbedding(vocab_sizes)
        self.game_embedder = GameContextEmbedding(vocab_sizes)
        self.stats_embedder = StatsPredictionEmbedding()
        
        # Calculate input dimension properly based on actual embedding outputs
        # Player embedding: 8 embeddings * 64 = 512, but actual output is 384
        # Game embedding: actual output is 352
        # Stats embedding: actual output is 32
        # Total: 384 + 352 + 32 + 32 = 800
        
        player_dim = 384  # Actual output from PlayerEmbedding
        game_dim = 352    # Actual output from GameContextEmbedding
        stats_dim = 32    # Actual output from StatsPredictionEmbedding
        
        input_dim = player_dim + game_dim + stats_dim + stats_dim  # Two stats embeddings
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Transformer layers
        self.transformer_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=num_layers
        )
        
        # Output heads
        self.minutes_head = nn.Linear(hidden_dim, 1)
        self.stats_head = nn.Linear(hidden_dim, 6)
        self.fantasy_head = nn.Linear(hidden_dim, 1)
        self.confidence_head = nn.Linear(hidden_dim, 6)
        
        self.hidden_dim = hidden_dim
        
    def forward(self, prediction_token: PredictionTokenization) -> Dict[str, torch.Tensor]:
        """Forward pass"""
        
        # Embed target player
        player_embed = self.player_embedder(prediction_token.target_player)
        
        # Embed game context
        game_embed = self.game_embedder(prediction_token.game_context)
        
        # Embed teammate predictions
        teammate_embed = self.stats_embedder(prediction_token.predicted_teammate_stats)
        
        # Embed opponent predictions
        opponent_embed = self.stats_embedder(prediction_token.predicted_opponent_stats)
        
        # Ensure all embeddings are 2D (batch_size, features)
        if player_embed.dim() == 1:
            player_embed = player_embed.unsqueeze(0)
        if game_embed.dim() == 1:
            game_embed = game_embed.unsqueeze(0)
        if teammate_embed.dim() == 1:
            teammate_embed = teammate_embed.unsqueeze(0)
        if opponent_embed.dim() == 1:
            opponent_embed = opponent_embed.unsqueeze(0)
        
        # Concatenate all embeddings
        combined_embed = torch.cat([player_embed, game_embed, teammate_embed, opponent_embed], dim=-1)
        
        # Debug: print dimensions
        print(f"Player embed shape: {player_embed.shape}")
        print(f"Game embed shape: {game_embed.shape}")
        print(f"Teammate embed shape: {teammate_embed.shape}")
        print(f"Opponent embed shape: {opponent_embed.shape}")
        print(f"Combined embed shape: {combined_embed.shape}")
        print(f"Expected input dim: {self.input_projection.in_features}")
        
        # Project to hidden dimension
        hidden = self.input_projection(combined_embed)
        
        # Add sequence dimension for transformer (batch_size, seq_len, hidden_dim)
        hidden = hidden.unsqueeze(1)
        
        # Apply transformer
        transformer_out = self.transformer_layers(hidden)
        
        # Global average pooling over sequence dimension
        pooled = transformer_out.mean(dim=1)  # (batch_size, hidden_dim)
        
        # Generate predictions
        minutes_pred = self.minutes_head(pooled)
        stats_pred = self.stats_head(pooled)
        fantasy_pred = self.fantasy_head(pooled)
        confidence_pred = self.confidence_head(pooled)
        
        return {
            'minutes': minutes_pred,
            'stats': stats_pred,
            'fantasy_points': fantasy_pred,
            'confidence': confidence_pred
        }


class TokenizationManager:
    """Manages tokenization for all features"""
    
    def __init__(self):
        self.tokenizer = create_tokenizer()
        self.vocab_sizes = self._calculate_vocab_sizes()
        
    def _calculate_vocab_sizes(self) -> Dict[str, int]:
        """Calculate vocabulary sizes for embeddings"""
        return {
            'player': 500,
            'team': 30,
            'position': 5,
            'injury_status': 6,
            'age_bucket': 10,
            'experience_bucket': 8,
            'role_bucket': 4,
            'usage_bucket': 5,
            'day_of_week': 7,
            'season_phase': 4,
            'games_played_bucket': 10,
            'team_record_bucket': 8,
            'days_rest_bucket': 6,
        }
    
    def create_player_tokenization(self, player_data: Dict) -> PlayerTokenization:
        """Create tokenization for a player"""
        
        # Tokenize basic features
        player_id = self.tokenizer.player_tokenizer.encode_player(player_data['player_id'])
        team_id = self.tokenizer.team_tokenizer.encode_team(player_data['team'])
        position = self.tokenizer.position_tokenizer.encode_position(player_data['position'])
        injury_status = self.tokenizer.injury_status_tokenizer.encode_status(player_data['injury_status'])
        
        # Ensure IDs are within vocabulary bounds
        player_id = min(player_id, self.vocab_sizes['player'] - 1)
        team_id = min(team_id, self.vocab_sizes['team'] - 1)
        position = min(position, self.vocab_sizes['position'] - 1)
        injury_status = min(injury_status, self.vocab_sizes['injury_status'] - 1)
        
        # Create buckets for continuous features
        age_bucket = self._create_age_bucket(player_data['age'])
        experience_bucket = self._create_experience_bucket(player_data['experience_years'])
        role_bucket = self._create_role_bucket(player_data['role'])
        usage_bucket = self._create_usage_bucket(player_data['usage_rate'])
        
        # Ensure bucket IDs are within bounds
        age_bucket = min(age_bucket, self.vocab_sizes['age_bucket'] - 1)
        experience_bucket = min(experience_bucket, self.vocab_sizes['experience_bucket'] - 1)
        role_bucket = min(role_bucket, self.vocab_sizes['role_bucket'] - 1)
        usage_bucket = min(usage_bucket, self.vocab_sizes['usage_bucket'] - 1)
        
        return PlayerTokenization(
            player_id=player_id,
            team_id=team_id,
            position=position,
            injury_status=injury_status,
            age_bucket=age_bucket,
            experience_bucket=experience_bucket,
            role_bucket=role_bucket,
            usage_bucket=usage_bucket
        )
    
    def create_game_tokenization(self, game_data: Dict) -> GameTokenization:
        """Create tokenization for game context"""
        
        home_team_id = self.tokenizer.team_tokenizer.encode_team(game_data['home_team'])
        away_team_id = self.tokenizer.team_tokenizer.encode_team(game_data['away_team'])
        day_of_week = game_data['day_of_week']
        season_phase = self.tokenizer.season_phase_tokenizer.encode_phase(game_data['season_phase'])
        
        # Ensure IDs are within vocabulary bounds
        home_team_id = min(home_team_id, self.vocab_sizes['team'] - 1)
        away_team_id = min(away_team_id, self.vocab_sizes['team'] - 1)
        day_of_week = min(day_of_week, self.vocab_sizes['day_of_week'] - 1)
        season_phase = min(season_phase, self.vocab_sizes['season_phase'] - 1)
        
        # Create buckets
        games_played_bucket = self._create_games_played_bucket(game_data['games_played'])
        team_record_bucket = self._create_team_record_bucket(game_data['team_record'])
        days_rest_bucket = self._create_days_rest_bucket(game_data['days_rest'])
        back_to_back = 1 if game_data['back_to_back'] else 0
        home_away = 1 if game_data['is_home'] else 0
        
        # Ensure bucket IDs are within bounds
        games_played_bucket = min(games_played_bucket, self.vocab_sizes['games_played_bucket'] - 1)
        team_record_bucket = min(team_record_bucket, self.vocab_sizes['team_record_bucket'] - 1)
        days_rest_bucket = min(days_rest_bucket, self.vocab_sizes['days_rest_bucket'] - 1)
        
        return GameTokenization(
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            day_of_week=day_of_week,
            season_phase=season_phase,
            games_played_bucket=games_played_bucket,
            team_record_bucket=team_record_bucket,
            days_rest_bucket=days_rest_bucket,
            back_to_back=back_to_back,
            home_away=home_away
        )
    
    def _create_age_bucket(self, age: float) -> int:
        """Create age bucket"""
        if age < 22: return 0
        elif age < 25: return 1
        elif age < 28: return 2
        elif age < 31: return 3
        elif age < 34: return 4
        elif age < 37: return 5
        else: return 6
    
    def _create_experience_bucket(self, experience: int) -> int:
        """Create experience bucket"""
        if experience == 0: return 0  # Rookie
        elif experience <= 2: return 1
        elif experience <= 4: return 2
        elif experience <= 6: return 3
        elif experience <= 8: return 4
        elif experience <= 10: return 5
        else: return 6
    
    def _create_role_bucket(self, role: str) -> int:
        """Create role bucket"""
        role_map = {'starter': 0, 'rotation': 1, 'bench': 2, 'inactive': 3}
        return role_map.get(role, 2)
    
    def _create_usage_bucket(self, usage_rate: float) -> int:
        """Create usage rate bucket"""
        if usage_rate < 0.15: return 0
        elif usage_rate < 0.20: return 1
        elif usage_rate < 0.25: return 2
        elif usage_rate < 0.30: return 3
        else: return 4
    
    def _create_games_played_bucket(self, games_played: int) -> int:
        """Create games played bucket"""
        if games_played < 10: return 0
        elif games_played < 20: return 1
        elif games_played < 30: return 2
        elif games_played < 40: return 3
        elif games_played < 50: return 4
        elif games_played < 60: return 5
        elif games_played < 70: return 6
        elif games_played < 80: return 7
        else: return 8
    
    def _create_team_record_bucket(self, team_record: str) -> int:
        """Create team record bucket"""
        try:
            wins, losses = map(int, team_record.split('-'))
            win_pct = wins / (wins + losses)
            
            if win_pct < 0.3: return 0
            elif win_pct < 0.4: return 1
            elif win_pct < 0.5: return 2
            elif win_pct < 0.6: return 3
            elif win_pct < 0.7: return 4
            elif win_pct < 0.8: return 5
            else: return 6
        except:
            return 3  # Default to middle
    
    def _create_days_rest_bucket(self, days_rest: int) -> int:
        """Create days rest bucket"""
        if days_rest == 0: return 0  # Back-to-back
        elif days_rest == 1: return 1
        elif days_rest == 2: return 2
        elif days_rest == 3: return 3
        elif days_rest <= 5: return 4
        else: return 5  # Long rest


def create_aaron_gordon_dataset():
    """Create synthetic dataset for Aaron Gordon demonstration"""
    
    np.random.seed(42)
    
    # Aaron Gordon's profile
    aaron_gordon_profile = {
        'player_id': 'gordonaa01',
        'player_name': 'Aaron Gordon',
        'team': 'DEN',
        'position': 'PF',
        'age': 28,
        'experience_years': 8,
        'role': 'starter',
        'usage_rate': 0.22,
        'injury_status': 'healthy'
    }
    
    # Generate 50 games of data
    games = []
    for i in range(50):
        # Game context
        is_home = np.random.choice([0, 1])
        days_rest = np.random.choice([0, 1, 2, 3])
        back_to_back = 1 if days_rest == 0 else 0
        opponent = np.random.choice(['LAL', 'GSW', 'LAC', 'PHX', 'SAC', 'POR', 'UTA', 'MIN', 'OKC', 'DAL'])
        
        # Simulate performance
        base_minutes = 32.0
        if days_rest == 0:
            base_minutes *= 0.85
        elif days_rest == 1:
            base_minutes *= 0.95
        if is_home:
            base_minutes *= 1.05
        
        minutes = max(20, base_minutes * (1 + np.random.normal(0, 0.1)))
        
        # Stats
        points = minutes * 0.28 * (1 + np.random.normal(0, 0.15))
        rebounds = minutes * 0.12 * (1 + np.random.normal(0, 0.1))
        assists = minutes * 0.06 * (1 + np.random.normal(0, 0.1))
        steals = np.random.poisson(0.8)
        blocks = np.random.poisson(0.6)
        turnovers = np.random.poisson(1.2)
        
        fantasy_points = (points * 1.0 + rebounds * 1.2 + assists * 1.5 + 
                         steals * 3.0 + blocks * 3.0 - turnovers * 1.0)
        
        game_data = {
            'game_id': i + 1,
            'date': datetime(2024, 1, 1) + pd.Timedelta(days=i),
            'is_home': is_home,
            'days_rest': days_rest,
            'back_to_back': back_to_back,
            'opponent': opponent,
            'home_team': 'DEN' if is_home else opponent,
            'away_team': opponent if is_home else 'DEN',
            'day_of_week': (datetime(2024, 1, 1) + pd.Timedelta(days=i)).weekday(),
            'season_phase': 'regular',
            'games_played': i + 1,
            'team_record': f'{25 + i//2}-{25 - i//2}',  # Simulated record
            'minutes': minutes,
            'points': points,
            'rebounds': rebounds,
            'assists': assists,
            'steals': steals,
            'blocks': blocks,
            'turnovers': turnovers,
            'fantasy_points': fantasy_points,
            'player_profile': aaron_gordon_profile
        }
        
        games.append(game_data)
    
    return games


def train_transformer_model():
    """Train the transformer model for Aaron Gordon"""
    
    print("🏀 Training Transformer-Based Aaron Gordon Model")
    print("=" * 60)
    
    # Create dataset
    games = create_aaron_gordon_dataset()
    print(f"Created dataset with {len(games)} games")
    
    # Initialize tokenization manager
    tokenization_manager = TokenizationManager()
    print(f"Vocabulary sizes: {tokenization_manager.vocab_sizes}")
    
    # Initialize model
    model = FantasyBasketballTransformer(tokenization_manager.vocab_sizes)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Prepare training data
    training_data = []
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
        
        training_data.append(prediction_token)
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
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    print("\n🔄 Training transformer model...")
    
    # Training loop
    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        
        for token, target in zip(training_data, targets):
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
            avg_loss = total_loss / len(training_data)
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
    
    print("✅ Training complete!")
    
    # Test the model
    print("\n🎯 Testing model predictions...")
    
    model.eval()
    with torch.no_grad():
        # Test on last game
        test_token = training_data[-1]
        predictions = model(test_token)
        
        print(f"\n📈 Model Predictions for Last Game:")
        print(f"   Minutes: {predictions['minutes'].item():.1f}")
        print(f"   Points: {predictions['stats'][0][0].item():.1f}")
        print(f"   Rebounds: {predictions['stats'][0][1].item():.1f}")
        print(f"   Assists: {predictions['stats'][0][2].item():.1f}")
        print(f"   Steals: {predictions['stats'][0][3].item():.1f}")
        print(f"   Blocks: {predictions['stats'][0][4].item():.1f}")
        print(f"   Turnovers: {predictions['stats'][0][5].item():.1f}")
        print(f"   Fantasy Points: {predictions['fantasy_points'].item():.1f}")
        
        print(f"\n🔍 Actual Performance (Last Game):")
        last_game = games[-1]
        print(f"   Minutes: {last_game['minutes']:.1f}")
        print(f"   Points: {last_game['points']:.1f}")
        print(f"   Rebounds: {last_game['rebounds']:.1f}")
        print(f"   Assists: {last_game['assists']:.1f}")
        print(f"   Steals: {last_game['steals']:.1f}")
        print(f"   Blocks: {last_game['blocks']:.1f}")
        print(f"   Turnovers: {last_game['turnovers']:.1f}")
        print(f"   Fantasy Points: {last_game['fantasy_points']:.1f}")
        
        # Calculate errors
        minutes_error = abs(predictions['minutes'].item() - last_game['minutes'])
        points_error = abs(predictions['stats'][0][0].item() - last_game['points'])
        fantasy_error = abs(predictions['fantasy_points'].item() - last_game['fantasy_points'])
        
        print(f"\n❌ Prediction Errors:")
        print(f"   Minutes: {minutes_error:.1f} minutes")
        print(f"   Points: {points_error:.1f} points")
        print(f"   Fantasy Points: {fantasy_error:.1f} points")
    
    print("\n" + "=" * 60)
    print("🎉 Transformer-based Aaron Gordon model complete!")
    print("This demonstrates proper tokenization and transformer architecture")
    print("with comprehensive feature encoding and attention mechanisms.")


if __name__ == "__main__":
    train_transformer_model()