"""
Transformer-based Fantasy Basketball Prediction Model
Proper tokenization for players, teams, and contextual features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

from .tokenization import FeatureTokenizer, create_tokenizer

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


class PerformanceTrend(Enum):
    """Performance trend"""
    DECLINING = 0
    STABLE = 1
    IMPROVING = 2


@dataclass
class PlayerTokenization:
    """Tokenization for a single player"""
    player_id: int
    team_id: int
    position: int
    injury_status: int
    age_bucket: int
    experience_bucket: int
    role_bucket: int  # starter, rotation, bench
    usage_bucket: int  # low, medium, high usage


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
    predicted_teammate_stats: List[Dict[str, float]]  # From Layer 1
    predicted_opponent_stats: List[Dict[str, float]]  # From Layer 1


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
            self.player_embedding(player_token.player_id),
            self.team_embedding(player_token.team_id),
            self.position_embedding(player_token.position),
            self.injury_embedding(player_token.injury_status),
            self.age_embedding(player_token.age_bucket),
            self.experience_embedding(player_token.experience_bucket),
            self.role_embedding(player_token.role_bucket),
            self.usage_embedding(player_token.usage_bucket),
        ]
        
        return torch.cat(embeddings, dim=-1)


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
        self.back_to_back_embedding = nn.Embedding(2, embedding_dim // 2)  # 0 or 1
        self.home_away_embedding = nn.Embedding(2, embedding_dim // 2)  # 0 or 1
        
        self.embedding_dim = embedding_dim
        self.output_dim = embedding_dim * 3 + (embedding_dim // 2) * 6
        
    def forward(self, game_token: GameTokenization) -> torch.Tensor:
        """Embed game context features"""
        embeddings = [
            self.home_team_embedding(game_token.home_team_id),
            self.away_team_embedding(game_token.away_team_id),
            self.day_embedding(game_token.day_of_week),
            self.phase_embedding(game_token.season_phase),
            self.games_played_embedding(game_token.games_played_bucket),
            self.team_record_embedding(game_token.team_record_bucket),
            self.rest_embedding(game_token.days_rest_bucket),
            self.back_to_back_embedding(game_token.back_to_back),
            self.home_away_embedding(game_token.home_away),
        ]
        
        return torch.cat(embeddings, dim=-1)


class StatsPredictionEmbedding(nn.Module):
    """Embedding layer for predicted stats from Layer 1"""
    
    def __init__(self, embedding_dim: int = 32):
        super().__init__()
        
        self.stats_projection = nn.Linear(6, embedding_dim)  # points, rebounds, assists, steals, blocks, turnovers
        self.confidence_projection = nn.Linear(6, embedding_dim // 2)  # confidence scores
        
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
        
        # Calculate input dimension
        input_dim = (self.player_embedder.output_dim + 
                    self.game_embedder.output_dim + 
                    self.stats_embedder.embedding_dim)
        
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
        self.stats_head = nn.Linear(hidden_dim, 6)  # points, rebounds, assists, steals, blocks, turnovers
        self.fantasy_head = nn.Linear(hidden_dim, 1)
        self.confidence_head = nn.Linear(hidden_dim, 6)  # confidence for each stat
        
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
        
        # Concatenate all embeddings
        combined_embed = torch.cat([player_embed, game_embed, teammate_embed, opponent_embed], dim=-1)
        
        # Project to hidden dimension
        hidden = self.input_projection(combined_embed)
        hidden = hidden.unsqueeze(1)  # Add sequence dimension for transformer
        
        # Apply transformer
        transformer_out = self.transformer_layers(hidden)
        
        # Global average pooling
        pooled = transformer_out.mean(dim=1)
        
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
            'player': 500,  # Max players
            'team': 30,     # NBA teams
            'position': 5,  # PG, SG, SF, PF, C
            'injury_status': 6,  # healthy, questionable, etc.
            'age_bucket': 10,    # age ranges
            'experience_bucket': 8,  # experience ranges
            'role_bucket': 4,    # starter, rotation, bench, inactive
            'usage_bucket': 5,   # usage rate ranges
            'day_of_week': 7,    # days of week
            'season_phase': 4,   # preseason, regular, playin, playoff
            'games_played_bucket': 10,  # games played ranges
            'team_record_bucket': 8,    # win percentage ranges
            'days_rest_bucket': 6,      # rest day ranges
        }
    
    def create_player_tokenization(self, player_data: Dict) -> PlayerTokenization:
        """Create tokenization for a player"""
        
        # Tokenize basic features
        player_id = self.tokenizer.player_tokenizer.encode_player(player_data['player_id'])
        team_id = self.tokenizer.team_tokenizer.encode_team(player_data['team'])
        position = self.tokenizer.position_tokenizer.encode_position(player_data['position'])
        injury_status = self.tokenizer.injury_status_tokenizer.encode_status(player_data['injury_status'])
        
        # Create buckets for continuous features
        age_bucket = self._create_age_bucket(player_data['age'])
        experience_bucket = self._create_experience_bucket(player_data['experience_years'])
        role_bucket = self._create_role_bucket(player_data['role'])
        usage_bucket = self._create_usage_bucket(player_data['usage_rate'])
        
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
        
        # Create buckets
        games_played_bucket = self._create_games_played_bucket(game_data['games_played'])
        team_record_bucket = self._create_team_record_bucket(game_data['team_record'])
        days_rest_bucket = self._create_days_rest_bucket(game_data['days_rest'])
        back_to_back = 1 if game_data['back_to_back'] else 0
        home_away = 1 if game_data['is_home'] else 0
        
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
        # Parse "W-L" format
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


class FantasyBasketballModel:
    """Main model class that handles training and inference"""
    
    def __init__(self, vocab_sizes: Dict[str, int]):
        self.tokenization_manager = TokenizationManager()
        self.model = FantasyBasketballTransformer(vocab_sizes)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
        
    def prepare_training_data(self, game_data: List[Dict]) -> Tuple[List[PredictionTokenization], List[Dict]]:
        """Prepare training data with proper tokenization"""
        
        tokenized_inputs = []
        targets = []
        
        for game in game_data:
            # Create game tokenization
            game_token = self.tokenization_manager.create_game_tokenization(game)
            
            # Create player tokenizations
            player_tokens = []
            for player in game['players']:
                player_token = self.tokenization_manager.create_player_tokenization(player)
                player_tokens.append(player_token)
            
            # Create prediction tokenization for each player
            for i, target_player in enumerate(game['players']):
                # Get teammates and opponents
                teammate_tokens = [pt for j, pt in enumerate(player_tokens) if j != i and pt.team_id == target_player['team_id']]
                opponent_tokens = [pt for pt in player_tokens if pt.team_id != target_player['team_id']]
                
                # Get predicted stats from Layer 1 (would come from game outcome model)
                predicted_teammate_stats = self._get_predicted_stats(teammate_tokens, game)
                predicted_opponent_stats = self._get_predicted_stats(opponent_tokens, game)
                
                prediction_token = PredictionTokenization(
                    target_player=self.tokenization_manager.create_player_tokenization(target_player),
                    game_context=game_token,
                    teammate_tokens=teammate_tokens,
                    opponent_tokens=opponent_tokens,
                    predicted_teammate_stats=predicted_teammate_stats,
                    predicted_opponent_stats=predicted_opponent_stats
                )
                
                tokenized_inputs.append(prediction_token)
                targets.append(target_player['actual_stats'])
        
        return tokenized_inputs, targets
    
    def _get_predicted_stats(self, player_tokens: List[PlayerTokenization], game: Dict) -> List[Dict[str, float]]:
        """Get predicted stats for players (would come from Layer 1 model)"""
        # This is a placeholder - in reality, this would call the Layer 1 model
        predicted_stats = []
        for token in player_tokens:
            # Mock predictions
            predicted_stats.append({
                'points': np.random.uniform(5, 25),
                'rebounds': np.random.uniform(2, 12),
                'assists': np.random.uniform(1, 8),
                'steals': np.random.uniform(0, 3),
                'blocks': np.random.uniform(0, 3),
                'turnovers': np.random.uniform(0, 4),
                'points_confidence': np.random.uniform(0.5, 0.9),
                'rebounds_confidence': np.random.uniform(0.5, 0.9),
                'assists_confidence': np.random.uniform(0.5, 0.9),
                'steals_confidence': np.random.uniform(0.5, 0.9),
                'blocks_confidence': np.random.uniform(0.5, 0.9),
                'turnovers_confidence': np.random.uniform(0.5, 0.9),
            })
        return predicted_stats
    
    def train_epoch(self, tokenized_inputs: List[PredictionTokenization], targets: List[Dict]) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for token, target in zip(tokenized_inputs, targets):
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(token)
            
            # Calculate loss
            minutes_loss = self.criterion(predictions['minutes'], torch.tensor([[target['minutes']]]))
            stats_loss = self.criterion(predictions['stats'], torch.tensor([[
                target['points'], target['rebounds'], target['assists'],
                target['steals'], target['blocks'], target['turnovers']
            ]]))
            fantasy_loss = self.criterion(predictions['fantasy_points'], torch.tensor([[target['fantasy_points']]]))
            
            # Combined loss
            loss = minutes_loss + stats_loss + fantasy_loss
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(tokenized_inputs)
    
    def predict(self, prediction_token: PredictionTokenization) -> Dict[str, float]:
        """Make prediction"""
        self.model.eval()
        
        with torch.no_grad():
            predictions = self.model(prediction_token)
            
            return {
                'minutes': predictions['minutes'].item(),
                'points': predictions['stats'][0].item(),
                'rebounds': predictions['stats'][1].item(),
                'assists': predictions['stats'][2].item(),
                'steals': predictions['stats'][3].item(),
                'blocks': predictions['stats'][4].item(),
                'turnovers': predictions['stats'][5].item(),
                'fantasy_points': predictions['fantasy_points'].item(),
                'confidence': {
                    'points': predictions['confidence'][0].item(),
                    'rebounds': predictions['confidence'][1].item(),
                    'assists': predictions['confidence'][2].item(),
                    'steals': predictions['confidence'][3].item(),
                    'blocks': predictions['confidence'][4].item(),
                    'turnovers': predictions['confidence'][5].item(),
                }
            }