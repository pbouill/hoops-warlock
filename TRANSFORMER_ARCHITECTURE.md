# Transformer-Based Fantasy Basketball Prediction Architecture

## Overview

This document outlines a proper transformer-based architecture for fantasy basketball prediction with comprehensive tokenization of players, teams, and contextual features.

## Why Transformers Can Work Well

### Advantages for This Problem:

1. **Rich Feature Interactions**: Transformers excel at modeling complex interactions between players, teams, and context
2. **Sequence Modeling**: Can capture game-by-game progression and temporal patterns
3. **Attention Mechanisms**: Can focus on relevant teammates/opponents dynamically
4. **Embedding Learning**: Learns meaningful representations for categorical features
5. **Scalability**: Handles large vocabularies (500+ players, 30 teams) well

### When Transformers Shine:

- **Large datasets**: 1000+ games per season
- **Complex interactions**: Player-team-opponent dynamics
- **Temporal patterns**: Injury recovery, development curves
- **Rich categorical features**: Positions, roles, usage patterns

## Comprehensive Tokenization Strategy

### Player Tokenization

```python
@dataclass
class PlayerTokenization:
    player_id: int        # Unique player identifier
    team_id: int          # Team abbreviation
    position: int         # PG, SG, SF, PF, C
    injury_status: int    # healthy, questionable, doubtful, out, inactive, probable
    age_bucket: int       # Age ranges (0-6)
    experience_bucket: int # Experience ranges (0-6)
    role_bucket: int      # starter, rotation, bench, inactive
    usage_bucket: int     # Usage rate ranges (0-4)
```

### Game Context Tokenization

```python
@dataclass
class GameTokenization:
    home_team_id: int           # Home team
    away_team_id: int           # Away team
    day_of_week: int            # 0-6 (Monday-Sunday)
    season_phase: int           # preseason, regular, playin, playoff
    games_played_bucket: int    # Games played ranges (0-8)
    team_record_bucket: int     # Win percentage ranges (0-6)
    days_rest_bucket: int       # Rest day ranges (0-5)
    back_to_back: int           # 0 or 1
    home_away: int              # 0 or 1
```

### Prediction Tokenization

```python
@dataclass
class PredictionTokenization:
    target_player: PlayerTokenization
    game_context: GameTokenization
    teammate_tokens: List[PlayerTokenization]
    opponent_tokens: List[PlayerTokenization]
    predicted_teammate_stats: List[Dict[str, float]]  # From Layer 1
    predicted_opponent_stats: List[Dict[str, float]]  # From Layer 1
```

## Model Architecture

### Embedding Layers

#### Player Embedding
```python
class PlayerEmbedding(nn.Module):
    def __init__(self, vocab_sizes: Dict[str, int], embedding_dim: int = 64):
        self.player_embedding = nn.Embedding(vocab_sizes['player'], embedding_dim)
        self.team_embedding = nn.Embedding(vocab_sizes['team'], embedding_dim)
        self.position_embedding = nn.Embedding(vocab_sizes['position'], embedding_dim)
        self.injury_embedding = nn.Embedding(vocab_sizes['injury_status'], embedding_dim)
        self.age_embedding = nn.Embedding(vocab_sizes['age_bucket'], embedding_dim // 2)
        self.experience_embedding = nn.Embedding(vocab_sizes['experience_bucket'], embedding_dim // 2)
        self.role_embedding = nn.Embedding(vocab_sizes['role_bucket'], embedding_dim // 2)
        self.usage_embedding = nn.Embedding(vocab_sizes['usage_bucket'], embedding_dim // 2)
```

#### Game Context Embedding
```python
class GameContextEmbedding(nn.Module):
    def __init__(self, vocab_sizes: Dict[str, int], embedding_dim: int = 64):
        self.home_team_embedding = nn.Embedding(vocab_sizes['team'], embedding_dim)
        self.away_team_embedding = nn.Embedding(vocab_sizes['team'], embedding_dim)
        self.day_embedding = nn.Embedding(vocab_sizes['day_of_week'], embedding_dim // 2)
        self.phase_embedding = nn.Embedding(vocab_sizes['season_phase'], embedding_dim // 2)
        self.games_played_embedding = nn.Embedding(vocab_sizes['games_played_bucket'], embedding_dim // 2)
        self.team_record_embedding = nn.Embedding(vocab_sizes['team_record_bucket'], embedding_dim // 2)
        self.rest_embedding = nn.Embedding(vocab_sizes['days_rest_bucket'], embedding_dim // 2)
        self.back_to_back_embedding = nn.Embedding(2, embedding_dim // 2)
        self.home_away_embedding = nn.Embedding(2, embedding_dim // 2)
```

#### Stats Prediction Embedding
```python
class StatsPredictionEmbedding(nn.Module):
    def __init__(self, embedding_dim: int = 32):
        self.stats_projection = nn.Linear(6, embedding_dim)  # points, rebounds, assists, steals, blocks, turnovers
        self.confidence_projection = nn.Linear(6, embedding_dim // 2)  # confidence scores
```

### Main Transformer Model

```python
class FantasyBasketballTransformer(nn.Module):
    def __init__(self, vocab_sizes: Dict[str, int], hidden_dim: int = 256, num_layers: int = 4, num_heads: int = 8):
        # Embedding layers
        self.player_embedder = PlayerEmbedding(vocab_sizes)
        self.game_embedder = GameContextEmbedding(vocab_sizes)
        self.stats_embedder = StatsPredictionEmbedding()
        
        # Input projection
        input_dim = (self.player_embedder.output_dim + 
                    self.game_embedder.output_dim + 
                    self.stats_embedder.embedding_dim)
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
```

## Vocabulary Sizes

```python
vocab_sizes = {
    'player': 500,              # Max players
    'team': 30,                 # NBA teams
    'position': 5,              # PG, SG, SF, PF, C
    'injury_status': 6,         # healthy, questionable, doubtful, out, inactive, probable
    'age_bucket': 10,           # Age ranges
    'experience_bucket': 8,     # Experience ranges
    'role_bucket': 4,           # starter, rotation, bench, inactive
    'usage_bucket': 5,          # Usage rate ranges
    'day_of_week': 7,           # Days of week
    'season_phase': 4,          # preseason, regular, playin, playoff
    'games_played_bucket': 10,  # Games played ranges
    'team_record_bucket': 8,    # Win percentage ranges
    'days_rest_bucket': 6,      # Rest day ranges
}
```

## Feature Bucketing Strategy

### Age Buckets
- 0: < 22 years
- 1: 22-24 years
- 2: 25-27 years
- 3: 28-30 years
- 4: 31-33 years
- 5: 34-36 years
- 6: 37+ years

### Experience Buckets
- 0: Rookie (0 years)
- 1: 1-2 years
- 2: 3-4 years
- 3: 5-6 years
- 4: 7-8 years
- 5: 9-10 years
- 6: 11+ years

### Role Buckets
- 0: Starter
- 1: Rotation
- 2: Bench
- 3: Inactive

### Usage Rate Buckets
- 0: < 15% usage
- 1: 15-20% usage
- 2: 20-25% usage
- 3: 25-30% usage
- 4: 30%+ usage

### Games Played Buckets
- 0: < 10 games
- 1: 10-19 games
- 2: 20-29 games
- 3: 30-39 games
- 4: 40-49 games
- 5: 50-59 games
- 6: 60-69 games
- 7: 70-79 games
- 8: 80+ games

### Team Record Buckets
- 0: < 30% win rate
- 1: 30-40% win rate
- 2: 40-50% win rate
- 3: 50-60% win rate
- 4: 60-70% win rate
- 5: 70-80% win rate
- 6: 80%+ win rate

### Days Rest Buckets
- 0: Back-to-back (0 days rest)
- 1: 1 day rest
- 2: 2 days rest
- 3: 3 days rest
- 4: 4-5 days rest
- 5: 6+ days rest

## Training Pipeline

### Data Preparation
```python
class TokenizationManager:
    def create_player_tokenization(self, player_data: Dict) -> PlayerTokenization:
        """Create tokenization for a player"""
        player_id = self.tokenizer.player_tokenizer.encode_player(player_data['player_id'])
        team_id = self.tokenizer.team_tokenizer.encode_team(player_data['team'])
        position = self.tokenizer.position_tokenizer.encode_position(player_data['position'])
        injury_status = self.tokenizer.injury_status_tokenizer.encode_status(player_data['injury_status'])
        
        # Create buckets for continuous features
        age_bucket = self._create_age_bucket(player_data['age'])
        experience_bucket = self._create_experience_bucket(player_data['experience_years'])
        role_bucket = self._create_role_bucket(player_data['role'])
        usage_bucket = self._create_usage_bucket(player_data['usage_rate'])
        
        return PlayerTokenization(...)
    
    def create_game_tokenization(self, game_data: Dict) -> GameTokenization:
        """Create tokenization for game context"""
        # Similar bucketing for game context features
        pass
```

### Model Training
```python
class FantasyBasketballModel:
    def __init__(self, vocab_sizes: Dict[str, int]):
        self.tokenization_manager = TokenizationManager()
        self.model = FantasyBasketballTransformer(vocab_sizes)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
    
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
```

## Hyperparameter Specifications

### Model Architecture
```python
model_params = {
    'hidden_dim': 256,
    'num_layers': 4,
    'num_heads': 8,
    'embedding_dim': 64,
    'dropout': 0.1,
    'dim_feedforward': 1024  # hidden_dim * 4
}
```

### Training Parameters
```python
training_params = {
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 50,
    'optimizer': 'adam',
    'loss_function': 'mse',
    'early_stopping_patience': 10
}
```

### Tokenization Parameters
```python
tokenization_params = {
    'max_players': 500,
    'age_buckets': 10,
    'experience_buckets': 8,
    'role_buckets': 4,
    'usage_buckets': 5,
    'games_played_buckets': 10,
    'team_record_buckets': 8,
    'days_rest_buckets': 6
}
```

## Success Criteria

### Performance Targets
- **Minutes MAE**: < 3.0 minutes
- **Points MAE**: < 2.0 points
- **Fantasy Points MAE**: < 3.0 points
- **Beat baselines**: > 10% improvement over 2-week naive

### Reliability Targets
- **Confidence interval coverage**: > 80%
- **Uncertainty calibration**: < 20% error
- **Model stability**: Consistent performance across time periods

## Implementation Plan

### Phase 1: Data Infrastructure
1. Implement comprehensive tokenization system
2. Create feature bucketing strategies
3. Build data validation pipeline
4. Implement proper data collection from Basketball-Reference

### Phase 2: Model Development
1. Implement transformer architecture
2. Create embedding layers for all features
3. Implement training pipeline
4. Add uncertainty quantification

### Phase 3: Evaluation
1. Implement proper validation (time series)
2. Compare against baselines
3. Analyze feature importance
4. Optimize hyperparameters

### Phase 4: Integration
1. Integrate with fantasy optimization
2. Implement real-time prediction API
3. Add model monitoring and updating
4. Deploy to production

This transformer-based architecture provides a proper foundation for fantasy basketball prediction while addressing your concerns about proper tokenization and model selection.