# Real Data Training Pipeline for Fantasy Basketball

## Overview

This document outlines the comprehensive approach to training fantasy basketball prediction models using real data with proper teammate/opponent context, addressing the limitations identified in the synthetic data validation.

## Key Improvements Over Synthetic Approach

### 1. Real Data Collection
- **Source**: Basketball-Reference.com via `basketball_reference_scraper`
- **Scope**: Complete season data with all players, teams, and games
- **Context**: Full game context including teammates, opponents, and team statistics

### 2. Proper Tokenization with Real Context
- **Teammate Tokenization**: Each player's teammates are properly tokenized
- **Opponent Tokenization**: Each player's opponents are properly tokenized
- **Aggregate Stats**: Real statistical aggregates for teammates and opponents

### 3. Multi-Layer Architecture
- **Layer 1**: Game outcome prediction for all players
- **Layer 2**: Target player enhancement using Layer 1 predictions
- **Context Integration**: Real teammate/opponent stats as inputs

## Data Collection Architecture

### GameContextData Structure
```python
@dataclass
class GameContextData:
    """Complete game context data"""
    game_id: str
    date: datetime
    home_team: str
    away_team: str
    all_players: List[Dict]  # All players in the game
    team_stats: Dict[str, Dict]  # Team statistics
    opponent_stats: Dict[str, Dict]  # Opponent statistics
```

### PlayerGameData Structure
```python
@dataclass
class PlayerGameData:
    """Player game data with context"""
    player_id: str
    player_name: str
    team: str
    opponent: str
    date: datetime
    game_context: GameContextData
    actual_stats: Dict[str, float]
    teammate_stats: List[Dict[str, float]]  # Stats for teammates in this game
    opponent_stats: List[Dict[str, float]]  # Stats for opponents in this game
```

## Real Data Collector

### Core Functionality
```python
class RealDataCollector:
    def collect_season_data(self, season: int = 2024) -> List[GameContextData]:
        """Collect complete season data"""
        
    def collect_player_game_data(self, player_id: str, season: int = 2024) -> List[PlayerGameData]:
        """Collect data for a specific player with full context"""
        
    def _get_teammate_stats(self, player: Dict, all_players: List[Dict]) -> List[Dict[str, float]]:
        """Get stats for teammates in the same game"""
        
    def _get_opponent_stats(self, player: Dict, all_players: List[Dict]) -> List[Dict[str, float]]:
        """Get stats for opponents in the same game"""
```

### Data Collection Process
1. **Season Schedule**: Get complete season schedule from Basketball-Reference
2. **Box Scores**: Extract box scores for each game
3. **Player Extraction**: Identify all players in each game
4. **Context Building**: Build teammate and opponent context for each player
5. **Stat Aggregation**: Calculate aggregate statistics for context

## Real Data Trainer

### Training Pipeline
```python
class RealDataTrainer:
    def prepare_training_data(self, player_id: str, season: int = 2024) -> Tuple[List[PredictionTokenization], List[Dict]]:
        """Prepare training data with real context"""
        
    def train_model(self, training_data: List[PredictionTokenization], targets: List[Dict], num_epochs: int = 50) -> Dict:
        """Train the model with real data"""
        
    def evaluate_model(self, test_data: List[PredictionTokenization], test_targets: List[Dict]) -> Dict:
        """Evaluate model performance"""
```

### Training Data Preparation
1. **Player Data Collection**: Collect all games for target player
2. **Context Extraction**: Extract teammate and opponent context for each game
3. **Tokenization**: Create proper tokenizations with real context
4. **Target Preparation**: Use actual game statistics as targets

## Multi-Layer Training Approach

### Layer 1: Game Outcome Prediction
- **Input**: All players in a game with full context
- **Output**: Predicted minutes and stats for each player
- **Training**: Train on all games in the season

### Layer 2: Target Player Enhancement
- **Input**: Target player + Layer 1 predictions for teammates/opponents
- **Output**: Enhanced prediction for target player
- **Training**: Train on target player's games with Layer 1 context

## Feature Engineering with Real Data

### Player Features
- **Historical Performance**: Last 10 games, season averages
- **Player Attributes**: Position, age, experience, injury status
- **Role Context**: Starter/rotation/bench, usage rate
- **Team Context**: Team statistics, pace, defensive rating

### Game Context Features
- **Temporal**: Day of week, days rest, back-to-back games
- **Season**: Games played, team record, season phase
- **Opponent**: Defensive rating, pace, injury status
- **Teammates**: Available teammates, star players, injury status

### Teammate/Opponent Context
- **Aggregate Stats**: Average points, rebounds, assists for teammates/opponents
- **Individual Stats**: Specific player performance in the game
- **Role Context**: How teammates/opponents affect target player's performance

## Data Quality Considerations

### Data Validation
- **Completeness**: Ensure all games have complete box scores
- **Consistency**: Validate data formats and ranges
- **Temporal Alignment**: Ensure proper time series ordering
- **Missing Data**: Handle missing values appropriately

### Data Cleaning
- **Outlier Detection**: Identify and handle statistical outliers
- **Data Imputation**: Fill missing values with appropriate methods
- **Normalization**: Scale features for model training
- **Feature Selection**: Remove irrelevant or redundant features

## Model Training Best Practices

### Training Configuration
```python
training_params = {
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 50,
    'optimizer': 'adam',
    'loss_function': 'mse',
    'early_stopping_patience': 10,
    'validation_split': 0.2
}
```

### Validation Strategy
- **Time Series Split**: Train on past games, test on future games
- **Cross-Validation**: K-fold cross-validation for robust evaluation
- **Baseline Comparison**: Compare against simple baselines
- **Performance Metrics**: MAE, RMSE, R², and domain-specific metrics

## Expected Improvements

### Performance Gains
- **Better Generalization**: Real data patterns vs synthetic noise
- **Context Awareness**: Proper teammate/opponent modeling
- **Feature Richness**: Comprehensive feature engineering
- **Real-World Applicability**: Production-ready predictions

### Model Architecture Benefits
- **Transformer Advantages**: Attention mechanisms for complex interactions
- **Embedding Learning**: Meaningful representations for categorical features
- **Multi-Output Prediction**: Simultaneous prediction of multiple statistics
- **Uncertainty Quantification**: Confidence scoring for reliability

## Implementation Plan

### Phase 1: Data Infrastructure
1. **Data Collection**: Implement robust data collection from Basketball-Reference
2. **Data Validation**: Add comprehensive data quality checks
3. **Feature Engineering**: Build comprehensive feature pipeline
4. **Tokenization**: Implement proper tokenization for all features

### Phase 2: Model Development
1. **Multi-Layer Architecture**: Implement game outcome and target player models
2. **Training Pipeline**: Build robust training with real data
3. **Validation Framework**: Implement proper validation strategies
4. **Performance Optimization**: Optimize model performance

### Phase 3: Integration
1. **Production Deployment**: Deploy models for real-world use
2. **Monitoring**: Implement model performance monitoring
3. **Updating**: Add model updating and retraining capabilities
4. **API Integration**: Integrate with fantasy basketball optimization

## Success Metrics

### Performance Targets
- **Minutes MAE**: < 3.0 minutes
- **Points MAE**: < 2.0 points
- **Fantasy Points MAE**: < 3.0 points
- **Beat Baselines**: > 10% improvement over 2-week naive

### Reliability Targets
- **Confidence Interval Coverage**: > 80%
- **Uncertainty Calibration**: < 20% error
- **Model Stability**: Consistent performance across time periods

### Business Metrics
- **Prediction Accuracy**: Real-world prediction performance
- **User Satisfaction**: Fantasy basketball manager satisfaction
- **Optimization Impact**: Improvement in fantasy basketball decisions

## Conclusion

This real data training pipeline addresses the fundamental limitations of the synthetic data approach by:

1. **Using Real Data**: Basketball-Reference data instead of synthetic patterns
2. **Proper Context**: Full teammate/opponent context for each game
3. **Multi-Layer Architecture**: Game outcome prediction + target player enhancement
4. **Comprehensive Features**: Rich feature engineering with real context
5. **Robust Validation**: Proper time series validation and baseline comparison

The result is a production-ready fantasy basketball prediction system that can provide accurate, context-aware predictions for real-world fantasy basketball optimization.