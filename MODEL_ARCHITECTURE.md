# Fantasy Basketball Prediction Model Architecture

## Overview

This document outlines a proper multi-layer ML architecture for predicting NBA player performance for fantasy basketball optimization.

## Current Issues with Previous Approach

### Problems Identified:
1. **Single-layer model**: Tried to predict everything at once
2. **No game-level modeling**: Didn't model all players in a game
3. **Missing context**: No teammate/opponent interaction modeling
4. **Poor specification**: Unclear inputs, outputs, hyperparameters
5. **Synthetic data**: Not using real performance patterns

## Proposed Multi-Layer Architecture

### Layer 1: Game Outcome Prediction
**Goal**: Predict outcomes for ALL players in each game

**Inputs per player:**
- Player historical stats (last 10 games, season averages)
- Player position, age, experience
- Team context (home/away, days rest, back-to-back)
- Opponent context (defensive rating, pace, injuries)
- Teammate availability (who's playing, who's out)
- Season progress (games played, team record)

**Outputs per player:**
- Minutes played
- Points, rebounds, assists, steals, blocks
- Turnovers, personal fouls
- Fantasy points

**Model Architecture:**
```python
class GameOutcomeModel:
    def __init__(self):
        self.feature_encoder = FeatureEncoder()
        self.minutes_model = XGBRegressor()  # Minutes prediction
        self.stats_model = MultiOutputRegressor(XGBRegressor())  # Stats prediction
    
    def predict_game(self, game_context: GameContext) -> Dict[str, PlayerPrediction]:
        """Predict outcomes for all players in a game"""
        predictions = {}
        
        for player in game_context.all_players:
            features = self.extract_features(player, game_context)
            encoded_features = self.feature_encoder.encode(features)
            
            minutes_pred = self.minutes_model.predict(encoded_features)
            stats_pred = self.stats_model.predict(encoded_features)
            
            predictions[player.id] = PlayerPrediction(
                minutes=minutes_pred,
                stats=stats_pred,
                fantasy_points=self.calculate_fantasy_points(stats_pred)
            )
        
        return predictions
```

### Layer 2: Target Player Enhancement
**Goal**: Use Layer 1 predictions as context for target player

**Inputs:**
- All Layer 1 predictions for the game
- Target player specific features
- Matchup analysis (target vs specific opponents)
- Team dynamics (how target fits with predicted teammates)

**Outputs:**
- Enhanced minutes prediction
- Enhanced stats prediction
- Confidence intervals
- Uncertainty quantification

**Model Architecture:**
```python
class TargetPlayerModel:
    def __init__(self):
        self.game_model = GameOutcomeModel()
        self.enhancement_model = XGBRegressor()
    
    def predict_target_player(self, target_player: str, game_context: GameContext) -> PlayerPrediction:
        """Predict target player performance using game context"""
        
        # Get all player predictions from Layer 1
        game_predictions = self.game_model.predict_game(game_context)
        
        # Extract features including game context
        features = self.extract_enhanced_features(target_player, game_context, game_predictions)
        
        # Make enhanced prediction
        minutes_pred = self.minutes_model.predict(features)
        stats_pred = self.stats_model.predict(features)
        
        return PlayerPrediction(
            minutes=minutes_pred,
            stats=stats_pred,
            confidence_intervals=self.calculate_confidence_intervals(features),
            uncertainty=self.estimate_uncertainty(features)
        )
```

## Model Selection Analysis

### Why XGBoost + LSTM (Like Your Trade-Bot)?

**XGBoost Advantages:**
- **Proven track record**: You use it successfully in trade-bot
- **Handles tabular data well**: Perfect for player stats
- **Feature importance**: Clear interpretability
- **Fast training**: Good for iterative development
- **Regularization**: Prevents overfitting

**LSTM Advantages:**
- **Sequence modeling**: Can capture game-by-game progression
- **Temporal patterns**: Injury recovery, development curves
- **Context awareness**: Recent form, trends
- **Your experience**: You know the architecture

### Recommended Architecture:

```python
class HoopsWarlockModel:
    def __init__(self):
        # Layer 1: Game outcomes (XGBoost)
        self.game_minutes_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        self.game_stats_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        # Layer 2: Target player enhancement (LSTM)
        self.target_lstm_model = LSTMModel(
            input_size=feature_dim,
            hidden_size=64,
            num_layers=2,
            dropout=0.2
        )
        
        # Combine predictions
        self.combined_model = EnsembleModel([
            self.game_minutes_model,
            self.game_stats_model,
            self.target_lstm_model
        ])
```

## Feature Engineering

### Player Features:
```python
player_features = {
    # Historical performance
    'points_last_10': float,
    'rebounds_last_10': float,
    'assists_last_10': float,
    'minutes_last_10': float,
    'fantasy_points_last_10': float,
    
    # Season averages
    'points_season_avg': float,
    'rebounds_season_avg': float,
    'assists_season_avg': float,
    'minutes_season_avg': float,
    
    # Player attributes
    'position': str,  # PG, SG, SF, PF, C
    'age': int,
    'experience_years': int,
    'injury_status': str,
    
    # Recent form
    'minutes_trend': float,  # Last 5 vs season avg
    'performance_trend': float,  # Last 5 vs season avg
}
```

### Game Context Features:
```python
game_features = {
    # Temporal
    'day_of_week': int,
    'is_home': bool,
    'days_rest': int,
    'back_to_back': bool,
    
    # Season context
    'season_phase': str,  # preseason, regular, playoff
    'games_played': int,
    'team_record': str,
    
    # Opponent context
    'opponent_def_rating': float,
    'opponent_pace': float,
    'opponent_injuries': List[str],
    
    # Teammate context
    'teammates_available': List[str],
    'star_teammates': List[str],
    'teammate_injuries': List[str],
}
```

## Training Pipeline

### Data Collection:
```python
class DataCollector:
    def collect_historical_data(self, season: int):
        """Collect all game data for a season"""
        games = self.get_season_games(season)
        
        for game in games:
            # Get all players in the game
            players = self.get_game_players(game)
            
            # Extract features for each player
            for player in players:
                features = self.extract_player_features(player, game)
                targets = self.extract_player_targets(player, game)
                
                self.training_data.append({
                    'features': features,
                    'targets': targets,
                    'game_id': game.id,
                    'player_id': player.id
                })
```

### Model Training:
```python
class ModelTrainer:
    def train_game_model(self, training_data: List[Dict]):
        """Train Layer 1 game outcome model"""
        X, y_minutes, y_stats = self.prepare_data(training_data)
        
        # Train minutes model
        self.game_minutes_model.fit(X, y_minutes)
        
        # Train stats model
        self.game_stats_model.fit(X, y_stats)
    
    def train_target_model(self, training_data: List[Dict]):
        """Train Layer 2 target player model"""
        # Use game predictions as additional features
        enhanced_features = self.create_enhanced_features(training_data)
        
        # Train LSTM for sequence modeling
        self.target_lstm_model.fit(enhanced_features)
```

## Evaluation Metrics

### Layer 1 (Game Outcomes):
- **Minutes MAE**: Mean absolute error for minutes prediction
- **Stats MAE**: Mean absolute error for each stat category
- **Fantasy Points MAE**: Mean absolute error for fantasy points
- **Coverage**: % of players correctly predicted

### Layer 2 (Target Player):
- **Enhancement MAE**: Improvement over Layer 1 predictions
- **Confidence Interval Coverage**: % of actual values within predicted intervals
- **Uncertainty Calibration**: How well uncertainty estimates match actual errors

### Baseline Comparisons:
- **Season Average**: Simple baseline
- **2-Week Naive**: Recent form baseline
- **Last Game**: Persistence baseline
- **League Average**: Global baseline

## Implementation Plan

### Phase 1: Data Infrastructure
1. Implement proper data collection from Basketball-Reference
2. Create feature engineering pipeline
3. Build tokenization system for players/teams
4. Implement data validation and quality checks

### Phase 2: Layer 1 Model
1. Implement game outcome prediction model
2. Train on historical data
3. Evaluate performance against baselines
4. Optimize hyperparameters

### Phase 3: Layer 2 Model
1. Implement target player enhancement
2. Use Layer 1 predictions as context
3. Add uncertainty quantification
4. Evaluate enhancement over Layer 1

### Phase 4: Integration
1. Integrate with fantasy basketball optimization
2. Implement real-time prediction API
3. Add model monitoring and updating
4. Deploy to production

## Hyperparameter Specifications

### XGBoost (Layer 1):
```python
xgb_params = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}
```

### LSTM (Layer 2):
```python
lstm_params = {
    'input_size': feature_dim,
    'hidden_size': 64,
    'num_layers': 2,
    'dropout': 0.2,
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'optimizer': 'adam'
}
```

## Success Criteria

### Performance Targets:
- **Minutes MAE**: < 3.0 minutes
- **Points MAE**: < 2.0 points
- **Fantasy Points MAE**: < 3.0 points
- **Beat baselines**: > 10% improvement over 2-week naive

### Reliability Targets:
- **Confidence interval coverage**: > 80%
- **Uncertainty calibration**: < 20% error
- **Model stability**: Consistent performance across time periods

This architecture provides a proper foundation for fantasy basketball prediction while addressing the issues identified in the previous approach.