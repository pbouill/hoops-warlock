# Player Performance Prediction Model

## Overview

This module implements a machine learning approach for predicting NBA player performance in fantasy basketball. The model predicts two key components:

1. **Minutes Played**: How many minutes a player will play in a given game
2. **Stats Per Minute**: The player's statistical output per minute of play

## Architecture

### Core Components

- **`PlayerPerformanceModel`**: Main prediction model
- **`PlayerGameContext`**: Contextual data for a player's game
- **`PlayerGameStats`**: Player statistics for a game
- **`HistoricalDataCollector`**: Collects historical data for training
- **`FeatureEngineer`**: Engineers features for the model

### Feature Categories

#### 1. Temporal Features
- `day_of_week`: Day of week (0=Monday, 6=Sunday)
- `is_home`: Home game (1) or away game (0)
- `days_rest`: Days of rest before game
- `back_to_back`: Back-to-back game (1) or not (0)

#### 2. Season Context
- `season_phase`: Season phase (preseason=0, regular=1, playin=2, playoff=3)
- `games_played_this_season`: Games played this season
- `minutes_per_game_season`: Season minutes per game average

#### 3. Performance Trend
- `performance_trend`: Performance trend (-1=declining, 0=stable, 1=improving)

#### 4. Team Context
- `active_teammates_count`: Number of active teammates
- `star_teammates_count`: Number of star teammates

#### 5. Opponent Context
- `active_opponents_count`: Number of active opponents
- `opponent_defensive_rating`: Opponent defensive rating

#### 6. Injury Status
- `injury_status`: Injury status (healthy=0, questionable=1, doubtful=2, out=3, inactive=4)
- `minutes_limit`: Minutes limit (if any)

## Data Collection

### Historical Data Sources

1. **Basketball-Reference.com**: Game logs, box scores, season stats
2. **NBA API**: Real-time data, injury reports
3. **Custom Features**: Engineered features from historical data

### Data Collection Process

1. **Game Data Collection**: Fetch historical game data
2. **Context Extraction**: Extract contextual features for each game
3. **Feature Engineering**: Calculate rolling averages, trends, etc.
4. **Dataset Building**: Create training dataset

## Model Training

### Current Approach

The current implementation uses a rule-based approach for demonstration:

```python
def predict_minutes(self, context: PlayerGameContext) -> float:
    base_minutes = context.minutes_per_game_season
    
    # Adjust for rest
    if context.days_rest == 0:  # Back-to-back
        base_minutes *= 0.85
    elif context.days_rest == 1:
        base_minutes *= 0.95
    
    # Adjust for home/away
    if context.is_home:
        base_minutes *= 1.05
    
    # Adjust for injury status
    if context.injury_status in ['questionable', 'doubtful']:
        base_minutes *= 0.7
    
    return max(0, base_minutes)
```

### Future ML Approach

For production, this should be replaced with trained ML models:

1. **Minutes Prediction**: Regression model
2. **Stats Per Minute**: Multi-output regression model
3. **Feature Importance**: Identify which features matter most

## Usage

### Basic Usage

```python
from hoops_warlock.ml_models import PlayerPerformanceModel, PlayerGameContext

# Create model
model = PlayerPerformanceModel()

# Create game context
context = PlayerGameContext(
    player_id='jamesle01',
    player_name='LeBron James',
    team='LAL',
    opponent='DEN',
    date=datetime(2024, 1, 15),
    is_home=True,
    day_of_week=0,
    season_phase='regular',
    days_rest=1,
    back_to_back=False,
    minutes_limit=None,
    injury_status='healthy',
    active_teammates=['davisan02', 'russeda01'],
    star_teammates=['davisan02'],
    active_opponents=['jokicni01', 'murrayja01'],
    defensive_rating=112.5,
    games_played_this_season=45,
    minutes_per_game_season=35.2,
    performance_trend='stable'
)

# Predict performance
prediction = model.predict_game_performance(context)
print(f"Predicted minutes: {prediction.minutes_played}")
print(f"Predicted points: {prediction.points}")
print(f"Predicted fantasy points: {prediction.fantasy_points}")
```

### Data Collection

```python
from data_collector import HistoricalDataCollector, create_sample_dataset

# Collect historical data
collector = HistoricalDataCollector()
collector.collect_season_data(2024)

# Create sample dataset
df = create_sample_dataset()
df.to_csv('player_data.csv', index=False)
```

## League Scoring — 10-Category Head-to-Head

Our league is **10-category head-to-head**, scored weekly: each week you face an
opponent; for each category the side with the better total wins that category, and
whoever wins the most categories takes the week. A category tie is **no win for
either side**. There is **no single weighted "fantasy points" score** — the
objective is category wins in the matchup.

The 10 categories (authoritative config: `hoops_warlock/league_matchup_predictor.py`
→ `LeagueConfig.categories`):

| Category | Aggregation | Wins by | Notes |
|---|---|---|---|
| `pts` | sum | higher | = 2·FGM + 3PM + FTM |
| `reb` | sum | higher | = OREB + DREB |
| `ast` | sum | higher | |
| `stl` | sum | higher | |
| `blk` | sum | higher | |
| `3pm` | sum | higher | |
| `td` | sum | higher | triple-doubles — games with ≥10 in three of {pts, reb, ast, stl, blk}; **derived** from raw stats, not a model target |
| `tov` | sum | **lower** | the one inverted category — fewer turnovers wins |
| `fg_pct` | **ΣFGM / ΣFGA** | higher | rate — team total is makes/attempts across the lineup, *not* the mean of per-game percentages |
| `ft_pct` | **ΣFTM / ΣFTA** | higher | rate — same |

> **Historical note:** an earlier revision of this README documented a weighted
> fantasy-points scalar (PTS×1 + REB×1.2 + AST×1.5 + STL×3 + BLK×3 − TOV). That was
> a generic single-value simplification for early per-player model evaluation, **not**
> our league format. Any backtest/optimizer must target the 10-category H2H above.

## Feature Engineering

### Rolling Averages

Calculate rolling averages for:
- Points, rebounds, assists, steals, blocks
- Minutes played
- Shooting percentages

### Trend Analysis

Calculate performance trends:
- Recent form (last 5 games vs season average)
- Improvement/decline indicators

### Opponent Analysis

Calculate opponent-related features:
- Opponent defensive rating
- Opponent pace
- Head-to-head history

## Model Evaluation

### Metrics

- **Minutes Prediction**: MAE, RMSE
- **Stats Prediction**: MAE, RMSE, R²
- **Fantasy Points**: MAE, RMSE

### Validation

- **Time-based split**: Train on past seasons, test on current
- **Cross-validation**: K-fold cross-validation
- **Player-based split**: Train on some players, test on others

## Future Enhancements

1. **Advanced Features**: 
   - Player match-ups
   - Coaching tendencies
   - Weather effects (for outdoor games)
   - Travel effects

2. **Model Improvements**:
   - Ensemble methods
   - Neural networks
   - Time series models

3. **Data Sources**:
   - Real-time injury reports
   - Advanced tracking data
   - Social media sentiment

4. **Optimization**:
   - Lineup optimization
   - Trade evaluation
   - Waiver wire recommendations

## Installation

```bash
# Install dependencies
uv pip install pandas numpy scikit-learn

# Run sample data creation
python data_collector.py
```

## Testing

```bash
# Test the model
python -c "
from hoops_warlock.ml_models import PlayerPerformanceModel, PlayerGameContext
from datetime import datetime

model = PlayerPerformanceModel()
context = PlayerGameContext(
    player_id='test',
    player_name='Test Player',
    team='LAL',
    opponent='DEN',
    date=datetime(2024, 1, 15),
    is_home=True,
    day_of_week=0,
    season_phase='regular',
    days_rest=1,
    back_to_back=False,
    minutes_limit=None,
    injury_status='healthy',
    active_teammates=[],
    star_teammates=[],
    active_opponents=[],
    defensive_rating=110.0,
    games_played_this_season=40,
    minutes_per_game_season=30.0,
    performance_trend='stable'
)

prediction = model.predict_game_performance(context)
print(f'Prediction: {prediction}')
"
```

## Contributing

1. Add new features to `FeatureEngineer`
2. Implement ML models in `PlayerPerformanceModel`
3. Add data collection methods to `HistoricalDataCollector`
4. Write tests for new functionality

## License

This project is part of the hoops-warlock fantasy basketball optimization tool.