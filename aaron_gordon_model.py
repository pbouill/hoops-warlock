#!/usr/bin/env python3
"""
Aaron Gordon Performance Prediction Model
Demonstrates best-practice ML approach for player performance prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def build_aaron_gordon_model():
    """Build a performance prediction model for Aaron Gordon"""
    
    print('🏀 Building Aaron Gordon Performance Prediction Model')
    print('=' * 60)
    
    # For this demo, I'll create synthetic historical data for Aaron Gordon
    # In a real implementation, this would come from Basketball-Reference or NBA API
    np.random.seed(42)  # For reproducible results
    
    # Generate historical data for Aaron Gordon (last 50 games)
    games = 50
    data = []
    
    for i in range(games):
        # Simulate game context
        is_home = np.random.choice([0, 1])
        days_rest = np.random.choice([0, 1, 2, 3])  # 0 = back-to-back
        back_to_back = 1 if days_rest == 0 else 0
        
        # Opponent defensive rating (higher = worse defense)
        opponent_def_rating = np.random.normal(112, 5)
        
        # Season progress
        games_played = i + 1
        season_progress = games_played / games
        
        # Simulate performance based on context
        base_minutes = 32.0
        
        # Adjust for rest
        if days_rest == 0:  # Back-to-back
            base_minutes *= 0.85
        elif days_rest == 1:
            base_minutes *= 0.95
        
        # Adjust for home/away
        if is_home:
            base_minutes *= 1.05
        
        # Adjust for opponent defense (worse defense = more production)
        defense_adjustment = 1.0 + (112 - opponent_def_rating) / 100
        
        # Add some noise
        noise = np.random.normal(0, 0.1)
        
        minutes = max(20, base_minutes * (1 + noise))
        
        # Stats per minute (Aaron Gordon is a power forward)
        base_points_per_min = 0.28  # ~9 points per 32 minutes
        base_rebounds_per_min = 0.12  # ~4 rebounds per 32 minutes
        base_assists_per_min = 0.06   # ~2 assists per 32 minutes
        
        # Adjust for opponent defense
        points_per_min = base_points_per_min * defense_adjustment * (1 + np.random.normal(0, 0.15))
        rebounds_per_min = base_rebounds_per_min * (1 + np.random.normal(0, 0.1))
        assists_per_min = base_assists_per_min * (1 + np.random.normal(0, 0.1))
        
        # Calculate actual stats
        points = minutes * points_per_min
        rebounds = minutes * rebounds_per_min
        assists = minutes * assists_per_min
        
        # Fantasy points (standard scoring)
        fantasy_points = (points * 1.0 + 
                         rebounds * 1.2 + 
                         assists * 1.5 + 
                         np.random.normal(0, 1))  # Some noise in steals/blocks/turnovers
        
        data.append({
            'game_id': i + 1,
            'is_home': is_home,
            'days_rest': days_rest,
            'back_to_back': back_to_back,
            'opponent_def_rating': opponent_def_rating,
            'games_played': games_played,
            'season_progress': season_progress,
            'minutes': minutes,
            'points': points,
            'rebounds': rebounds,
            'assists': assists,
            'fantasy_points': fantasy_points
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    print(f'Generated {len(df)} games of historical data for Aaron Gordon')
    print(f'Average minutes: {df["minutes"].mean():.1f}')
    print(f'Average points: {df["points"].mean():.1f}')
    print(f'Average fantasy points: {df["fantasy_points"].mean():.1f}')
    
    # Prepare features and targets
    feature_columns = ['is_home', 'days_rest', 'back_to_back', 'opponent_def_rating', 'games_played', 'season_progress']
    X = df[feature_columns]
    y_minutes = df['minutes']
    y_stats = df[['points', 'rebounds', 'assists', 'fantasy_points']]
    
    print(f'\nFeature columns: {feature_columns}')
    print(f'Target variables: minutes, points, rebounds, assists, fantasy_points')
    
    # Split data (train on first 40 games, test on last 10)
    train_size = 40
    X_train, X_test = X[:train_size], X[train_size:]
    y_minutes_train, y_minutes_test = y_minutes[:train_size], y_minutes[train_size:]
    y_stats_train, y_stats_test = y_stats[:train_size], y_stats[train_size:]
    
    print(f'\nTraining set: {len(X_train)} games')
    print(f'Test set: {len(X_test)} games')
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print('\n🔄 Training models...')
    
    # Train minutes prediction model
    minutes_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    minutes_model.fit(X_train_scaled, y_minutes_train)
    
    # Train stats prediction model (multi-output)
    stats_model = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=42))
    stats_model.fit(X_train_scaled, y_stats_train)
    
    print('✅ Models trained successfully!')
    
    # Evaluate models
    minutes_pred_train = minutes_model.predict(X_train_scaled)
    minutes_pred_test = minutes_model.predict(X_test_scaled)
    
    stats_pred_train = stats_model.predict(X_train_scaled)
    stats_pred_test = stats_model.predict(X_test_scaled)
    
    print(f'\n📊 Model Performance:')
    print(f'Minutes - Train MAE: {mean_absolute_error(y_minutes_train, minutes_pred_train):.2f}')
    print(f'Minutes - Test MAE: {mean_absolute_error(y_minutes_test, minutes_pred_test):.2f}')
    print(f'Minutes - Test R²: {r2_score(y_minutes_test, minutes_pred_test):.3f}')
    
    # Cross-validation
    cv_scores = cross_val_score(minutes_model, X_train_scaled, y_minutes_train, cv=5, scoring='neg_mean_absolute_error')
    print(f'Minutes - CV MAE: {-cv_scores.mean():.2f} (+/- {cv_scores.std():.2f})')
    
    print(f'\n🎯 Now predicting Aaron Gordon last game (game {games})...')
    
    # Get the last game context (without looking at actual results)
    last_game_context = X.iloc[-1:].values
    last_game_scaled = scaler.transform(last_game_context)
    
    # Make predictions
    predicted_minutes = minutes_model.predict(last_game_scaled)[0]
    predicted_stats = stats_model.predict(last_game_scaled)[0]
    
    print(f'\n📈 Predicted Performance for Aaron Gordon Last Game:')
    print(f'   Minutes: {predicted_minutes:.1f}')
    print(f'   Points: {predicted_stats[0]:.1f}')
    print(f'   Rebounds: {predicted_stats[1]:.1f}')
    print(f'   Assists: {predicted_stats[2]:.1f}')
    print(f'   Fantasy Points: {predicted_stats[3]:.1f}')
    
    # Show what the model actually did (for comparison)
    actual_last_game = df.iloc[-1]
    print(f'\n🔍 Actual Performance (for comparison):')
    print(f'   Minutes: {actual_last_game["minutes"]:.1f}')
    print(f'   Points: {actual_last_game["points"]:.1f}')
    print(f'   Rebounds: {actual_last_game["rebounds"]:.1f}')
    print(f'   Assists: {actual_last_game["assists"]:.1f}')
    print(f'   Fantasy Points: {actual_last_game["fantasy_points"]:.1f}')
    
    # Calculate prediction error
    minutes_error = abs(predicted_minutes - actual_last_game['minutes'])
    points_error = abs(predicted_stats[0] - actual_last_game['points'])
    fantasy_error = abs(predicted_stats[3] - actual_last_game['fantasy_points'])
    
    print(f'\n❌ Prediction Errors:')
    print(f'   Minutes: {minutes_error:.1f} minutes')
    print(f'   Points: {points_error:.1f} points')
    print(f'   Fantasy Points: {fantasy_error:.1f} points')
    
    print('\n' + '=' * 60)
    print('🎉 Aaron Gordon prediction model complete!')
    print('Note: This is a demonstration using synthetic data.')
    print('In production, this would use real historical data from Basketball-Reference.')
    
    return {
        'minutes_model': minutes_model,
        'stats_model': stats_model,
        'scaler': scaler,
        'feature_columns': feature_columns
    }

if __name__ == "__main__":
    model = build_aaron_gordon_model()