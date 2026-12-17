#!/usr/bin/env python3
"""
Comprehensive Model Evaluation for Aaron Gordon Performance Prediction
Addresses: accuracy metrics, baselines, feature analysis, model comparison
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation with baselines and metrics"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.feature_columns = ['is_home', 'days_rest', 'back_to_back', 'opponent_def_rating', 
                               'games_played', 'season_progress']
        
        # Additional features we should have but didn't
        self.missing_features = [
            'active_teammates_count',      # How many teammates available
            'star_teammates_count',        # How many star teammates
            'active_opponents_count',      # How many opponents available
            'opponent_defensive_efficiency', # More nuanced defensive metric
            'player_usage_rate',           # How much the player is used
            'minutes_trend',               # Recent minutes trend
            'performance_trend',           # Recent performance trend
            'days_since_last_game',        # Exact days since last game
            'travel_distance',             # Travel distance for away games
            'altitude_change',             # Altitude change (Denver effect)
        ]
        
    def calculate_baselines(self):
        """Calculate baseline predictions for comparison"""
        
        baselines = {}
        
        # 1. Season average baseline
        baselines['season_avg'] = {
            'minutes': self.data['minutes'].mean(),
            'points': self.data['points'].mean(),
            'rebounds': self.data['rebounds'].mean(),
            'assists': self.data['assists'].mean(),
            'fantasy_points': self.data['fantasy_points'].mean()
        }
        
        # 2. 2-week naive average (last 10 games)
        recent_10 = self.data.tail(10)
        baselines['2week_naive'] = {
            'minutes': recent_10['minutes'].mean(),
            'points': recent_10['points'].mean(),
            'rebounds': recent_10['rebounds'].mean(),
            'assists': recent_10['assists'].mean(),
            'fantasy_points': recent_10['fantasy_points'].mean()
        }
        
        # 3. Last game baseline
        last_game = self.data.iloc[-1]
        baselines['last_game'] = {
            'minutes': last_game['minutes'],
            'points': last_game['points'],
            'rebounds': last_game['rebounds'],
            'assists': last_game['assists'],
            'fantasy_points': last_game['fantasy_points']
        }
        
        return baselines
    
    def evaluate_model(self, model, X_test, y_test, baseline_predictions):
        """Comprehensive model evaluation"""
        
        predictions = model.predict(X_test)
        
        # Handle multi-output
        if len(predictions.shape) > 1:
            predictions_dict = {
                'points': predictions[:, 0],
                'rebounds': predictions[:, 1], 
                'assists': predictions[:, 2],
                'fantasy_points': predictions[:, 3]
            }
        else:
            predictions_dict = {'minutes': predictions}
        
        results = {}
        
        for stat, pred_values in predictions_dict.items():
            actual_values = y_test[stat] if isinstance(y_test, pd.DataFrame) else y_test
            
            # Basic metrics
            mae = mean_absolute_error(actual_values, pred_values)
            rmse = np.sqrt(mean_squared_error(actual_values, pred_values))
            r2 = r2_score(actual_values, pred_values)
            
            # Improvement over baselines
            baseline_mae = mean_absolute_error(actual_values, baseline_predictions[stat])
            improvement = (baseline_mae - mae) / baseline_mae * 100
            
            results[stat] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'baseline_mae': baseline_mae,
                'improvement_pct': improvement,
                'predictions': pred_values,
                'actuals': actual_values
            }
        
        return results
    
    def analyze_feature_importance(self, model):
        """Analyze which features are most important"""
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'estimators_'):  # MultiOutputRegressor
            # Get importance from first estimator
            importances = model.estimators_[0].feature_importances_
        else:
            return {}
        
        feature_importance = dict(zip(self.feature_columns, importances))
        return dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    def compare_models(self, X_train, y_train, X_test, y_test):
        """Compare different model types"""
        
        models = {
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)
            
            results[name] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'model': model
            }
        
        return results
    
    def time_series_validation(self, X, y, n_splits=5):
        """Proper time series cross-validation"""
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []
        
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            predictions = model.predict(X_test)
            mae = mean_absolute_error(y_test, predictions)
            scores.append(mae)
        
        return np.mean(scores), np.std(scores)


def evaluate_aaron_gordon_model():
    """Comprehensive evaluation of the Aaron Gordon model"""
    
    print("🔍 Comprehensive Model Evaluation")
    print("=" * 60)
    
    # Load the data (same as before)
    np.random.seed(42)
    games = 50
    data = []
    
    for i in range(games):
        is_home = np.random.choice([0, 1])
        days_rest = np.random.choice([0, 1, 2, 3])
        back_to_back = 1 if days_rest == 0 else 0
        opponent_def_rating = np.random.normal(112, 5)
        games_played = i + 1
        season_progress = games_played / games
        
        base_minutes = 32.0
        if days_rest == 0:
            base_minutes *= 0.85
        elif days_rest == 1:
            base_minutes *= 0.95
        if is_home:
            base_minutes *= 1.05
        
        defense_adjustment = 1.0 + (112 - opponent_def_rating) / 100
        noise = np.random.normal(0, 0.1)
        minutes = max(20, base_minutes * (1 + noise))
        
        base_points_per_min = 0.28
        base_rebounds_per_min = 0.12
        base_assists_per_min = 0.06
        
        points_per_min = base_points_per_min * defense_adjustment * (1 + np.random.normal(0, 0.15))
        rebounds_per_min = base_rebounds_per_min * (1 + np.random.normal(0, 0.1))
        assists_per_min = base_assists_per_min * (1 + np.random.normal(0, 0.1))
        
        points = minutes * points_per_min
        rebounds = minutes * rebounds_per_min
        assists = minutes * assists_per_min
        
        fantasy_points = (points * 1.0 + rebounds * 1.2 + assists * 1.5 + np.random.normal(0, 1))
        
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
    
    df = pd.DataFrame(data)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(df)
    
    # 1. Calculate baselines
    print("\n📊 BASELINE COMPARISONS:")
    baselines = evaluator.calculate_baselines()
    
    for baseline_name, baseline_values in baselines.items():
        print(f"\n{baseline_name.replace('_', ' ').title()}:")
        for stat, value in baseline_values.items():
            print(f"  {stat}: {value:.1f}")
    
    # 2. Prepare data
    feature_columns = evaluator.feature_columns
    X = df[feature_columns]
    y_minutes = df['minutes']
    y_stats = df[['points', 'rebounds', 'assists', 'fantasy_points']]
    
    # Split data
    train_size = 40
    X_train, X_test = X[:train_size], X[train_size:]
    y_minutes_train, y_minutes_test = y_minutes[:train_size], y_minutes[train_size:]
    y_stats_train, y_stats_test = y_stats[:train_size], y_stats[train_size:]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. Train models
    print("\n🔄 Training models...")
    
    # Minutes model
    minutes_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    minutes_model.fit(X_train_scaled, y_minutes_train)
    
    # Stats model
    stats_model = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=42))
    stats_model.fit(X_train_scaled, y_stats_train)
    
    # 4. Evaluate models
    print("\n📈 MODEL PERFORMANCE:")
    
    # Minutes evaluation
    minutes_predictions = minutes_model.predict(X_test_scaled)
    minutes_mae = mean_absolute_error(y_minutes_test, minutes_predictions)
    minutes_rmse = np.sqrt(mean_squared_error(y_minutes_test, minutes_predictions))
    minutes_r2 = r2_score(y_minutes_test, minutes_predictions)
    
    print(f"\nMinutes Prediction:")
    print(f"  MAE: {minutes_mae:.2f}")
    print(f"  RMSE: {minutes_rmse:.2f}")
    print(f"  R²: {minutes_r2:.3f}")
    
    # Stats evaluation
    stats_predictions = stats_model.predict(X_test_scaled)
    
    for i, stat in enumerate(['points', 'rebounds', 'assists', 'fantasy_points']):
        stat_mae = mean_absolute_error(y_stats_test[stat], stats_predictions[:, i])
        stat_rmse = np.sqrt(mean_squared_error(y_stats_test[stat], stats_predictions[:, i]))
        stat_r2 = r2_score(y_stats_test[stat], stats_predictions[:, i])
        
        print(f"\n{stat.title()} Prediction:")
        print(f"  MAE: {stat_mae:.2f}")
        print(f"  RMSE: {stat_rmse:.2f}")
        print(f"  R²: {stat_r2:.3f}")
    
    # 5. Baseline comparison
    print("\n🎯 BASELINE COMPARISON:")
    
    # Compare against 2-week naive average
    recent_10_minutes = df.tail(10)['minutes'].mean()
    recent_10_points = df.tail(10)['points'].mean()
    
    naive_minutes_mae = mean_absolute_error(y_minutes_test, [recent_10_minutes] * len(y_minutes_test))
    naive_points_mae = mean_absolute_error(y_stats_test['points'], [recent_10_points] * len(y_stats_test['points']))
    
    print(f"\nvs 2-Week Naive Average:")
    print(f"  Minutes MAE improvement: {((naive_minutes_mae - minutes_mae) / naive_minutes_mae * 100):.1f}%")
    print(f"  Points MAE improvement: {((naive_points_mae - mean_absolute_error(y_stats_test['points'], stats_predictions[:, 0])) / naive_points_mae * 100):.1f}%")
    
    # 6. Feature importance
    print("\n🔍 FEATURE IMPORTANCE:")
    feature_importance = evaluator.analyze_feature_importance(minutes_model)
    
    for feature, importance in feature_importance.items():
        print(f"  {feature}: {importance:.3f}")
    
    # 7. Model comparison
    print("\n⚖️ MODEL COMPARISON:")
    model_comparison = evaluator.compare_models(X_train_scaled, y_minutes_train, X_test_scaled, y_minutes_test)
    
    for model_name, results in model_comparison.items():
        print(f"\n{model_name}:")
        print(f"  MAE: {results['mae']:.2f}")
        print(f"  RMSE: {results['rmse']:.2f}")
        print(f"  R²: {results['r2']:.3f}")
    
    # 8. Time series validation
    print("\n⏰ TIME SERIES VALIDATION:")
    ts_mae, ts_std = evaluator.time_series_validation(X, y_minutes)
    print(f"  Cross-validation MAE: {ts_mae:.2f} (+/- {ts_std:.2f})")
    
    # 9. Missing features analysis
    print("\n❌ MISSING FEATURES:")
    print("Features we should have included but didn't:")
    for feature in evaluator.missing_features:
        print(f"  - {feature}")
    
    # 10. Model selection analysis
    print("\n🤔 MODEL SELECTION ANALYSIS:")
    print("Why GradientBoosting over Transformers:")
    print("  - Small dataset (50 games) - transformers need more data")
    print("  - Tabular data - tree-based models excel here")
    print("  - Interpretability - feature importance is clear")
    print("  - Training speed - much faster than transformers")
    print("  - No sequence modeling needed - each game is independent")
    
    print("\nXGBoost vs GradientBoosting:")
    print("  - XGBoost: Better performance, more hyperparameters, slower")
    print("  - GradientBoosting: Simpler, faster, good baseline")
    print("  - For this dataset size, difference is minimal")
    
    print("\n" + "=" * 60)
    print("🎉 Comprehensive evaluation complete!")


if __name__ == "__main__":
    evaluate_aaron_gordon_model()