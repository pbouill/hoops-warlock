#!/usr/bin/env python3
"""
Enhanced model using cached data from the first successful run.
Adds team context features without additional scraping.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

# Re-use the data building from gordon_real_model.py but with enhanced features
# Since we can't scrape right now, let's enhance the existing dataset

def build_enhanced_from_cache():
    """Build enhanced dataset using the same scraping as gordon_real_model.py
    but with additional engineered features."""
    
    # Import the working scraper
    import sys
    sys.path.insert(0, '.')
    from gordon_real_model import build_dataset
    
    # Build base dataset
    df, targets = build_dataset('gordoaa01', season_end=2025)
    
    print(f'Base dataset: {len(df)} games')
    
    # Add enhanced features
    # 1. Win streak
    df['WIN_STREAK'] = df['WON'].groupby((df['WON'] != df['WON'].shift()).cumsum()).cumcount() + 1
    df['WIN_STREAK'] = df['WIN_STREAK'] * df['WON']  # Negative for losses
    
    # 2. High minutes games in last 10
    df['HIGH_MIN_GAMES_R10'] = (df['MP'] > 20).shift(1).rolling(10, min_periods=1).sum()
    
    # 3. Minutes trend (accelerating/decelerating)
    df['MP_TREND'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP'].shift(1).rolling(10, min_periods=1).mean()
    
    # 4. Performance vs season average (relative)
    df['PTS_VS_AVG'] = df['PTS'].shift(1) - df['PTS_SEASON_AVG']
    df['MP_VS_AVG'] = df['MP'].shift(1) - df['MP_SEASON_AVG']
    
    # 5. Days since last 30+ min game
    high_min = df['MP'] >= 30
    df['DAYS_SINCE_HIGH'] = df.index.to_series().where(high_min).ffill().diff().fillna(0)
    
    # 6. Opponent encoding (categorical)
    df['OPP_CODE'] = df['OPP'].astype('category').cat.codes
    
    # 7. Point differential momentum (last 3 games avg)
    df['PT_DIFF_MOMENTUM'] = df['PT_DIFF'].shift(1).rolling(3, min_periods=1).mean()
    
    # 8. Home/away streak
    df['HOME_STREAK'] = df['IS_HOME'].groupby((df['IS_HOME'] != df['IS_HOME'].shift()).cumsum()).cumcount() + 1
    df['HOME_STREAK'] = df['HOME_STREAK'] * (df['IS_HOME'] * 2 - 1)  # Positive for home, negative for away
    
    print(f'Enhanced dataset: {len(df)} games, {len(df.columns)} columns')
    
    return df, targets


def validate_enhanced(df: pd.DataFrame, targets: list, min_train: int = 20):
    """Validate the enhanced model."""
    
    # Feature columns
    exclude = {'Date', 'Rk', 'Game Result', 'Result', 'Team', 'Opp', 'Unnamed: 1',
               'TEAM_PTS', 'OPP_PTS', 'WON', 'OPP_CODE'} | set(targets)
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, int, float)]
    
    print(f'\nFeatures ({len(feature_cols)}):')
    for c in feature_cols:
        print(f'  {c}')
    
    X = df[feature_cols].values
    
    results = {t: {'model': [], 'naive10': [], 'season_avg': [], 'last_game': []} for t in targets}
    
    for t in range(min_train, len(df)):
        X_train, y_train = X[:t], df[targets].iloc[:t].values
        X_test = X[t:t+1]
        row = df.iloc[t]
        past = df.iloc[:t]
        
        naive10 = past[targets].tail(10).mean().values
        season_avg = past[targets].mean().values
        last_game = past[targets].iloc[-1].values
        actual = row[targets].values.astype(float)
        
        model = MultiOutputRegressor(RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1))
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        
        for i, target in enumerate(targets):
            results[target]['model'].append(pred[i])
            results[target]['naive10'].append(naive10[i])
            results[target]['season_avg'].append(season_avg[i])
            results[target]['last_game'].append(last_game[i])
    
    # Print results
    print(f'\n{"Target":<10} {"MAE":>7} {"RMSE":>7} {"R2":>8} {"vs Naive10":>12} {"vs SeasonAvg":>13} {"vs LastGame":>12}')
    for target in targets:
        actual = df[targets].iloc[min_train:][target].values.astype(float)
        pred = np.array(results[target]['model'])
        naive = np.array(results[target]['naive10'])
        season = np.array(results[target]['season_avg'])
        last = np.array(results[target]['last_game'])
        
        mae = np.mean(np.abs(pred - actual))
        rmse = np.sqrt(np.mean((pred - actual) ** 2))
        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        naive_mae = np.mean(np.abs(naive - actual))
        season_mae = np.mean(np.abs(season - actual))
        last_mae = np.mean(np.abs(last - actual))
        
        imp_naive = (naive_mae - mae) / naive_mae * 100 if naive_mae > 0 else 0
        imp_season = (season_mae - mae) / season_mae * 100 if season_mae > 0 else 0
        imp_last = (last_mae - mae) / last_mae * 100 if last_mae > 0 else 0
        
        print(f'{target:<10} {mae:>7.2f} {rmse:>7.2f} {r2:>8.3f} {imp_naive:>+11.1f}% {imp_season:>+12.1f}% {imp_last:>+11.1f}%')
    
    # Feature importance
    print('\n--- Feature Importance (FANTASY target) ---')
    model = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X[:min_train+10], df['FANTASY'].iloc[:min_train+10].values)
    importances = sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1])
    for name, imp in importances[:20]:
        print(f'  {name:<25} {imp:.4f}')


if __name__ == '__main__':
    print('=' * 70)
    print('AARON GORDON ENHANCED MODEL — With Streaks & Momentum')
    print('=' * 70)
    
    df, targets = build_enhanced_from_cache()
    validate_enhanced(df, targets)
    
    print('\n' + '=' * 70)
    print('DONE')