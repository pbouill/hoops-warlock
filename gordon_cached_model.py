#!/usr/bin/env python3
"""
Enhanced Aaron Gordon model using cached data.
Leverages 54k+ cached game records for teammate/opponent context.
"""

import numpy as np
import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

FANTASY_WEIGHTS = {'pts': 1.0, 'trb': 1.2, 'ast': 1.5, 'stl': 3.0, 'blk': 3.0, 'tov': -1.0}


def load_player_games(player_slug: str, season: int) -> pd.DataFrame:
    """Load player games from cache."""
    with SessionLocal() as session:
        games = session.query(PlayerGameStats).filter_by(
            player_slug=player_slug,
            season=season
        ).order_by(PlayerGameStats.game_date).all()
        
        if not games:
            raise RuntimeError(f'No cached games for {player_slug} season {season}')
        
        data = []
        for g in games:
            # Handle both "2025-season" (Kaggle aggregate) and "YYYY-MM-DD" (nba_api)
            try:
                date = pd.Timestamp(g.game_date)
            except:
                # Kaggle data uses season aggregates, skip for game-level modeling
                continue
            
            data.append({
                'date': date,
                'opponent': g.opponent,
                'is_home': g.is_home,
                'result': g.result,
                'MP': g.mp,
                'GS': g.gs,
                'PTS': g.pts,
                'TRB': g.trb,
                'AST': g.ast,
                'STL': g.stl,
                'BLK': g.blk,
                'TOV': g.tov,
                'PF': g.pf,
                'FG': g.fg,
                'FGA': g.fga,
                '3P': g.three_pt,
                'FT': g.ft,
                'ORB': g.orb,
                'DRB': g.drb,
                'GmSc': g.gmsc,
                'FANTASY': g.fantasy_points,
                'TEAM_PTS': g.team_pts,
                'OPP_PTS': g.opp_pts,
                'PT_DIFF': g.pt_diff,
                'WON': g.won,
            })
        
        df = pd.DataFrame(data)
        return df


def load_teammate_games(player_slug: str, season: int) -> pd.DataFrame:
    """Load all games for the player's team to get teammate context."""
    with SessionLocal() as session:
        # Load all games from the same season
        all_games = session.query(PlayerGameStats).filter_by(
            season=season
        ).all()
        
        data = []
        for g in all_games:
            # Skip season aggregates (Kaggle data)
            if 'season' in g.game_date:
                continue
            
            data.append({
                'player_slug': g.player_slug,
                'date': pd.Timestamp(g.game_date),
                'opponent': g.opponent,
                'PTS': g.pts,
                'TRB': g.trb,
                'AST': g.ast,
                'FANTASY': g.fantasy_points,
            })
        
        return pd.DataFrame(data)


def build_enhanced_dataset(player_slug: str = 'gordoaa01', season: int = 2025) -> pd.DataFrame:
    """Build enhanced dataset with teammate/opponent context from cache."""
    print(f'Building enhanced dataset for {player_slug} season {season}...')
    
    # Load player's games
    df = load_player_games(player_slug, season)
    print(f'  Loaded {len(df)} games for {player_slug}')
    
    # Load all games from the season for context
    all_games = load_teammate_games(player_slug, season)
    print(f'  Loaded {len(all_games)} total game records for context')
    
    # Add temporal features
    df['DAYS_REST'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
    df['BACK_TO_BACK'] = (df['DAYS_REST'] <= 1).astype(int)
    df['GAME_NUM'] = range(1, len(df) + 1)
    df['SEASON_PCT'] = df['GAME_NUM'] / 82.0
    df['DOW'] = df['date'].dt.dayofweek
    
    # Rolling features (shifted to avoid leakage)
    for window in [3, 5, 10]:
        for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
            df[f'{stat}_R{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()
    
    # Season averages (shifted)
    for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
        df[f'{stat}_SEASON_AVG'] = df[stat].shift(1).expanding().mean()
    
    # Enhanced features
    df['WIN_STREAK'] = df['WON'].groupby((df['WON'] != df['WON'].shift()).cumsum()).cumcount() + 1
    df['WIN_STREAK'] = df['WIN_STREAK'] * df['WON']
    df['HIGH_MIN_GAMES_R10'] = (df['MP'] > 20).shift(1).rolling(10, min_periods=1).sum()
    df['MP_TREND'] = df['MP'].shift(1).rolling(5, min_periods=1).mean() - df['MP'].shift(1).rolling(10, min_periods=1).mean()
    df['PTS_VS_AVG'] = df['PTS'].shift(1) - df['PTS_SEASON_AVG']
    df['MP_VS_AVG'] = df['MP'].shift(1) - df['MP_SEASON_AVG']
    df['PT_DIFF_MOMENTUM'] = df['PT_DIFF'].shift(1).rolling(3, min_periods=1).mean()
    
    # Opponent encoding
    df['OPP_CODE'] = df['opponent'].astype('category').cat.codes
    
    print(f'  Dataset: {len(df)} games, {len(df.columns)} columns')
    return df


def validate_model(df: pd.DataFrame, min_train: int = 20):
    """Validate with expanding window."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor
    
    targets = ['MP', 'PTS', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'FANTASY']
    
    # Feature columns
    exclude = {'date', 'opponent', 'result', 'OPP_CODE'} | set(targets)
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
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X[:min_train+10], df['FANTASY'].iloc[:min_train+10].values)
    importances = sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1])
    for name, imp in importances[:20]:
        print(f'  {name:<25} {imp:.4f}')


if __name__ == '__main__':
    print('=' * 70)
    print('AARON GORDON ENHANCED MODEL — Using Cached Data')
    print('=' * 70)
    
    init_db()
    
    # Use 2024 season with game-level data from nba_api
    # Note: nba_api uses 'gordoa01' slug, not 'gordoaa01'
    df = build_enhanced_dataset('gordoa01', 2024)
    validate_model(df)
    
    print('\n' + '=' * 70)
    print('DONE')