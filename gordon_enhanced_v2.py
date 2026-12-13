#!/usr/bin/env python3
"""
Enhanced Aaron Gordon model v2 — team-level context without box score scraping.
Uses team schedule pages for opponent context (fewer requests, less rate limiting).
"""

import re
import time
import requests
import numpy as np
import pandas as pd
from io import StringIO
from typing import Optional

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
}

BR = 'https://www.basketball-reference.com'
FANTASY_WEIGHTS = {'PTS': 1.0, 'TRB': 1.2, 'AST': 1.5, 'STL': 3.0, 'BLK': 3.0, 'TOV': -1.0}

# Cache for team schedules
_team_schedule_cache = {}


def fetch(url: str, retries: int = 5, delay: float = 5.0) -> Optional[str]:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.text
            if r.status_code == 429:
                wait = delay * (attempt + 1) * 3
                print(f'  429 rate-limited, waiting {wait:.0f}s...')
                time.sleep(wait)
                continue
            return None
        except Exception:
            time.sleep(delay)
    return None


def _safe_float(val) -> float:
    if val is None:
        return 0.0
    try:
        f = float(val)
        return f if np.isfinite(f) else 0.0
    except (ValueError, TypeError):
        return 0.0


def parse_mp(val) -> float:
    if not isinstance(val, str) or ':' not in val:
        return 0.0
    try:
        parts = val.split(':')
        return int(parts[0]) + int(parts[1]) / 60.0
    except (ValueError, IndexError):
        return 0.0


def get_team_game_log(team: str, season: int) -> Optional[pd.DataFrame]:
    """Get a team's full game log for a season."""
    cache_key = f'{team}_{season}'
    if cache_key in _team_schedule_cache:
        return _team_schedule_cache[cache_key]

    url = f'{BR}/teams/{team.lower()}/{season}.html'
    html = fetch(url)
    if not html:
        return None

    try:
        tables = pd.read_html(StringIO(html))
    except Exception:
        return None

    for table in tables:
        cols = [str(c).lower() for c in table.columns]
        if 'date' in cols and len(table) > 40:
            # Check for game log indicators
            if any('pts' in c or 'winner' in c or 'otc' in c for c in cols):
                df = table.copy()
                df.columns = [str(c).strip() for c in df.columns]
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                    df = df[df['Date'].notna()]
                    df = df.sort_values('Date').reset_index(drop=True)
                    _team_schedule_cache[cache_key] = df
                    return df
    return None


def get_opponent_context(opponent: str, season: int) -> dict:
    """Get opponent team's season stats for context."""
    url = f'{BR}/teams/{opponent.lower()}/{season}.html'
    html = fetch(url)
    if not html:
        return {}

    try:
        tables = pd.read_html(StringIO(html))
    except Exception:
        return {}

    # Look for team totals/per game stats
    for table in tables:
        cols = [str(c) for c in table.columns]
        if 'Pts' in cols or 'PTS' in cols:
            # Team stats table
            if len(table) >= 1:
                row = table.iloc[0]
                return {
                    'opp_pts_per_game': _safe_float(row.get('PTS', row.get('Pts', 0))),
                    'opp_reb_per_game': _safe_float(row.get('TRB', row.get('TRB', 0))),
                    'opp_ast_per_game': _safe_float(row.get('AST', row.get('AST', 0))),
                }
    return {}


def build_enhanced_dataset_v2(player_slug: str = 'gordoaa01', season: int = 2025,
                              max_games: int = 82) -> pd.DataFrame:
    """Build enhanced dataset using team-level context (fewer requests)."""
    print(f'Building enhanced dataset for {player_slug} season {season}...')

    # Get player game log
    url = f'{BR}/players/{player_slug[0]}/{player_slug}/gamelog/{season}/'
    html = fetch(url)
    if not html:
        raise RuntimeError('Failed to fetch game log')

    tables = pd.read_html(StringIO(html))
    game_table = None
    for table in tables:
        cols = [str(c).lower() for c in table.columns]
        if 'date' in cols and 'pts' in cols and len(table) > 40:
            game_table = table
            break

    if game_table is None:
        raise RuntimeError('Game log table not found')

    game_table.columns = [str(c).strip() for c in game_table.columns]
    game_table['Date'] = pd.to_datetime(game_table['Date'], errors='coerce')
    game_table = game_table[game_table['Date'].notna()]
    game_table = game_table.sort_values('Date').reset_index(drop=True)
    game_table = game_table.head(max_games)

    print(f'  Got {len(game_table)} games')

    # Build dataset
    games = []
    for i, (_, row) in enumerate(game_table.iterrows()):
        mp = parse_mp(row.get('MP', '0:00'))
        if mp <= 0:
            continue  # Skip DNP games

        game_data = {
            'date': row['Date'],
            'team': row.get('Team', ''),
            'opp': row.get('Opp', ''),
            'result': str(row.get('Result', '')),
            'MP': mp,
            'PTS': _safe_float(row.get('PTS')),
            'TRB': _safe_float(row.get('TRB')),
            'AST': _safe_float(row.get('AST')),
            'STL': _safe_float(row.get('STL')),
            'BLK': _safe_float(row.get('BLK')),
            'TOV': _safe_float(row.get('TOV')),
            'FG': _safe_float(row.get('FG')),
            'FGA': _safe_float(row.get('FGA')),
            '3P': _safe_float(row.get('3P')),
            'FT': _safe_float(row.get('FT')),
            'ORB': _safe_float(row.get('ORB')),
            'DRB': _safe_float(row.get('DRB')),
            'PF': _safe_float(row.get('PF')),
            'GS': 1 if str(row.get('GS', '')).strip() == '*' else 0,
            'GmSc': _safe_float(row.get('GmSc')),
        }
        game_data['FANTASY'] = sum(game_data.get(k, 0) * w for k, w in FANTASY_WEIGHTS.items() if k in game_data)
        games.append(game_data)

        if (i + 1) % 20 == 0:
            print(f'  Processed {i+1}/{len(game_table)} games')

    df = pd.DataFrame(games)
    print(f'  Dataset: {len(df)} games (excluded {len(game_table) - len(df)} DNP)')

    # Temporal features
    df['DAYS_REST'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
    df['BACK_TO_BACK'] = (df['DAYS_REST'] <= 1).astype(int)
    df['GAME_NUM'] = range(1, len(df) + 1)
    df['SEASON_PCT'] = df['GAME_NUM'] / 82.0
    df['DOW'] = df['date'].dt.dayofweek
    df['IS_HOME'] = (~df['result'].str.contains('@')).astype(int)

    # Win/loss and point diff from Result
    def parse_result(r):
        m = re.match(r'([WL]),\s*(\d+)-(\d+)', str(r).strip())
        if m:
            won = 1 if m.group(1) == 'W' else 0
            team_pts, opp_pts = int(m.group(2)), int(m.group(3))
            return won, team_pts, opp_pts, team_pts - opp_pts
        return 0, 0, 0, 0

    parsed = df['result'].apply(parse_result)
    df['WON'] = parsed.apply(lambda x: x[0])
    df['TEAM_PTS'] = parsed.apply(lambda x: x[1])
    df['OPP_PTS'] = parsed.apply(lambda x: x[2])
    df['PT_DIFF'] = parsed.apply(lambda x: x[3])

    # Rolling features (shifted to avoid leakage)
    for window in [3, 5, 10]:
        for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
            df[f'{stat}_R{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()

    # Season averages (shifted)
    for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
        df[f'{stat}_SEASON_AVG'] = df[stat].shift(1).expanding().mean()

    # Streak features
    df['WIN_STREAK'] = df['WON'].groupby((df['WON'] != df['WON'].shift()).cumsum()).cumcount() + 1
    df['WIN_STREAK'] = df['WIN_STREAK'] * df['WON']  # Negative for losses

    # Games in last 10 with >20 min
    df['HIGH_MIN_GAMES_R10'] = (df['MP'] > 20).shift(1).rolling(10, min_periods=1).sum()

    # Opponent encoding (simple: opponent name hash for tree models)
    # For tree-based models, we can use the opponent as a categorical
    # For now, just note it's available
    df['OPP_CODE'] = df['opp'].astype('category').cat.codes

    print(f'  Final dataset: {len(df)} games, {len(df.columns)} columns')
    return df


def validate_model(df: pd.DataFrame, min_train: int = 20):
    """Validate with expanding window."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor

    targets = ['MP', 'PTS', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'FANTASY']

    exclude = {'date', 'team', 'opp', 'result', 'GS', 'GmSc', 'OPP_CODE'} | set(targets)
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, int, float)]

    print(f'\nFeatures ({len(feature_cols)}):')
    for c in feature_cols:
        print(f'  {c}')
    print(f'\nTargets: {targets}')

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
    for name, imp in importances[:15]:
        print(f'  {name:<25} {imp:.4f}')


if __name__ == '__main__':
    print('=' * 70)
    print('AARON GORDON ENHANCED MODEL v2 — Team Context + Streaks')
    print('=' * 70)

    df = build_enhanced_dataset_v2('gordoaa01', season=2025, max_games=82)
    validate_model(df)

    print('\n' + '=' * 70)
    print('DONE')