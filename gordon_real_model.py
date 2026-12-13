#!/usr/bin/env python3
"""
Real data pipeline for Aaron Gordon prediction model.
Scrapes Basketball-Reference directly (with proper User-Agent),
builds a time-ordered dataset, trains models, and validates
against naive baselines with an expanding-window protocol.
"""

import re
import time
import requests
import numpy as np
import pandas as pd
from io import StringIO
from dataclasses import dataclass
from typing import Optional

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}

BR = 'https://www.basketball-reference.com'

# Standard fantasy scoring (5x5-ish): 1pt PTS + 1.2 REB + 1.5 AST + 3 STL + 3 BLK - 1 TOV
FANTASY_WEIGHTS = {'PTS': 1.0, 'TRB': 1.2, 'AST': 1.5, 'STL': 3.0, 'BLK': 3.0, 'TOV': -1.0}


def fetch(url: str, retries: int = 3) -> Optional[str]:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.text
            if r.status_code == 429:
                wait = 5 * (attempt + 1)
                print(f'  429 rate-limited, waiting {wait}s...')
                time.sleep(wait)
                continue
            print(f'  {url} -> {r.status_code}')
            return None
        except Exception as e:
            print(f'  {url} -> error: {e}')
            time.sleep(2)
    return None


def get_tables(html: str) -> list[pd.DataFrame]:
    try:
        return pd.read_html(StringIO(html))
    except Exception:
        return []


def scrape_player_gamelog(slug: str, season_end: int) -> Optional[pd.DataFrame]:
    """Scrape a player's regular-season game log for a season.
    season_end: the year of season end, e.g. 2025 for 2024-25.
    Returns DataFrame indexed by date with raw counting stats."""
    url = f'{BR}/players/{slug[0]}/{slug}/gamelog/{season_end}/'
    html = fetch(url)
    if not html:
        return None

    for table in get_tables(html):
        cols = [str(c).lower() for c in table.columns]
        if 'date' in cols and 'pts' in cols and table.shape[0] > 40:
            df = table.copy()
            df.columns = [str(c).strip() for c in df.columns]
            # Drop header/footer rows
            df = df[df['Date'].notna()]
            df = df[~df['Date'].astype(str).str.contains('Career|College|NBA|League', case=False, na=False)]
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df = df[df['Date'].notna()]
            # Drop repeated header rows (where Date parsed but other cols are strings like 'MP')
            df = df[~df['Date'].astype(str).str.contains('MP|FG|PTS|AST', case=False, na=False)]
            df = df.sort_values('Date').reset_index(drop=True)
            return df
    return None


def scrape_team_schedule(team: str, season_end: int) -> Optional[pd.DataFrame]:
    """Scrape team schedule/game log. Returns per-game rows with date, opponent, home/away, result."""
    url = f'{BR}/teams/{team.lower()}/{season_end}.html'
    html = fetch(url)
    if not html:
        return None

    for table in get_tables(html):
        cols = [str(c).lower() for c in table.columns]
        if 'date' in cols and any('pts' in c or 'winner' in c or 'otc' in c for c in cols):
            df = table.copy()
            df.columns = [str(c).strip() for c in df.columns]
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                df = df[df['Date'].notna()]
                df = df.sort_values('Date').reset_index(drop=True)
                return df
    return None


def parse_result(result_str: str) -> tuple[bool, int, int]:
    """Parse 'W, 137-123' or 'L, 117-142' or 'W, 127-125 (OT)' -> (won, team_pts, opp_pts)."""
    if not isinstance(result_str, str):
        return False, 0, 0
    m = re.match(r'([WL]),\s*(\d+)-(\d+)', result_str.strip())
    if not m:
        return False, 0, 0
    won = m.group(1) == 'W'
    a, b = int(m.group(2)), int(m.group(3))
    # BR Result column: team pts first, opp pts second (from team perspective)
    return won, a, b


def build_dataset(player_slug: str, season_end: int = 2025) -> pd.DataFrame:
    """Build the full modeling dataset for one player-season."""
    print(f'Scraping {player_slug} game log (season ending {season_end})...')
    games = scrape_player_gamelog(player_slug, season_end)
    if games is None or games.empty:
        raise RuntimeError('Failed to scrape player game log')

    print(f'  Got {len(games)} games')

    # Identify team from first non-null Team column
    team_col = 'Team' if 'Team' in games.columns else None
    if team_col is None:
        # Team may be in an unnamed column after Date
        for c in games.columns:
            if 'team' in str(c).lower():
                team_col = c
                break
    team = games[team_col].dropna().iloc[0] if team_col else None
    print(f'  Team: {team}')

    # Opponent: 'Opp' column, but home games have NaN in Opp with location blank
    # BR format: Opp column has value for away games; for home games the opponent is in a separate col or blank
    # Detect home/away via 'Unnamed' columns or game location markers
    # Simpler: use the 'Game Result' style — check for '@' prefix patterns
    # BR game logs: away games show '@ TEAM' in some column; home games show blank or team name
    # We'll parse from the raw HTML structure via the 'Game Location' if present
    # Fallback: use Result column pattern

    # Build features
    df = games.copy()

    # Numeric stat columns
    stat_cols = ['FG', 'FGA', '3P', '3PA', 'FT', 'FTA', 'ORB', 'DRB', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'PF', 'PTS']
    for c in stat_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
        else:
            df[c] = 0.0

    # MP is in MM:SS format — parse to decimal minutes
    if 'MP' in df.columns:
        def parse_mp(val):
            if not isinstance(val, str) or ':' not in val:
                return 0.0
            try:
                parts = val.split(':')
                return int(parts[0]) + int(parts[1]) / 60.0
            except (ValueError, IndexError):
                return 0.0
        df['MP'] = df['MP'].apply(parse_mp)
    else:
        df['MP'] = 0.0

    # Fantasy points
    df['FANTASY'] = sum(df[c] * w for c, w in FANTASY_WEIGHTS.items() if c in df.columns)

    # Days rest: days since previous game
    df['DAYS_REST'] = df['Date'].diff().dt.days.fillna(2).clip(lower=0)
    df['BACK_TO_BACK'] = (df['DAYS_REST'] <= 1).astype(int)

    # Game number in season (for season-progress features)
    df['GAME_NUM'] = range(1, len(df) + 1)
    df['SEASON_PCT'] = df['GAME_NUM'] / 82.0

    # Home/away detection: 'Unnamed: 5' column has '@' for away games
    loc_col = None
    for c in df.columns:
        if 'unnamed' in str(c).lower():
            loc_col = c
            break
    if loc_col and 'Opp' in df.columns:
        df['IS_HOME'] = (~df[loc_col].astype(str).str.strip().eq('@')).astype(int)
        df['OPP'] = df['Opp']
    elif 'Opp' in df.columns:
        df['IS_HOME'] = df['Opp'].isna().astype(int)
        df['OPP'] = df['Opp'].fillna(method='ffill')
    else:
        df['IS_HOME'] = 1
        df['OPP'] = 'UNK'

    # Win/loss and point differential from Result column
    if 'Result' in df.columns:
        parsed = df['Result'].apply(parse_result)
        df['WON'] = parsed.apply(lambda x: int(x[0]))
        df['TEAM_PTS'] = parsed.apply(lambda x: x[1])
        df['OPP_PTS'] = parsed.apply(lambda x: x[2])
        df['PT_DIFF'] = df['TEAM_PTS'] - df['OPP_PTS']
    else:
        df['WON'] = 0
        df['PT_DIFF'] = 0

    # Day of week
    df['DOW'] = df['Date'].dt.dayofweek

    # Rolling features (computed with shift to avoid leakage: only past games)
    for window in [5, 10]:
        for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
            df[f'{stat}_R{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()

    # Season averages up to (not including) current game
    for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
        df[f'{stat}_SEASON_AVG'] = df[stat].shift(1).expanding().mean()

    # Targets
    targets = ['MP', 'PTS', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'FANTASY']

    # Drop games with zero minutes (DNP)
    df = df[df['MP'] > 0].reset_index(drop=True)

    print(f'  Dataset: {len(df)} games, {len(df.columns)} columns')
    return df, targets


def make_features(row: pd.Series, feature_cols: list[str]) -> np.ndarray:
    """Convert a row to a feature vector."""
    vals = []
    for c in feature_cols:
        v = row.get(c, 0)
        if isinstance(v, (int, float, np.integer, np.floating)):
            vals.append(float(v))
        else:
            vals.append(0.0)
    return np.array(vals)


def expanding_window_validate(df: pd.DataFrame, targets: list[str],
                              feature_cols: list[str],
                              min_train: int = 20,
                              model_type: str = 'rf') -> dict:
    """Expanding-window time-series validation.
    For each test game t (from min_train onwards), train on games [0, t), test on t.
    Compare model vs 2-week naive (last 10 games avg) and season average."""

    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge

    X = np.array([make_features(row, feature_cols) for _, row in df.iterrows()])

    results = {t: {'model': [], 'naive10': [], 'season_avg': [], 'last_game': []} for t in targets}

    for t in range(min_train, len(df)):
        X_train, y_train_full = X[:t], df[targets].iloc[:t].values
        X_test = X[t:t+1]
        row = df.iloc[t]

        # Naive baselines from PAST games only
        past = df.iloc[:t]
        naive10 = past[targets].tail(10).mean().values
        season_avg = past[targets].mean().values
        last_game = past[targets].iloc[-1].values

        actual = row[targets].values.astype(float)

        # Train model on expanding window
        if model_type == 'rf':
            model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
        elif model_type == 'gb':
            from sklearn.ensemble import HistGradientBoostingRegressor
            from sklearn.multioutput import MultiOutputRegressor
            base = HistGradientBoostingRegressor(max_iter=100, max_depth=3, learning_rate=0.05, random_state=42)
            model = MultiOutputRegressor(base)
        else:
            from sklearn.impute import SimpleImputer
            from sklearn.pipeline import make_pipeline
            from sklearn.multioutput import MultiOutputRegressor as MOR
            model = MOR(make_pipeline(SimpleImputer(strategy='mean'), Ridge(alpha=1.0)))

        model.fit(X_train, y_train_full)
        pred = model.predict(X_test)[0]

        for i, target in enumerate(targets):
            results[target]['model'].append(pred[i])
            results[target]['naive10'].append(naive10[i])
            results[target]['season_avg'].append(season_avg[i])
            results[target]['last_game'].append(last_game[i])

    # Compute metrics
    metrics = {}
    for target in targets:
        actual = df[targets].iloc[min_train:][target].values.astype(float)
        m = {}
        for method in ['model', 'naive10', 'season_avg', 'last_game']:
            pred = np.array(results[target][method])
            mae = np.mean(np.abs(pred - actual))
            rmse = np.sqrt(np.mean((pred - actual) ** 2))
            ss_res = np.sum((actual - pred) ** 2)
            ss_tot = np.sum((actual - actual.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            m[method] = {'mae': mae, 'rmse': rmse, 'r2': r2}
        # Improvement of model over naive10
        m['model_vs_naive10_pct'] = (m['naive10']['mae'] - m['model']['mae']) / m['naive10']['mae'] * 100
        m['model_vs_season_pct'] = (m['season_avg']['mae'] - m['model']['mae']) / m['season_avg']['mae'] * 100
        metrics[target] = m

    return metrics


def main():
    print('=' * 70)
    print('AARON GORDON REAL DATA MODEL — Basketball-Reference')
    print('=' * 70)

    # Build dataset
    df, targets = build_dataset('gordoaa01', season_end=2025)

    # Feature columns: everything except dates, strings, targets, and leakage columns
    exclude = {'Date', 'Rk', 'Game Result', 'Result', 'Team', 'Opp', 'Unnamed: 1',
               'TEAM_PTS', 'OPP_PTS', 'WON'} | set(targets)
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, int, float)]

    print(f'\nFeature columns ({len(feature_cols)}): {feature_cols}')
    print(f'Targets: {targets}')
    print(f'Date range: {df["Date"].min().date()} to {df["Date"].max().date()}')

    # Validate with expanding window
    print('\n' + '=' * 70)
    print('EXPANDING-WINDOW VALIDATION (train on past, predict next game)')
    print('=' * 70)

    for model_type in ['rf', 'gb', 'ridge']:
        print(f'\n--- Model: {model_type.upper()} ---')
        metrics = expanding_window_validate(df, targets, feature_cols, min_train=20, model_type=model_type)

        print(f'{"Target":<10} {"MAE":>7} {"RMSE":>7} {"R2":>8} {"vs Naive10":>12} {"vs SeasonAvg":>13}')
        for target in ['MP', 'PTS', 'FANTASY']:
            m = metrics[target]
            print(f'{target:<10} {m["model"]["mae"]:>7.2f} {m["model"]["rmse"]:>7.2f} {m["model"]["r2"]:>8.3f} '
                  f'{m["model_vs_naive10_pct"]:>+11.1f}% {m["model_vs_season_pct"]:>+12.1f}%')

        # Baseline reference
        m = metrics['FANTASY']
        print(f'\n  Baselines (FANTASY): naive10 MAE={m["naive10"]["mae"]:.2f}, '
              f'season_avg MAE={m["season_avg"]["mae"]:.2f}, last_game MAE={m["last_game"]["mae"]:.2f}')

    print('\n' + '=' * 70)
    print('DONE')


if __name__ == '__main__':
    main()