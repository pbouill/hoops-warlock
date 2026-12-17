#!/usr/bin/env python3
"""
Enhanced Aaron Gordon model with teammate/opponent context.
Scrapes box scores for each game to get full roster context.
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
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
}

BR = 'https://www.basketball-reference.com'
FANTASY_WEIGHTS = {'PTS': 1.0, 'TRB': 1.2, 'AST': 1.5, 'STL': 3.0, 'BLK': 3.0, 'TOV': -1.0}


def fetch(url: str, retries: int = 3) -> Optional[str]:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.text
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(2)
    return None


def parse_mp(val) -> float:
    """Parse MM:SS to decimal minutes."""
    if not isinstance(val, str) or ':' not in val:
        return 0.0
    try:
        parts = val.split(':')
        return int(parts[0]) + int(parts[1]) / 60.0
    except (ValueError, IndexError):
        return 0.0


def _safe_float(val) -> float:
    """Safely convert to float, handling 'Inactive', NaN, etc."""
    if val is None:
        return 0.0
    try:
        f = float(val)
        return f if np.isfinite(f) else 0.0
    except (ValueError, TypeError):
        return 0.0


def get_box_score(game_url: str) -> Optional[dict]:
    """Scrape a box score page and return structured data for both teams."""
    html = fetch(game_url)
    if not html:
        return None

    try:
        tables = pd.read_html(StringIO(html))
    except Exception:
        return None

    # Find the full box score table (not per-quarter)
    # Table 0 is typically the full game basic box score for team 1
    # Table 8 is typically the full game basic box score for team 2
    # We need to identify which is which

    result = {'teams': []}

    # Look for tables with player names and full-game stats
    for table in tables:
        cols = [str(c) for c in table.columns]
        # Full game tables have 'MP' as a direct column (not multi-level)
        if len(table) >= 8 and 'MP' in cols and 'PTS' in cols:
            # Check if this looks like a full game (not per-quarter)
            # Full game MP values are typically > 20 minutes for starters
            mp_vals = table['MP'].apply(parse_mp)
            if mp_vals.max() > 20:  # Full game, not quarter
                players = []
                for _, row in table.iterrows():
                    name = row.iloc[0]  # First column is player name
                    if not isinstance(name, str) or name.strip() == '':
                        continue
                    if 'Team' in name or 'Total' in name:
                        continue

                    stats = {
                        'name': name.strip(),
                        'MP': parse_mp(row.get('MP', '0:00')),
                        'PTS': float(row.get('PTS', 0) or 0),
                        'TRB': float(row.get('TRB', 0) or 0),
                        'AST': float(row.get('AST', 0) or 0),
                        'STL': float(row.get('STL', 0) or 0),
                        'BLK': float(row.get('BLK', 0) or 0),
                        'TOV': float(row.get('TOV', 0) or 0),
                        'FG': float(row.get('FG', 0) or 0),
                        'FGA': float(row.get('FGA', 0) or 0),
                        '3P': float(row.get('3P', 0) or 0),
                        'FT': float(row.get('FT', 0) or 0),
                        'ORB': float(row.get('ORB', 0) or 0),
                        'DRB': float(row.get('DRB', 0) or 0),
                        'PF': float(row.get('PF', 0) or 0),
                    }
                    stats['FANTASY'] = sum(stats.get(k, 0) * w for k, w in FANTASY_WEIGHTS.items() if k in stats)
                    players.append(stats)

                if players:
                    result['teams'].append(players)

    if len(result['teams']) < 2:
        return None

    return result


def get_game_log_with_box_scores(player_slug: str, season: int, max_games: int = 82) -> list[dict]:
    """Get player game log and scrape box scores for teammate/opponent context."""
    url = f'{BR}/players/{player_slug[0]}/{player_slug}/gamelog/{season}/'
    html = fetch(url)
    if not html:
        return []

    tables = pd.read_html(StringIO(html))

    # Find the game log table (large table with Date, PTS columns)
    game_table = None
    for table in tables:
        cols = [str(c).lower() for c in table.columns]
        if 'date' in cols and 'pts' in cols and len(table) > 40:
            game_table = table
            break

    if game_table is None:
        return []

    game_table.columns = [str(c).strip() for c in game_table.columns]
    game_table['Date'] = pd.to_datetime(game_table['Date'], errors='coerce')
    game_table = game_table[game_table['Date'].notna()]
    game_table = game_table.sort_values('Date').reset_index(drop=True)

    # Get box score links from the HTML
    box_links = re.findall(r'href="(/boxscores/[^"]+)"', html)
    # Filter to unique game URLs for this season
    season_prefix = str(season)
    box_links = [l for l in box_links if season_prefix[:4] in l or str(season - 1)[-2:] in l]
    box_links = list(dict.fromkeys(box_links))  # dedupe, preserve order

    print(f'  Found {len(game_table)} games, {len(box_links)} box score links')

    games = []
    for i, (_, row) in enumerate(game_table.iterrows()):
        if i >= max_games:
            break

        game_data = {
            'date': row['Date'],
            'team': row.get('Team', ''),
            'opp': row.get('Opp', ''),
            'result': row.get('Result', ''),
            'MP': parse_mp(row.get('MP', '0:00')),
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
            'GS': row.get('GS', ''),
            'GmSc': _safe_float(row.get('GmSc')),
        }
        game_data['FANTASY'] = sum(game_data.get(k, 0) * w for k, w in FANTASY_WEIGHTS.items() if k in game_data)

        # Try to get box score for this game
        if i < len(box_links):
            box_url = f'{BR}{box_links[i]}'
            box_data = get_box_score(box_url)
            if box_data and len(box_data['teams']) >= 2:
                # Identify which team is ours
                team_name = game_data['team']
                our_team_players = None
                opp_team_players = None

                for team_players in box_data['teams']:
                    # Check if our player is in this team
                    player_names = [p['name'] for p in team_players]
                    # Aaron Gordon or any player from our team
                    if any('Gordon' in n or 'Murray' in n or 'Joki' in n for n in player_names):
                        # Check if this is our team by looking for our player
                        if any(game_data.get('team', '') in str(p.get('name', '')) for p in team_players):
                            our_team_players = team_players
                        else:
                            opp_team_players = team_players

                # Simpler: first team with our player name
                target_name = 'Gordon'  # For Aaron Gordon
                for team_players in box_data['teams']:
                    if any(target_name in p['name'] for p in team_players):
                        our_team_players = team_players
                    else:
                        opp_team_players = team_players

                if our_team_players and opp_team_players:
                    # Teammate stats (exclude target player)
                    teammates = [p for p in our_team_players if target_name not in p['name']]
                    game_data['teammate_pts_avg'] = np.mean([p['PTS'] for p in teammates]) if teammates else 0
                    game_data['teammate_reb_avg'] = np.mean([p['TRB'] for p in teammates]) if teammates else 0
                    game_data['teammate_ast_avg'] = np.mean([p['AST'] for p in teammates]) if teammates else 0
                    game_data['teammate_fantasy_avg'] = np.mean([p['FANTASY'] for p in teammates]) if teammates else 0
                    game_data['teammate_count'] = len(teammates)
                    game_data['teammate_total_pts'] = sum(p['PTS'] for p in teammates)
                    game_data['teammate_total_fantasy'] = sum(p['FANTASY'] for p in teammates)

                    # Opponent stats
                    opponents = opp_team_players
                    game_data['opp_pts_avg'] = np.mean([p['PTS'] for p in opponents]) if opponents else 0
                    game_data['opp_reb_avg'] = np.mean([p['TRB'] for p in opponents]) if opponents else 0
                    game_data['opp_ast_avg'] = np.mean([p['AST'] for p in opponents]) if opponents else 0
                    game_data['opp_fantasy_avg'] = np.mean([p['FANTASY'] for p in opponents]) if opponents else 0
                    game_data['opp_count'] = len(opponents)
                    game_data['opp_total_pts'] = sum(p['PTS'] for p in opponents)

                    # Star power comparison
                    our_stars = sorted([p['FANTASY'] for p in our_team_players], reverse=True)[:3]
                    opp_stars = sorted([p['FANTASY'] for p in opp_team_players], reverse=True)[:3]
                    game_data['our_star_power'] = sum(our_stars)
                    game_data['opp_star_power'] = sum(opp_stars)
                    game_data['star_advantage'] = game_data['our_star_power'] - game_data['opp_star_power']

        games.append(game_data)

        # Rate limit
        if i % 10 == 9:
            time.sleep(1)

    return games


def build_enhanced_dataset(player_slug: str = 'gordoaa01', season: int = 2025,
                           max_games: int = 50) -> pd.DataFrame:
    """Build enhanced dataset with teammate/opponent context."""
    print(f'Scraping {player_slug} with box scores (season {season}, {max_games} games)...')

    games = get_game_log_with_box_scores(player_slug, season, max_games)
    if not games:
        raise RuntimeError('Failed to collect game data')

    df = pd.DataFrame(games)
    print(f'  Collected {len(df)} games')

    # Filter to games with minutes
    df = df[df['MP'] > 0].reset_index(drop=True)

    # Add temporal features
    df['DAYS_REST'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
    df['BACK_TO_BACK'] = (df['DAYS_REST'] <= 1).astype(int)
    df['GAME_NUM'] = range(1, len(df) + 1)
    df['SEASON_PCT'] = df['GAME_NUM'] / 82.0
    df['DOW'] = df['date'].dt.dayofweek

    # Home/away from result or opp column
    df['IS_HOME'] = (~df['result'].astype(str).str.contains('@')).astype(int)

    # Rolling features (shifted to avoid leakage)
    for window in [5, 10]:
        for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
            df[f'{stat}_R{window}'] = df[stat].shift(1).rolling(window, min_periods=1).mean()

    # Season averages (shifted)
    for stat in ['MP', 'PTS', 'TRB', 'AST', 'FANTASY']:
        df[f'{stat}_SEASON_AVG'] = df[stat].shift(1).expanding().mean()

    # Fill missing box score columns with 0
    box_cols = ['teammate_pts_avg', 'teammate_reb_avg', 'teammate_ast_avg', 'teammate_fantasy_avg',
                'teammate_count', 'teammate_total_pts', 'teammate_total_fantasy',
                'opp_pts_avg', 'opp_reb_avg', 'opp_ast_avg', 'opp_fantasy_avg',
                'opp_count', 'opp_total_pts', 'our_star_power', 'opp_star_power', 'star_advantage']
    for col in box_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].fillna(0.0)

    print(f'  Dataset: {len(df)} games, {len(df.columns)} columns')
    return df


def validate_enhanced_model(df: pd.DataFrame, min_train: int = 20):
    """Validate the enhanced model with expanding window."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor

    targets = ['MP', 'PTS', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'FANTASY']

    # Feature columns
    exclude = {'date', 'team', 'opp', 'result', 'GS', 'GmSc'} | set(targets)
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, int, float)]

    print(f'\nFeatures ({len(feature_cols)}): {feature_cols}')
    print(f'Targets: {targets}')

    X = df[feature_cols].values
    results = {t: {'model': [], 'naive10': [], 'season_avg': []} for t in targets}

    for t in range(min_train, len(df)):
        X_train, y_train = X[:t], df[targets].iloc[:t].values
        X_test = X[t:t+1]
        row = df.iloc[t]
        past = df.iloc[:t]

        naive10 = past[targets].tail(10).mean().values
        season_avg = past[targets].mean().values
        actual = row[targets].values.astype(float)

        model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1))
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]

        for i, target in enumerate(targets):
            results[target]['model'].append(pred[i])
            results[target]['naive10'].append(naive10[i])
            results[target]['season_avg'].append(season_avg[i])

    # Metrics
    print(f'\n{"Target":<10} {"MAE":>7} {"RMSE":>7} {"R2":>8} {"vs Naive10":>12} {"vs SeasonAvg":>13}')
    for target in ['MP', 'PTS', 'FANTASY']:
        actual = df[targets].iloc[min_train:][target].values.astype(float)
        pred = np.array(results[target]['model'])
        naive = np.array(results[target]['naive10'])
        season = np.array(results[target]['season_avg'])

        mae = np.mean(np.abs(pred - actual))
        rmse = np.sqrt(np.mean((pred - actual) ** 2))
        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        naive_mae = np.mean(np.abs(naive - actual))
        season_mae = np.mean(np.abs(season - actual))

        imp_naive = (naive_mae - mae) / naive_mae * 100 if naive_mae > 0 else 0
        imp_season = (season_mae - mae) / season_mae * 100 if season_mae > 0 else 0

        print(f'{target:<10} {mae:>7.2f} {rmse:>7.2f} {r2:>8.3f} {imp_naive:>+11.1f}% {imp_season:>+12.1f}%')

    print(f'\n  Baselines (FANTASY): naive10 MAE={np.mean(np.abs(np.array(results["FANTASY"]["naive10"]) - df["FANTASY"].iloc[min_train:].values)):.2f}, '
          f'season_avg MAE={np.mean(np.abs(np.array(results["FANTASY"]["season_avg"]) - df["FANTASY"].iloc[min_train:].values)):.2f}')


if __name__ == '__main__':
    print('=' * 70)
    print('AARON GORDON ENHANCED MODEL — With Teammate/Opponent Context')
    print('=' * 70)

    df = build_enhanced_dataset('gordoaa01', season=2025, max_games=50)
    validate_enhanced_model(df)

    print('\n' + '=' * 70)
    print('DONE')