#!/usr/bin/env python3
"""
Cached Basketball-Reference scraper.
Checks SQLite cache first, only hits bbref on cache miss.
Solves the rate limiting problem.
"""

import re
import time
import requests
import numpy as np
import pandas as pd
from io import StringIO
from typing import Optional
from datetime import datetime, timezone

from hoops_warlock.stats_cache import (
    init_db, get_player_games, save_player_games,
    get_team_games, save_team_games, cache_status
)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
}

BR = 'https://www.basketball-reference.com'
FANTASY_WEIGHTS = {'PTS': 1.0, 'TRB': 1.2, 'AST': 1.5, 'STL': 3.0, 'BLK': 3.0, 'TOV': -1.0}


def fetch(url: str, retries: int = 5, delay: float = 10.0) -> Optional[str]:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.text
            if r.status_code == 429:
                wait = delay * (attempt + 1)
                print(f'  429 rate-limited, waiting {wait:.0f}s...')
                time.sleep(wait)
                continue
            print(f'  {url} -> {r.status_code}')
            return None
        except Exception as e:
            print(f'  {url} -> error: {e}')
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


def parse_result(result_str: str) -> tuple:
    """Parse 'W, 137-123' -> (won, team_pts, opp_pts, pt_diff)."""
    m = re.match(r'([WL]),\s*(\d+)-(\d+)', str(result_str).strip())
    if m:
        won = 1 if m.group(1) == 'W' else 0
        team_pts, opp_pts = int(m.group(2)), int(m.group(3))
        return won, team_pts, opp_pts, team_pts - opp_pts
    return 0, 0, 0, 0


def scrape_player_gamelog(player_slug: str, season: int) -> list[dict]:
    """Scrape player game log from Basketball-Reference."""
    url = f'{BR}/players/{player_slug[0]}/{player_slug}/gamelog/{season}/'
    html = fetch(url)
    if not html:
        return []

    try:
        tables = pd.read_html(StringIO(html))
    except Exception:
        return []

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

    games = []
    for _, row in game_table.iterrows():
        mp = parse_mp(row.get('MP', '0:00'))
        if mp <= 0:
            continue  # Skip DNP

        won, team_pts, opp_pts, pt_diff = parse_result(row.get('Result', ''))

        game = {
            'game_date': row['Date'].strftime('%Y-%m-%d'),
            'opponent': str(row.get('Opp', '')),
            'is_home': 0 if '@' in str(row.get('Result', '')) or str(row.get('Team', '')) == '' else 1,
            'result': str(row.get('Result', '')),
            'mp': mp,
            'gs': 1 if str(row.get('GS', '')).strip() == '*' else 0,
            'pts': _safe_float(row.get('PTS')),
            'trb': _safe_float(row.get('TRB')),
            'ast': _safe_float(row.get('AST')),
            'stl': _safe_float(row.get('STL')),
            'blk': _safe_float(row.get('BLK')),
            'tov': _safe_float(row.get('TOV')),
            'pf': _safe_float(row.get('PF')),
            'fg': _safe_float(row.get('FG')),
            'fga': _safe_float(row.get('FGA')),
            'three_pt': _safe_float(row.get('3P')),
            'three_pta': _safe_float(row.get('3PA')),
            'ft': _safe_float(row.get('FT')),
            'fta': _safe_float(row.get('FTA')),
            'orb': _safe_float(row.get('ORB')),
            'drb': _safe_float(row.get('DRB')),
            'gmsc': _safe_float(row.get('GmSc')),
            'plus_minus': _safe_float(row.get('+/-')),
            'team_pts': team_pts,
            'opp_pts': opp_pts,
            'pt_diff': pt_diff,
            'won': won,
        }
        game['fantasy_points'] = sum(game.get(k, 0) * w for k, w in
                                     {'pts': 1.0, 'trb': 1.2, 'ast': 1.5, 'stl': 3.0, 'blk': 3.0, 'tov': -1.0}.items())
        games.append(game)

    return games


def get_cached_or_scrape(player_slug: str, season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Get player games from cache, scrape if not cached."""
    init_db()

    if not force_refresh:
        cached = get_player_games(player_slug, season)
        if cached:
            print(f'  Cache hit: {len(cached)} games for {player_slug} season {season}')
            # Convert to DataFrame
            data = []
            for g in cached:
                data.append({
                    'date': pd.Timestamp(g.game_date),
                    'opp': g.opponent,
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
                    '+/-': g.plus_minus,
                    'TEAM_PTS': g.team_pts,
                    'OPP_PTS': g.opp_pts,
                    'PT_DIFF': g.pt_diff,
                    'WON': g.won,
                    'FANTASY': g.fantasy_points,
                })
            df = pd.DataFrame(data)
            df = df.sort_values('date').reset_index(drop=True)
            return df

    # Cache miss - scrape
    print(f'  Cache miss: scraping {player_slug} season {season}...')
    games = scrape_player_gamelog(player_slug, season)

    if not games:
        raise RuntimeError(f'Failed to scrape {player_slug} season {season}')

    # Save to cache
    save_player_games(player_slug, season, games)
    print(f'  Cached {len(games)} games')

    # Convert to DataFrame
    data = []
    for g in games:
        data.append({
            'date': pd.Timestamp(g['game_date']),
            'opp': g['opponent'],
            'is_home': g['is_home'],
            'result': g['result'],
            'MP': g['mp'],
            'GS': g['gs'],
            'PTS': g['pts'],
            'TRB': g['trb'],
            'AST': g['ast'],
            'STL': g['stl'],
            'BLK': g['blk'],
            'TOV': g['tov'],
            'PF': g['pf'],
            'FG': g['fg'],
            'FGA': g['fga'],
            '3P': g['three_pt'],
            'FT': g['ft'],
            'ORB': g['orb'],
            'DRB': g['drb'],
            'GmSc': g['gmsc'],
            '+/-': g['plus_minus'],
            'TEAM_PTS': g['team_pts'],
            'OPP_PTS': g['opp_pts'],
            'PT_DIFF': g['pt_diff'],
            'WON': g['won'],
            'FANTASY': g['fantasy_points'],
        })

    df = pd.DataFrame(data)
    df = df.sort_values('date').reset_index(drop=True)
    return df


def build_dataset_with_cache(player_slug: str = 'gordoaa01', season: int = 2025) -> pd.DataFrame:
    """Build modeling dataset using cache."""
    print(f'Building dataset for {player_slug} season {season}...')

    df = get_cached_or_scrape(player_slug, season)
    print(f'  Got {len(df)} games')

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

    print(f'  Dataset: {len(df)} games, {len(df.columns)} columns')
    return df


if __name__ == '__main__':
    print('=' * 70)
    print('CACHED BASKETBALL-REFERENCE SCRAPER')
    print('=' * 70)

    # Initialize DB tables first
    init_db()

    # Check cache status
    status = cache_status('gordoaa01', 2025)
    print(f'\nCache status: {status}')

    # Build dataset (will use cache if available)
    df = build_dataset_with_cache('gordoaa01', 2025)

    # Show sample
    print(f'\nSample data:')
    print(df[['date', 'opp', 'MP', 'PTS', 'TRB', 'AST', 'FANTASY']].head(10))

    print('\n' + '=' * 70)
    print('DONE')