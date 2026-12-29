#!/usr/bin/env python3
"""
Shared feature engineering for hoops-warlock models.

This module provides the canonical feature engineering logic used by the
training/eval harness (`train_player.py`, `remote_training.py`).

Features:
- Target statistics (13 stats)
- Shooting percentages
- Temporal features (days_rest, back_to_back, in-season game_num, season_minutes_to_date)
- Game context (is_home, is_win)
- Tokenized opponent team and position
- Team aggregates (teammate and opponent context)
- Player recent stats (rolling averages)
- Per-player context (top-n teammates/opponents with full stats)
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict
import logging
from pathlib import Path

from .injury_filter import filter_out_injured_players, get_player_slug_mapping
from .feature_registry import BaseFeatureSet
from .paths import DB_PATH
import sqlite3

logger = logging.getLogger(__name__)

# Load home court table once at module level
_HOME_COURT_TABLE = None


def _load_home_court_table() -> pd.DataFrame:
    """
    Load historical home court locations for all NBA teams.
    
    Returns:
        DataFrame with columns: team_name, start_date, end_date, city, state, 
                                latitude, longitude, elevation_feet, timezone
    """
    global _HOME_COURT_TABLE
    if _HOME_COURT_TABLE is not None:
        return _HOME_COURT_TABLE
    
    table_path = Path("data/home_court_table.parquet")
    if not table_path.exists():
        logger.warning(f"Home court table not found at {table_path}")
        _HOME_COURT_TABLE = pd.DataFrame()
        return _HOME_COURT_TABLE
    
    _HOME_COURT_TABLE = pd.read_parquet(table_path)
    _HOME_COURT_TABLE['start_date'] = pd.to_datetime(_HOME_COURT_TABLE['start_date'])
    _HOME_COURT_TABLE['end_date'] = pd.to_datetime(_HOME_COURT_TABLE['end_date'])
    logger.info(f"Loaded home court table with {len(_HOME_COURT_TABLE)} entries for {_HOME_COURT_TABLE['team_name'].nunique()} teams")
    return _HOME_COURT_TABLE


def get_team_location(team_name: str, game_date: pd.Timestamp) -> Optional[Dict]:
    """
    Get the historical location of a team at a specific date.
    
    Args:
        team_name: Team name (e.g., "Seattle SuperSonics")
        game_date: Date to look up
        
    Returns:
        Dict with keys: city, state, latitude, longitude, elevation_feet, timezone
        Returns None if team not found or no location data available
    """
    table = _load_home_court_table()
    if table.empty or not team_name:
        return None
    
    # Find the row where the team existed at this date
    # Handle edge case: end_date might be NaT (still active) or a specific date
    team_locations = table[
        (table['team_name'] == team_name) &
        (table['start_date'] <= game_date) &
        ((table['end_date'].isna()) | (table['end_date'] >= game_date))
    ]
    
    if len(team_locations) == 0:
        return None
    
    # If multiple matches (shouldn't happen, but be safe), take the most recent
    loc = team_locations.sort_values('start_date', ascending=False).iloc[0]
    
    return {
        'city': loc['city'],
        'state': loc['state'],
        'latitude': loc['latitude'],
        'longitude': loc['longitude'],
        'elevation_feet': loc['elevation_feet'],
        'timezone': loc['timezone']
    }


def get_timezone_offset(timezone_str: str) -> int:
    """
    Convert timezone string to UTC offset in hours.
    
    Args:
        timezone_str: Timezone abbreviation (e.g., "EST", "PST", "CST")
        
    Returns:
        UTC offset in hours (e.g., EST=-5, PST=-8)
    """
    tz_map = {
        'EST': -5, 'EDT': -4,
        'CST': -6, 'CDT': -5,
        'MST': -7, 'MDT': -6,
        'PST': -8, 'PDT': -7,
        'AKST': -9, 'AKDT': -8,
        'HST': -10,
    }
    return tz_map.get(str(timezone_str).upper(), 0)

# Position tokenization map
POSITION_MAP = {
    'PG': 1, 'SG': 2, 'SF': 3, 'PF': 4, 'C': 5,
    'G': 1, 'F': 3,  # Generic guard/forward
    'GF': 2,  # Guard-Forward -> treat as SG
    'FC': 4,  # Forward-Center -> treat as PF
    'UNKNOWN': 0, '': 0,
}


def _get_player_positions(db_path: str = str(DB_PATH)) -> dict:
    """
    Load player position mapping from database.
    
    Returns:
        Dict mapping personId (int/str) to position token (int)
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Try nba_players first (has more coverage)
    cursor.execute("""
        SELECT kaggle_player_id, position FROM nba_players 
        WHERE kaggle_player_id IS NOT NULL AND position IS NOT NULL
    """)
    
    positions = {}
    for row in cursor.fetchall():
        pid = str(row[0]).replace('.0', '') if row[0] else None
        pos_raw = str(row[1]).upper() if row[1] else ''
        if pid:
            positions[pid] = POSITION_MAP.get(pos_raw, 0)
    
    # Also check players table for any not in nba_players
    cursor.execute("""
        SELECT kaggle_person_id, position FROM players 
        WHERE kaggle_person_id IS NOT NULL AND position IS NOT NULL
    """)
    for row in cursor.fetchall():
        pid = str(row[0]).replace('.0', '') if row[0] else None
        pos_raw = str(row[1]).upper() if row[1] else ''
        if pid and pid not in positions:
            positions[pid] = POSITION_MAP.get(pos_raw, 0)
    
    conn.close()
    logger.debug(f"Loaded position mapping with {len(positions)} entries")
    return positions


def _get_player_height_weights(db_path: str = str(DB_PATH)) -> dict:
    """
    Load player height/weight mapping from database.

    Returns:
        Dict mapping personId (str) to (height_inches, weight_lbs). Players with
        no physical attributes recorded are omitted; callers treat a missing key
        as 0 (same convention as the position fallback).
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    hw: dict = {}
    # nba_players first (broader coverage), players table as fallback.
    cursor.execute("""
        SELECT kaggle_player_id, height_inches, weight_lbs FROM nba_players
        WHERE kaggle_player_id IS NOT NULL
    """)
    for row in cursor.fetchall():
        pid = str(row[0]).replace('.0', '') if row[0] else None
        if pid:
            hw[pid] = (row[1], row[2])
    cursor.execute("""
        SELECT kaggle_person_id, height_inches, weight_lbs FROM players
        WHERE kaggle_person_id IS NOT NULL
    """)
    for row in cursor.fetchall():
        pid = str(row[0]).replace('.0', '') if row[0] else None
        if pid and pid not in hw:
            hw[pid] = (row[1], row[2])
    conn.close()
    logger.debug(f"Loaded height/weight mapping with {len(hw)} entries")
    return hw


def _get_team_coords(db_path: str = str(DB_PATH)) -> dict:
    """
    Load team coordinates and elevation from database.
    
    Returns:
        Dict mapping team_code to {'lat': float, 'lon': float, 'elev': float}
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT team_code, latitude, longitude, elevation_feet FROM nba_teams")
    
    team_coords = {}
    for row in cursor.fetchall():
        if row[1] and row[2]:  # has lat/lon
            team_coords[row[0]] = {
                'lat': row[1],
                'lon': row[2],
                'elev': row[3] if row[3] else 0
            }
    
    conn.close()
    logger.debug(f"Loaded team coordinates with {len(team_coords)} entries")
    return team_coords


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate haversine distance between two points in miles."""
    from math import radians, sin, cos, sqrt, atan2
    
    R = 3959  # Earth's radius in miles
    
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    
    return R * c

# Target statistics (what the model predicts)
TARGETS = ['STL', 'BLK', 'TOV', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB', 'AST']

# Fantasy categories we care about (derived from targets)
# PTS = FGM*2 + 3PM + FTM
# REB = OREB + DREB
# Triple-double = 10+ in 3 of: PTS, REB, AST, STL, BLK
FANTASY_CATEGORIES = ['PTS', 'REB', 'AST', 'STL', 'BLK', 'TOV', '3PM']


def compute_fantasy_stats(predictions: dict) -> dict:
    """
    Compute fantasy-relevant stats from model predictions.
    
    Args:
        predictions: Dict of target -> predicted value (e.g., {'MP': 30, 'FGM': 8, ...})
    
    Returns:
        Dict with fantasy stats including PTS, REB, and triple_double flag
    """
    pts = predictions['FGM'] * 2 + predictions['3PM'] + predictions['FTM']
    reb = predictions['OREB'] + predictions['DREB']
    ast = predictions['AST']
    stl = predictions['STL']
    blk = predictions['BLK']
    tov = predictions['TOV']
    three_pm = predictions['3PM']
    
    # Triple-double: 10+ in 3 of PTS, REB, AST, STL, BLK
    double_double_candidates = [
        pts >= 10, reb >= 10, ast >= 10, stl >= 10, blk >= 10
    ]
    triple_double = sum(double_double_candidates) >= 3
    
    return {
        'PTS': round(pts, 1),
        'REB': round(reb, 1),
        'AST': round(ast, 1),
        'STL': round(stl, 1),
        'BLK': round(blk, 1),
        'TOV': round(tov, 1),
        '3PM': round(three_pm, 1),
        'FG': f"{predictions['FGM']:.1f}/{predictions['FGA']:.1f}",
        'FT': f"{predictions['FTM']:.1f}/{predictions['FTA']:.1f}",
        'triple_double': triple_double,
        'triple_double_prob': sum(1 for c in double_double_candidates if c) / 5.0
    }


def _build_team_index(full_dataset: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pre-group full_dataset by team so compute_team_context scans only the rows
    involving a given team instead of the entire frame on every call.

    Each entry maps team_name -> all player-game rows where that team is either the
    player's team (playerteamName) or the opponent (opponentteamName), sorted by
    gameDate. These are exactly the rows the per-call filters would select from
    full_dataset, so computed features are byte-identical -- only faster. Built once
    per engineer_features call (two groupbys over the frame) instead of
    O(player_rows x frame_size) rescans inside the loop.

    Memory: only the columns compute_team_context actually reads are kept (a slim
    copy), so the index costs ~2x the slim frame, not ~2x the full one. Without this
    the concat of all teams' rows can exceed available RAM on the 1.6M-row frame.
    """
    ctx_cols = [
        'playerteamName', 'opponentteamName', 'gameDate', 'points', 'reboundsTotal',
        'assists', 'steals', 'blocks', 'turnovers', 'fieldGoalsPercentage',
        'freeThrowsPercentage', 'threePointersPercentage', 'win',
        # Superset for compute_topn_context (shared index, memory-lean slim copy):
        'personId', 'numMinutes', 'foulsPersonal', 'reboundsOffensive',
        'reboundsDefensive', 'plusMinusPoints', 'startingPosition',
    ]
    slim_cols = [c for c in ctx_cols if c in full_dataset.columns]
    slim = full_dataset[slim_cols]

    parts: dict[str, list[pd.DataFrame]] = {}
    for team_col in ('playerteamName', 'opponentteamName'):
        if team_col not in slim.columns:
            continue
        for team, grp in slim.groupby(team_col):
            team = str(team)
            if team not in parts:
                parts[team] = []
            parts[team].append(grp)
    return {
        team: pd.concat(chunks, ignore_index=True).sort_values('gameDate')
        for team, chunks in parts.items()
    }


def compute_team_context(
    team_name: str,
    game_date: pd.Timestamp,
    full_dataset: pd.DataFrame,
    team_coords: dict,
    window: int = 4,
    team_index: "dict | None" = None,
) -> Dict[str, float]:
    """
    Compute ALL team-context features for a given team on a given game date.
    
    This function is called TWICE per game: once for the player's team, once for the opponent.
    All features use only games BEFORE the current game date (point-in-time correct).
    
    Note: is_home is NOT included here - it's a game-level property computed once, not per team.
    
    Args:
        team_name: Team name (e.g., "Boston Celtics")
        game_date: Current game date
        full_dataset: Full dataset with all player games
        team_coords: Dict mapping team_code to {'lat', 'lon', 'elev'} (legacy, kept for compatibility)
        window: Number of recent games to consider (default: 4)
    
    Returns:
        Dict with all team context features:
        - Rolling stats: pts_avg, reb_avg, ast_avg, stl_avg, blk_avg, tov_avg
        - Shooting: fg_pct, ft_pct, 3p_pct
        - Defensive: points_allowed
        - Win/loss: win_pct
        - Location: travel_distance, elevation_change, timezone_change, days_off, back_to_back
    """
    if not team_name or pd.isna(game_date):
        return {
            'pts_avg': 0, 'reb_avg': 0, 'ast_avg': 0, 'stl_avg': 0, 'blk_avg': 0, 'tov_avg': 0,
            'fg_pct': 0, 'ft_pct': 0, '3p_pct': 0, 'points_allowed': 0,
            'win_pct': 0.5, 'travel_distance': 0, 'elevation_change': 0, 'timezone_change': 0,
            'days_off': 2, 'back_to_back': 0
        }
    
    # Base frame: rows involving this team (as the player's team OR the opponent).
    # With a pre-built team_index this is a cheap slice of ~one team's games instead
    # of a full scan of full_dataset; the filters below are unchanged, so results are
    # byte-identical -- only faster. Falls back to a single scan when no index passed.
    if team_index is not None and team_name in team_index:
        involving = team_index[team_name]
    else:
        involving = full_dataset[
            (full_dataset['playerteamName'] == team_name) |
            (full_dataset['opponentteamName'] == team_name)
        ]

    # Get last N team games before this date
    team_games = involving[
        (involving['playerteamName'] == team_name) &
        (involving['gameDate'] < game_date)
    ]
    recent_dates = sorted(team_games['gameDate'].unique(), reverse=True)[:window]
    recent_games = team_games[team_games['gameDate'].isin(recent_dates)]
    
    # Get opponent stats for "points allowed"
    opp_games = involving[
        (involving['opponentteamName'] == team_name) &
        (involving['gameDate'] < game_date)
    ]
    recent_opp_dates = sorted(opp_games['gameDate'].unique(), reverse=True)[:window]
    recent_opp_games = opp_games[opp_games['gameDate'].isin(recent_opp_dates)]
    
    if len(recent_games) > 0:
        # SUM for team totals (not mean)
        pts = recent_games.groupby('gameDate')['points'].sum().mean()
        reb = recent_games.groupby('gameDate')['reboundsTotal'].sum().mean()
        ast = recent_games.groupby('gameDate')['assists'].sum().mean()
        stl = recent_games.groupby('gameDate')['steals'].sum().mean()
        blk = recent_games.groupby('gameDate')['blocks'].sum().mean()
        tov = recent_games.groupby('gameDate')['turnovers'].sum().mean()
        # Percentages stay as mean
        fg_pct = recent_games['fieldGoalsPercentage'].mean()
        ft_pct = recent_games['freeThrowsPercentage'].mean()
        pct_3p = recent_games['threePointersPercentage'].mean()
        
        # Points allowed = average opponent points against this team
        points_allowed = recent_opp_games.groupby('gameDate')['points'].sum().mean() if len(recent_opp_games) > 0 else 0
    else:
        pts = reb = ast = stl = blk = tov = 0
        fg_pct = ft_pct = pct_3p = 0
        points_allowed = 0
    
    # Win percentage (current season, .500 for first game)
    all_team_games = involving[involving['gameDate'] < game_date]
    if len(all_team_games) > 0:
        # Vectorized equivalent of the old per-row iterrows counter: a row counts as
        # a win for team_name iff (team is the player's team and win==1) or (team was
        # the opponent and win==0). The two conditions are mutually exclusive, so the
        # boolean sum equals the original if/elif tally exactly.
        won = (
            (all_team_games['playerteamName'] == team_name) & (all_team_games['win'] == 1)
        ) | (
            (all_team_games['opponentteamName'] == team_name) & (all_team_games['win'] == 0)
        )
        win_pct = won.sum() / len(all_team_games)
    else:
        win_pct = 0.5
    
    # Location features: travel distance, elevation change, timezone change, days_off, back_to_back
    travel_distance = 0
    elevation_change = 0
    timezone_change = 0
    days_off = 2
    back_to_back = 0
    
    # Get current team location using historical home court table
    curr_location = get_team_location(team_name, game_date)
    
    # Get previous game for this team
    prev_games = all_team_games.sort_values('gameDate', ascending=False).head(1)
    if len(prev_games) > 0:
        prev_game = prev_games.iloc[0]
        prev_date = prev_game['gameDate']
        
        # Days off calculation
        days_off = (game_date - prev_date).days
        back_to_back = 1 if days_off <= 1 else 0
        
        # Get previous game location
        if prev_game['playerteamName'] == team_name:
            # Team was home in previous game
            prev_location = curr_location  # Same team, same location (unless relocated between games)
        else:
            # Team was away in previous game - get opponent's location at that date
            prev_opponent = prev_game['opponentteamName']
            prev_location = get_team_location(prev_opponent, prev_date)
        
        # Compute travel distance, elevation change, and timezone change
        if curr_location and prev_location:
            # Travel distance (haversine formula)
            travel_distance = haversine_distance(
                prev_location['latitude'], prev_location['longitude'],
                curr_location['latitude'], curr_location['longitude']
            )
            
            # Elevation change
            elevation_change = curr_location['elevation_feet'] - prev_location['elevation_feet']
            
            # Timezone change (in hours)
            prev_tz_offset = get_timezone_offset(prev_location['timezone'])
            curr_tz_offset = get_timezone_offset(curr_location['timezone'])
            timezone_change = curr_tz_offset - prev_tz_offset
    
    return {
        'pts_avg': pts,
        'reb_avg': reb,
        'ast_avg': ast,
        'stl_avg': stl,
        'blk_avg': blk,
        'tov_avg': tov,
        'fg_pct': fg_pct,
        'ft_pct': ft_pct,
        '3p_pct': pct_3p,
        'points_allowed': points_allowed,
        'win_pct': win_pct,
        'travel_distance': travel_distance,
        'elevation_change': elevation_change,
        'timezone_change': timezone_change,
        'days_off': days_off,
        'back_to_back': back_to_back
    }


def compute_topn_context(
    team_name: str,
    game_date: pd.Timestamp,
    full_dataset: pd.DataFrame,
    exclude_player_id: Optional[int] = None,
    window: int = 4,
    top_n: int = 8,
    injury_filter: bool = False,
    player_positions: Optional[dict] = None,
    player_demographics: Optional[dict] = None,
    player_height_weights: Optional[dict] = None,
    team_index: "dict | None" = None,
) -> Dict[str, float]:
    """
    Compute top-N teammate/opponent feature vector for a given team.

    This function is called TWICE per game: once for teammates, once for opponents.
    Returns a feature vector for each of the top N players.

    Features per player:
    - Position one-hot: 5 dims (PG, SG, SF, PF, C)
    - Basic stats from last N games: MP, PTS, AST, BLK, STL, TOV, PF, OREB, DREB, PLUS_MINUS: 10 dims

    Total: 15 dims × N players per context (teammates or opponents)

    Args:
        team_name: Team name
        game_date: Current game date
        full_dataset: Full dataset with all player games
        exclude_player_id: Player ID to exclude (for teammate context, exclude the target player)
        window: Number of recent games to consider (default: 4)
        top_n: Number of top players to include (default: 8)
        injury_filter: Whether to filter out injured players (default: False)
        player_positions: Dict mapping personId to position token (for fallback)
        player_demographics: Dict mapping personId to {'age': float, 'experience': float} (unused, kept for compatibility)
        team_index: Pre-built team index from _build_team_index (optional, for performance)

    Returns:
        Dict with features: top{N}_{i}_{stat} for i in 0-(N-1), stat in all feature dims
    """
    if player_positions is None:
        player_positions = {}
    if player_height_weights is None:
        player_height_weights = {}

    # Position one-hot encoding (NONE removed — raw id dropped, position one-hot kept)
    position_onehot = ['PG', 'SG', 'SF', 'PF', 'C']

    # Basic stats (including plus/minus)
    basic_stats = ['mp', 'pts', 'ast', 'blk', 'stl', 'tov', 'pf', 'oreb', 'dreb', 'plus_minus']

    # Build feature template (no raw id — noise for per-player models). height/weight
    # are static per player but vary across the top-n slots and games (different
    # players selected each game), so they are valid game-varying features.
    feature_template = {}
    for i in range(top_n):
        for pos in position_onehot:
            feature_template[f'top{top_n}_{i}_pos_{pos.lower()}'] = 0
        for stat in basic_stats:
            feature_template[f'top{top_n}_{i}_{stat}'] = 0
        feature_template[f'top{top_n}_{i}_height'] = 0
        feature_template[f'top{top_n}_{i}_weight'] = 0

    if not team_name or pd.isna(game_date):
        return feature_template

    # Get last N team games before this date.
    # With a pre-built team_index this is a cheap slice of ~one team's rows instead
    # of a full scan of full_dataset; the filters below are unchanged, so results are
    # identical -- only faster. Falls back to a single scan when no index passed.
    if team_index is not None and team_name in team_index:
        team_games = team_index[team_name]
        team_games = team_games[
            (team_games['playerteamName'] == team_name) &
            (team_games['gameDate'] < game_date)
        ]
    else:
        team_games = full_dataset[
            (full_dataset['playerteamName'] == team_name) &
            (full_dataset['gameDate'] < game_date)
        ]

    if exclude_player_id is not None:
        team_games = team_games[team_games['personId'] != exclude_player_id]
    
    # Get the last N unique game dates for this team
    recent_game_dates = team_games['gameDate'].unique()
    recent_game_dates = sorted(recent_game_dates, reverse=True)[:window]
    
    # Filter to only those recent games
    recent_games = team_games[team_games['gameDate'].isin(recent_game_dates)]
    
    # Filter out injured players if injury_filter is enabled
    if injury_filter and len(recent_games) > 0:
        from .injury_filter import filter_out_injured_players, get_player_slug_mapping
        slug_mapping = get_player_slug_mapping()
        player_ids = recent_games['personId'].unique().tolist()
        
        filtered_ids = filter_out_injured_players(
            player_ids=player_ids,
            team_name=team_name,
            target_date=game_date.strftime('%Y-%m-%d'),
            player_slug_mapping=slug_mapping,
            include_day_to_day=False
        )
        recent_games = recent_games[recent_games['personId'].isin(filtered_ids)]
    
    if len(recent_games) == 0:
        return feature_template
    
    # Group by player and calculate features
    player_features = []
    for pid in recent_games['personId'].unique():
        # Get recent games for this player
        player_recent = recent_games[recent_games['personId'] == pid]
        
        # Filter out DNPs (0 minutes)
        player_recent = player_recent[pd.to_numeric(player_recent['numMinutes'], errors='coerce').fillna(0) > 0]
        
        if len(player_recent) == 0:
            continue
        
        # Basic stats from recent games
        avg_mp = pd.to_numeric(player_recent['numMinutes'], errors='coerce').fillna(0).mean()
        avg_pts = pd.to_numeric(player_recent['points'], errors='coerce').fillna(0).mean()
        avg_ast = pd.to_numeric(player_recent['assists'], errors='coerce').fillna(0).mean()
        avg_blk = pd.to_numeric(player_recent['blocks'], errors='coerce').fillna(0).mean()
        avg_stl = pd.to_numeric(player_recent['steals'], errors='coerce').fillna(0).mean()
        avg_tov = pd.to_numeric(player_recent['turnovers'], errors='coerce').fillna(0).mean()
        avg_pf = pd.to_numeric(player_recent['foulsPersonal'], errors='coerce').fillna(0).mean()
        avg_oreb = pd.to_numeric(player_recent['reboundsOffensive'], errors='coerce').fillna(0).mean() if 'reboundsOffensive' in player_recent.columns else 0
        avg_dreb = pd.to_numeric(player_recent['reboundsDefensive'], errors='coerce').fillna(0).mean() if 'reboundsDefensive' in player_recent.columns else 0
        avg_plus_minus = pd.to_numeric(player_recent['plusMinusPoints'], errors='coerce').fillna(0).mean() if 'plusMinusPoints' in player_recent.columns else 0
        
        # Position tokenization
        pos_raw = player_recent.iloc[0].get('startingPosition', '')
        pid_str = str(pid).replace('.0', '')
        if pd.isna(pos_raw) or pos_raw == '':
            pos_token = player_positions.get(pid_str, 0)
        else:
            pos_token = POSITION_MAP.get(str(pos_raw).upper(), 0)

        # Convert position token to one-hot
        pos_map = {1: 'PG', 2: 'SG', 3: 'SF', 4: 'PF', 5: 'C', 0: 'NONE'}
        pos_label = pos_map.get(pos_token, 'NONE')

        # Height/weight (static per player; missing -> 0, same convention as position)
        hw = player_height_weights.get(pid_str)
        height_in = float(hw[0]) if hw and hw[0] is not None else 0.0
        weight_lbs = float(hw[1]) if hw and hw[1] is not None else 0.0

        player_features.append({
            '_pid': pid,  # tie-breaker for deterministic sort; NOT emitted
            'pos_label': pos_label,
            'mp': avg_mp,
            'pts': avg_pts,
            'ast': avg_ast,
            'blk': avg_blk,
            'stl': avg_stl,
            'tov': avg_tov,
            'pf': avg_pf,
            'oreb': avg_oreb,
            'dreb': avg_dreb,
            'plus_minus': avg_plus_minus,
            'height': height_in,
            'weight': weight_lbs
        })

    # Sort by minutes and take top N
    # Sort by minutes descending, with personId as deterministic tie-breaker
    # (without it, equal-mp players order depends on row iteration order, which
    # differs between the team_index path and the direct-scan fallback)
    player_features.sort(key=lambda x: (-x['mp'], x['_pid']))
    top_players = player_features[:top_n]

    # Build feature dict (no raw id — noise for per-player models without embeddings)
    result = feature_template.copy()
    for i in range(top_n):
        if i < len(top_players):
            p = top_players[i]

            # Position one-hot
            for pos in position_onehot:
                result[f'top{top_n}_{i}_pos_{pos.lower()}'] = 1.0 if p['pos_label'] == pos else 0.0
            
            # Basic stats
            result[f'top{top_n}_{i}_mp'] = p['mp']
            result[f'top{top_n}_{i}_pts'] = p['pts']
            result[f'top{top_n}_{i}_ast'] = p['ast']
            result[f'top{top_n}_{i}_blk'] = p['blk']
            result[f'top{top_n}_{i}_stl'] = p['stl']
            result[f'top{top_n}_{i}_tov'] = p['tov']
            result[f'top{top_n}_{i}_pf'] = p['pf']
            result[f'top{top_n}_{i}_oreb'] = p['oreb']
            result[f'top{top_n}_{i}_dreb'] = p['dreb']
            result[f'top{top_n}_{i}_plus_minus'] = p['plus_minus']
            result[f'top{top_n}_{i}_height'] = p['height']
            result[f'top{top_n}_{i}_weight'] = p['weight']
    
    return result


def compute_raw_last_10_stats(
    player_games: pd.DataFrame,
    game_date: pd.Timestamp,
    stats: list = None
) -> Dict[str, float]:
    """
    Compute raw stats from the last 10 games for a player.
    
    Includes DNP/injured games (0 minutes) to show injury status, early exits, etc.
    
    Args:
        player_games: All games for this player, sorted by date
        game_date: Current game date (we look at games BEFORE this date)
        stats: List of stat columns to include (default: all 14)
    
    Returns:
        Dict with keys like 'mp_last_1', 'mp_last_2', ..., 'mp_last_10', etc.
    """
    if stats is None:
        stats = ['numMinutes', 'steals', 'blocks', 'turnovers', 
                 'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 'threePointersAttempted',
                 'freeThrowsMade', 'freeThrowsAttempted', 'reboundsOffensive', 'reboundsDefensive',
                 'assists', 'foulsPersonal', 'plusMinusPoints']
    
    # Get games before this date (includes DNP games to show injury/rest status)
    past_games = player_games[player_games['gameDate'] < game_date].sort_values('gameDate', ascending=False)
    
    result = {}
    
    # For each stat, get the last 10 games
    for stat in stats:
        stat_short = stat.lower()
        # Map to short names
        stat_name_map = {
            'numMinutes': 'mp', 'steals': 'stl', 'blocks': 'blk', 'turnovers': 'tov',
            'fieldGoalsMade': 'fgm', 'fieldGoalsAttempted': 'fga',
            'threePointersMade': '3pm', 'threePointersAttempted': '3pa',
            'freeThrowsMade': 'ftm', 'freeThrowsAttempted': 'fta',
            'reboundsOffensive': 'oreb', 'reboundsDefensive': 'dreb',
            'assists': 'ast', 'foulsPersonal': 'pf', 'plusMinusPoints': 'pm'
        }
        short_name = stat_name_map.get(stat, stat_short)
        
        # Get last 10 values
        if stat in past_games.columns:
            # Ensure numeric type
            stat_values = pd.to_numeric(past_games[stat], errors='coerce')
            values = stat_values.head(10).tolist()
        else:
            values = []
        
        # Pad with zeros if less than 10 games
        while len(values) < 10:
            values.append(0)
        
        # Add to result
        for i, val in enumerate(values[:10], 1):
            result[f'{short_name}_last_{i}'] = float(val) if pd.notna(val) else 0.0
    
    return result


def compute_last_season_avg(
    player_games: pd.DataFrame,
    game_date: pd.Timestamp,
    stats: list = None
) -> Dict[str, float]:
    """
    Compute average stats over the last completed season (played games only).
    
    Args:
        player_games: All games for this player, sorted by date
        game_date: Current game date
        stats: List of stat columns to include (default: all 14)
    
    Returns:
        Dict with keys like 'mp_last_season', 'stl_last_season', etc.
    """
    if stats is None:
        stats = ['numMinutes', 'steals', 'blocks', 'turnovers', 
                 'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 'threePointersAttempted',
                 'freeThrowsMade', 'freeThrowsAttempted', 'reboundsOffensive', 'reboundsDefensive',
                 'assists', 'foulsPersonal']
    
    # Get current season year (NBA seasons span Oct-Jun, so season year is the year the season ends)
    # For a game in Oct-Dec, the season is the previous calendar year's season
    # For a game in Jan-Jun, the season is the current calendar year's season
    current_season_year = game_date.year if game_date.month >= 7 else game_date.year - 1
    
    # Get games from the previous season
    # Previous season would be from Oct 1 of (current_season_year - 1) to Jun 30 of current_season_year
    prev_season_start = pd.Timestamp(year=current_season_year - 1, month=10, day=1)
    prev_season_end = pd.Timestamp(year=current_season_year, month=6, day=30)
    
    # Filter to previous season games AND games where player actually played (MP > 0)
    prev_season_games = player_games[
        (player_games['gameDate'] >= prev_season_start) & 
        (player_games['gameDate'] <= prev_season_end) &
        (pd.to_numeric(player_games['numMinutes'], errors='coerce').fillna(0) > 0)
    ]
    
    result = {}
    
    # Map to short names
    stat_name_map = {
        'numMinutes': 'mp', 'steals': 'stl', 'blocks': 'blk', 'turnovers': 'tov',
        'fieldGoalsMade': 'fgm', 'fieldGoalsAttempted': 'fga',
        'threePointersMade': '3pm', 'threePointersAttempted': '3pa',
        'freeThrowsMade': 'ftm', 'freeThrowsAttempted': 'fta',
        'reboundsOffensive': 'oreb', 'reboundsDefensive': 'dreb',
        'assists': 'ast', 'foulsPersonal': 'pf'
    }
    
    # Compute average for each stat
    for stat in stats:
        short_name = stat_name_map.get(stat, stat.lower())
        
        if stat in prev_season_games.columns and len(prev_season_games) > 0:
            # Ensure numeric type before computing mean
            stat_values = pd.to_numeric(prev_season_games[stat], errors='coerce')
            avg_val = stat_values.mean()
            result[f'{short_name}_last_season'] = float(avg_val) if pd.notna(avg_val) else 0.0
        else:
            result[f'{short_name}_last_season'] = 0.0
    
    return result


def compute_h2h_raw_stats(
    team_a: str,
    team_b: str,
    game_date: pd.Timestamp,
    full_dataset: pd.DataFrame,
    n_games: int = 5,
    prefix: str = "h2h"
) -> Dict[str, float]:
    """
    Compute raw stats from the last N head-to-head matchups between two teams.
    
    Returns team-level stats for team_a in the last N games against team_b.
    Includes points, rebounds, assists, steals, blocks, turnovers, plus/minus, and home/away.
    
    Args:
        team_a: Team to compute stats for (player's team or opponent's team)
        team_b: The other team in the matchup
        game_date: Current game date (we look at games BEFORE this date)
        full_dataset: Full dataset with all player games
        n_games: Number of recent matchups to consider (default: 5)
        prefix: Prefix for feature names (default: "h2h", use "opp_h2h" for opponent)
    
    Returns:
        Dict with keys like '{prefix}_pts_1', '{prefix}_reb_1', ..., '{prefix}_is_home_1', etc.
    """
    if not team_a or not team_b or pd.isna(game_date):
        return {f'{prefix}_{stat}_{i}': 0 for stat in ['pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'pm', 'is_home'] 
                for i in range(1, n_games + 1)}
    
    # Find last N games between these teams before this date
    h2h_games = full_dataset[
        ((full_dataset['playerteamName'] == team_a) & (full_dataset['opponentteamName'] == team_b) |
         (full_dataset['playerteamName'] == team_b) & (full_dataset['opponentteamName'] == team_a)) &
        (full_dataset['gameDate'] < game_date)
    ].sort_values('gameDate', ascending=False).head(n_games)
    
    result = {}
    
    # For each stat, get the last N values (most recent first)
    stats_map = {
        'pts': 'points',
        'reb': 'reboundsTotal',
        'ast': 'assists',
        'stl': 'steals',
        'blk': 'blocks',
        'tov': 'turnovers',
        'pm': 'plusMinusPoints'
    }
    
    for stat_name, stat_col in stats_map.items():
        values = []
        for _, g in h2h_games.iterrows():
            # Get team_a's stats in this game
            if g['playerteamName'] == team_a:
                # team_a was the player's team in this game
                if stat_col in g and pd.notna(g[stat_col]):
                    values.append(float(g[stat_col]))
                else:
                    values.append(0.0)
            else:
                # team_a was the opponent - we don't have their individual stats
                # Use 0 as placeholder (the model can learn from the pattern)
                values.append(0.0)
        
        # Pad with zeros if less than N games
        while len(values) < n_games:
            values.append(0.0)
        
        # Add to result (most recent first)
        for i, val in enumerate(values[:n_games], 1):
            result[f'{prefix}_{stat_name}_{i}'] = val
    
    # Add home/away for each matchup
    home_values = []
    for _, g in h2h_games.iterrows():
        # Determine if team_a was home in this game
        if g['playerteamName'] == team_a:
            # team_a was home (assuming playerteamName is the home team)
            home_values.append(1.0)
        else:
            # team_a was away
            home_values.append(0.0)
    
    # Pad with zeros if less than N games
    while len(home_values) < n_games:
        home_values.append(0.0)
    
    # Add to result (most recent first)
    for i, val in enumerate(home_values[:n_games], 1):
        result[f'{prefix}_is_home_{i}'] = val
    
    return result


def compute_variance_features(
    player_games: pd.DataFrame,
    game_date: pd.Timestamp,
    stats: list = None
) -> Dict[str, float]:
    """
    Compute variance and likelihood features based on career info up to sample date.

    Features:
    - Trend ratio: last-5 avg / career avg (> 1.5 = breakout, < 0.7 = slump)
    - Back-to-back count in last 10 games (fatigue indicator)

    The per-stat ``*_std_last_10``, ``dnp_count_last_10`` and ``mp_trend``
    columns were removed in the P3 base finalization: they are derivable from
    the raw last-10 columns the model already sees. ``trend_ratio``
    (career-normalized) and ``b2b_count`` (needs dates) are NOT derivable from
    the last-10 raw columns alone, so they are kept.

    Args:
        player_games: All games for this player, sorted by date
        game_date: Current game date (we look at games BEFORE this date)
        stats: List of stat columns to include (default: all 14)

    Returns:
        Dict with variance and likelihood features
    """
    if stats is None:
        stats = ['numMinutes', 'steals', 'blocks', 'turnovers', 
                 'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 'threePointersAttempted',
                 'freeThrowsMade', 'freeThrowsAttempted', 'reboundsOffensive', 'reboundsDefensive',
                 'assists', 'foulsPersonal']
    
    # Get games before this date
    past_games = player_games[player_games['gameDate'] < game_date].sort_values('gameDate', ascending=False)
    
    result = {}
    
    # Map to short names
    stat_name_map = {
        'numMinutes': 'mp', 'steals': 'stl', 'blocks': 'blk', 'turnovers': 'tov',
        'fieldGoalsMade': 'fgm', 'fieldGoalsAttempted': 'fga',
        'threePointersMade': '3pm', 'threePointersAttempted': '3pa',
        'freeThrowsMade': 'ftm', 'freeThrowsAttempted': 'fta',
        'reboundsOffensive': 'oreb', 'reboundsDefensive': 'dreb',
        'assists': 'ast', 'foulsPersonal': 'pf'
    }
    
    # 1. Trend ratio: last-5 avg / career avg
    # Career avg (played games only)
    played_games = past_games[pd.to_numeric(past_games['numMinutes'], errors='coerce').fillna(0) > 0]
    
    for stat in stats:
        short_name = stat_name_map.get(stat, stat.lower())
        
        # Last 5 games avg
        if stat in past_games.columns:
            last_5 = pd.to_numeric(past_games[stat], errors='coerce').head(5).mean()
        else:
            last_5 = 0
        
        # Career avg (played games only)
        if stat in played_games.columns and len(played_games) > 0:
            career_avg = pd.to_numeric(played_games[stat], errors='coerce').mean()
        else:
            career_avg = 0
        
        # Trend ratio (avoid division by zero)
        if career_avg > 0:
            trend_ratio = last_5 / career_avg
        else:
            trend_ratio = 1.0  # Neutral if no career data
        
        result[f'{short_name}_trend_ratio'] = float(trend_ratio) if pd.notna(trend_ratio) else 1.0

    # 2. Back-to-back count in last 10 games
    # A back-to-back is when a player played on consecutive days
    last_10_games = past_games.head(10)
    if len(last_10_games) >= 2:
        dates = pd.to_datetime(last_10_games['gameDate'])
        played_mask = pd.to_numeric(last_10_games['numMinutes'], errors='coerce').fillna(0) > 0
        b2b_count = 0
        for i in range(1, len(dates)):
            if played_mask.iloc[i] and played_mask.iloc[i-1]:
                days_diff = (dates.iloc[i-1] - dates.iloc[i]).days
                if days_diff <= 2:  # Back-to-back or rest day between
                    b2b_count += 1
        result['b2b_count_last_10'] = float(b2b_count)
    else:
        result['b2b_count_last_10'] = 0.0
    
    return result


def _add_designed_player_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the designed player-level feature groups to a player-games frame.

    For each row, computes (using only games strictly BEFORE that row's date):
      - compute_raw_last_10_stats -> {short}_last_1 .. {short}_last_10 (15 stats)
      - compute_last_season_avg   -> {short}_last_season (14 stats)
      - compute_variance_features -> trend-ratio/b2b-count family (15)

    The head-to-head features (compute_h2h_raw_stats) are wired separately in
    engineer_features because they need full_dataset (all players' games).

    df is NOT reordered: the compute functions filter/sort internally, and the
    caller's positional columns (e.g. game_num) must stay aligned with the
    original frame. Results are built as a list of dicts + pd.concat (same
    pattern as the team-context code) to avoid SettingWithCopyWarning noise.
    """
    pg = df.copy()
    pg['gameDate'] = pd.to_datetime(pg['gameDate'], errors='coerce')

    results = []
    for _, row in pg.iterrows():
        game_date = row['gameDate']
        if pd.isna(game_date):
            results.append({})
            continue
        feats = {}
        feats.update(compute_raw_last_10_stats(pg, game_date))
        feats.update(compute_last_season_avg(pg, game_date))
        feats.update(compute_variance_features(pg, game_date))
        results.append(feats)

    feats_df = pd.DataFrame(results, index=df.index)
    df = pd.concat([df, feats_df], axis=1)

    # Neural nets propagate NaN; force every new column to finite float.
    for col in feats_df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    return df


def engineer_features(
    df: pd.DataFrame,
    team_aggregates: Optional[pd.DataFrame] = None,
    player_recent: Optional[pd.DataFrame] = None,
    full_dataset: Optional[pd.DataFrame] = None,
    teammate_window: int = 4,
    opponent_window: int = 4,
    injury_filter: bool = False,
    team_coords: Optional[dict] = None,
    top_n: int = 8,
    enable_topn: bool = False,
) -> pd.DataFrame:
    """
    Engineer features for training.
    
    Args:
        df: Player games dataframe
        team_aggregates: Pre-computed team aggregates (optional)
        player_recent: Pre-computed player recent stats (optional)
        full_dataset: Full dataset for per-player context (optional)
        teammate_window: Number of recent games per player to consider for teammate selection (default: 4)
        opponent_window: Number of recent games per player to consider for opponent selection (default: 4)
        injury_filter: Whether to filter out injured players from teammate/opponent selection (default: False)
        team_coords: Dict mapping team_code to coords (optional, loaded from DB if not provided)
    
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()

    # Normalize full_dataset's gameDate to datetime once: callers may pass a raw
    # Kaggle frame with string dates (e.g. train_player.load_player_data). All
    # team-context and h2h computations compare full_dataset['gameDate'] < game_date.
    if (
        full_dataset is not None
        and 'gameDate' in full_dataset.columns
        and not pd.api.types.is_datetime64_any_dtype(full_dataset['gameDate'])
    ):
        full_dataset = full_dataset.copy()
        full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'], errors='coerce')

    # Load player position mapping for fallback when startingPosition is NaN
    player_positions = _get_player_positions()
    
    # Parse date
    df['date'] = pd.to_datetime(df['gameDate'])
    
    # Map to target names and convert to numeric
    df['MP'] = pd.to_numeric(df['numMinutes'], errors='coerce').fillna(0)
    df['STL'] = pd.to_numeric(df['steals'], errors='coerce').fillna(0)
    df['BLK'] = pd.to_numeric(df['blocks'], errors='coerce').fillna(0)
    df['TOV'] = pd.to_numeric(df['turnovers'], errors='coerce').fillna(0)
    df['FGM'] = pd.to_numeric(df['fieldGoalsMade'], errors='coerce').fillna(0)
    df['FGA'] = pd.to_numeric(df['fieldGoalsAttempted'], errors='coerce').fillna(0)
    df['3PM'] = pd.to_numeric(df['threePointersMade'], errors='coerce').fillna(0)
    df['3PA'] = pd.to_numeric(df['threePointersAttempted'], errors='coerce').fillna(0)
    df['FTM'] = pd.to_numeric(df['freeThrowsMade'], errors='coerce').fillna(0)
    df['FTA'] = pd.to_numeric(df['freeThrowsAttempted'], errors='coerce').fillna(0)
    df['OREB'] = pd.to_numeric(df['reboundsOffensive'], errors='coerce').fillna(0)
    df['DREB'] = pd.to_numeric(df['reboundsDefensive'], errors='coerce').fillna(0)
    df['AST'] = pd.to_numeric(df['assists'], errors='coerce').fillna(0)
    df['PF'] = pd.to_numeric(df['foulsPersonal'], errors='coerce').fillna(0)
    
    # Designed feature set (was: rolling _r5/_r10 averages, now replaced).
    # All four are point-in-time: each looks strictly at games BEFORE the current
    # row's date, so the target row's own stats never leak into its features.
    #   - compute_raw_last_10_stats: raw last-10 games incl. DNP (0-minute) rows
    #   - compute_last_season_avg:   prior-season averages (played games only)
    #   - compute_variance_features: trend-ratio/b2b-count
    #   - compute_h2h_raw_stats:     last-5 head-to-head matchups, both sides
    # Per-row cost is O(games) each; see _add_designed_player_features for the loop.
    df = _add_designed_player_features(df)

    # Shooting percentages - REMOVED (redundant with FGM/FGA and FTM/FTA)
    # df['fg_pct'] = df['fieldGoalsPercentage'].fillna(0)
    # df['ft_pct'] = df['freeThrowsPercentage'].fillna(0)
    
    # Temporal features
    df['days_rest'] = df['date'].diff().dt.days.fillna(2).clip(lower=0)
    df['back_to_back'] = (df['days_rest'] <= 1).astype(int)
    # In-season game number: the game's number WITHIN ITS SEASON (1..~82,
    # resets each season), ranked by date. Season-year uses the same convention
    # as compute_last_season_avg: NBA seasons span Oct-Jun, so a game in
    # month >= 7 belongs to the season ending that year, else the previous.
    # Computed in DATE order within each season-year (robust to unsorted input
    # rows and the NaT-date rows some parquets carry); results are assigned back
    # by index label, which pandas aligns regardless of row order. fillna keeps
    # the columns finite for unparseable-date rows (groupby drops NaN keys).
    season_year = df['date'].dt.year.where(df['date'].dt.month >= 7, df['date'].dt.year - 1)
    _mins = pd.to_numeric(df['numMinutes'], errors='coerce').fillna(0.0)
    _order = pd.DataFrame({'_sy': season_year, '_d': df['date'], '_m': _mins},
                          index=df.index).sort_values(['_sy', '_d'], kind='mergesort')
    # game_num = 1-based position within the season-year, by date.
    df['game_num'] = _order.groupby('_sy').cumcount().add(1).fillna(1)
    # season_minutes_to_date = backward-looking cumulative numMinutes within the
    # season: sum for games STRICTLY BEFORE this game (excludes the current
    # game's minutes — numMinutes/MP is a target leak). cumsum-within-group minus
    # the current row == sum of strictly-preceding rows, so a season's first game
    # correctly gets 0 and no cross-season shift is needed.
    _sea_min = _order.groupby('_sy')['_m'].cumsum() - _order['_m']
    df['season_minutes_to_date'] = _sea_min.fillna(0.0)
    # df['season_pct'] = df['game_num'] / len(df)  # REMOVED - redundant with game_num
    
    # Day of week encoding (sin/cos for cyclical pattern)
    df['day_of_week'] = df['date'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Sanitize NaNs from unparseable dates or missing box scores
    # (RF tolerates NaNs via tree splits; neural nets propagate them to NaN outputs)
    nan_feature_cols = ['day_of_week', 'day_of_week_sin', 'day_of_week_cos']
    for col in nan_feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Opponent team / position (tokenized categorical codes, int8).
    # These are metadata encodings, NOT model features: get_feature_columns()
    # excludes them explicitly (its dtype filter would silently drop int8).
    if 'opponentteamName' in df.columns:
        df['opponent_team'] = df['opponentteamName'].astype('category').cat.codes

    # Player position (tokenized)
    if 'startingPosition' in df.columns:
        df['position'] = df['startingPosition'].astype('category').cat.codes
    
    # Player age and experience features
    # These will be populated by the caller using player_demographics module
    if 'player_age' not in df.columns:
        df['player_age'] = 0.0  # Float
    if 'nba_experience' not in df.columns:
        df['nba_experience'] = 0.0  # Float, years of experience
    
    # Home/Away (known before game)
    df['is_home'] = df['home'].fillna(0)
    
    # REMOVED: is_win - can't know game result when predicting
    
    # Load team coordinates if not provided
    if team_coords is None:
        team_coords = _get_team_coords()
    
    # Load player positions for top-n context
    player_positions = _get_player_positions()
    
    # Load player height/weight for top-n context (personId -> (height_inches, weight_lbs))
    player_height_weights = _get_player_height_weights()
    
    # Player demographics (age/experience) loading is deferred to the
    # generalized-model pipeline: load_player_demographics() is inherently
    # per-slug (queries app.db `players` by player_slug) and there is no bulk
    # variant nor a reliable slug here. compute_topn_context treats
    # player_demographics as unused/compatibility-only, so pass None.
    player_demographics = None
    
    # SYMMETRIC TEAM CONTEXT: Compute ALL team features for both player's team and opponent
    # This ensures parity by construction: one function, called twice, with different prefixes
    if 'playerteamName' in df.columns and 'opponentteamName' in df.columns and full_dataset is not None:
        # Pre-group the full frame by team ONCE so the per-row compute_team_context
        # calls below slice ~one team's games instead of rescanning the whole frame.
        # Without this the loop is O(player_rows x full_dataset) -- minutes for a
        # single player; with it, seconds. Built once, reused for every row.
        team_index = _build_team_index(full_dataset)
        team_context_list = []
        opp_context_list = []
        
        for idx, row in df.iterrows():
            game_date = row['date']
            team_name = row.get('playerteamName', '')
            opp_team = row.get('opponentteamName', '')
            is_home = row.get('is_home', 0)
            
            if not team_name or not opp_team or pd.isna(game_date):
                # Default values if missing. BOTH lists must receive an entry or the
                # two DataFrames below diverge in length and pd.concat raises.
                team_context_list.append({
                    'team_pts_avg': 0, 'team_reb_avg': 0, 'team_ast_avg': 0,
                    'team_stl_avg': 0, 'team_blk_avg': 0, 'team_tov_avg': 0,
                    'team_fg_pct': 0, 'team_ft_pct': 0, 'team_3p_pct': 0,
                    'team_points_allowed': 0, 'team_win_pct': 0.5,
                    'team_travel_distance': 0, 'team_elevation_change': 0, 'team_timezone_change': 0,
                    'team_days_off': 2, 'team_back_to_back': 0
                })
                opp_context_list.append({
                    'opp_pts_avg': 0, 'opp_reb_avg': 0, 'opp_ast_avg': 0,
                    'opp_stl_avg': 0, 'opp_blk_avg': 0, 'opp_tov_avg': 0,
                    'opp_fg_pct': 0, 'opp_ft_pct': 0, 'opp_3p_pct': 0,
                    'opp_points_allowed': 0, 'opp_win_pct': 0.5,
                    'opp_travel_distance': 0, 'opp_elevation_change': 0, 'opp_timezone_change': 0,
                    'opp_days_off': 2, 'opp_back_to_back': 0
                })
                continue
            
            # Compute team context for player's team
            team_ctx = compute_team_context(
                team_name=team_name,
                game_date=game_date,
                full_dataset=full_dataset,
                team_coords=team_coords,
                window=4,
                team_index=team_index
            )
            
            # Compute team context for opponent team
            opp_ctx = compute_team_context(
                team_name=opp_team,
                game_date=game_date,
                full_dataset=full_dataset,
                team_coords=team_coords,
                window=4,
                team_index=team_index
            )
            
            # Add to lists with prefixes
            team_context_list.append({
                'team_pts_avg': team_ctx['pts_avg'],
                'team_reb_avg': team_ctx['reb_avg'],
                'team_ast_avg': team_ctx['ast_avg'],
                'team_stl_avg': team_ctx['stl_avg'],
                'team_blk_avg': team_ctx['blk_avg'],
                'team_tov_avg': team_ctx['tov_avg'],
                'team_fg_pct': team_ctx['fg_pct'],
                'team_ft_pct': team_ctx['ft_pct'],
                'team_3p_pct': team_ctx['3p_pct'],
                'team_points_allowed': team_ctx['points_allowed'],
                'team_win_pct': team_ctx['win_pct'],
                'team_travel_distance': team_ctx['travel_distance'],
                'team_elevation_change': team_ctx['elevation_change'],
                'team_timezone_change': team_ctx['timezone_change'],
                'team_days_off': team_ctx['days_off'],
                'team_back_to_back': team_ctx['back_to_back']
            })
            
            opp_context_list.append({
                'opp_pts_avg': opp_ctx['pts_avg'],
                'opp_reb_avg': opp_ctx['reb_avg'],
                'opp_ast_avg': opp_ctx['ast_avg'],
                'opp_stl_avg': opp_ctx['stl_avg'],
                'opp_blk_avg': opp_ctx['blk_avg'],
                'opp_tov_avg': opp_ctx['tov_avg'],
                'opp_fg_pct': opp_ctx['fg_pct'],
                'opp_ft_pct': opp_ctx['ft_pct'],
                'opp_3p_pct': opp_ctx['3p_pct'],
                'opp_points_allowed': opp_ctx['points_allowed'],
                'opp_win_pct': opp_ctx['win_pct'],
                'opp_travel_distance': opp_ctx['travel_distance'],
                'opp_elevation_change': opp_ctx['elevation_change'],
                'opp_timezone_change': opp_ctx['timezone_change'],
                'opp_days_off': opp_ctx['days_off'],
                'opp_back_to_back': opp_ctx['back_to_back']
            })
        
        # Combine and add to dataframe
        team_context_df = pd.DataFrame(team_context_list, index=df.index)
        opp_context_df = pd.DataFrame(opp_context_list, index=df.index)
        df = pd.concat([df, team_context_df, opp_context_df], axis=1)
    else:
        # Fallback if full_dataset not available
        for prefix in ['team', 'opp']:
            for stat in ['pts_avg', 'reb_avg', 'ast_avg', 'stl_avg', 'blk_avg', 'tov_avg', 
                        'fg_pct', 'ft_pct', '3p_pct', 'points_allowed']:
                df[f'{prefix}_{stat}'] = 0
            df[f'{prefix}_win_pct'] = 0.5
            df[f'{prefix}_travel_distance'] = 0
            df[f'{prefix}_elevation_change'] = 0
            df[f'{prefix}_days_off'] = 2
            df[f'{prefix}_back_to_back'] = 0
    
    # Head-to-head history: last-5 matchups between the two teams, BOTH sides.
    # Replaces the old scalar h2h_team_score/h2h_opp_score block.
    # NOTE: compute_h2h_raw_stats reads individual player-game rows from
    # full_dataset, so these are per-player-row stats in those matchups,
    # not true team totals.
    h2h_stat_names = ['pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'pm', 'is_home']
    h2h_columns = [
        f'{prefix}_{stat}_{i}'
        for prefix in ('h2h', 'opp_h2h')
        for stat in h2h_stat_names
        for i in range(1, 6)
    ]

    if 'playerteamName' in df.columns and 'opponentteamName' in df.columns and full_dataset is not None:
        # Pre-filter full_dataset once per unique team pair: compute_h2h_raw_stats
        # only reads rows where the two teams face each other, so this is
        # semantically identical and avoids re-scanning the full dataset for
        # every game row.
        pair_cache = {}
        h2h_list = []

        for idx, row in df.iterrows():
            game_date = row['date']
            team_a = row.get('playerteamName', '')
            team_b = row.get('opponentteamName', '')

            if pd.isna(team_a) or pd.isna(team_b) or not team_a or not team_b or pd.isna(game_date):
                h2h_list.append({col: 0.0 for col in h2h_columns})
                continue

            key = tuple(sorted((team_a, team_b)))
            if key not in pair_cache:
                pair_cache[key] = full_dataset[
                    ((full_dataset['playerteamName'] == team_a) & (full_dataset['opponentteamName'] == team_b)) |
                    ((full_dataset['playerteamName'] == team_b) & (full_dataset['opponentteamName'] == team_a))
                ]
            pair_ds = pair_cache[key]

            feats = compute_h2h_raw_stats(team_a, team_b, game_date, pair_ds, n_games=5, prefix='h2h')
            feats.update(compute_h2h_raw_stats(team_b, team_a, game_date, pair_ds, n_games=5, prefix='opp_h2h'))
            h2h_list.append(feats)

        h2h_df = pd.DataFrame(h2h_list, index=df.index)
        df = pd.concat([df, h2h_df], axis=1)
    else:
        # Zero-pad the SAME columns so the schema is stable with/without full_dataset
        for col in h2h_columns:
            df[col] = 0.0
    
    # SYMMETRIC TOP-N CONTEXT: Compute top-N teammate and opponent features
    # This function is called twice: once for teammates, once for opponents
    # Disabled by default (enable_topn=False preserves batch_train behavior)
    if enable_topn and 'playerteamName' in df.columns and 'opponentteamName' in df.columns and full_dataset is not None:
        # Build the zero/template dict ONCE before the loop to avoid the
        # IndexError on the first missing-team row (teammate_stats[0] is empty).
        # Both the teammate AND opponent lists must receive an entry for every
        # row, same class of bug as the opp_context_list crash fixed earlier.
        zero_template = compute_topn_context('', pd.Timestamp.now(), pd.DataFrame(), top_n=top_n)
        teammate_zero = {f'teammate_{k.split(f"top{top_n}_")[1]}': 0 for k in zero_template}
        opponent_zero = {f'opponent_{k.split(f"top{top_n}_")[1]}': 0 for k in zero_template}

        teammate_stats = []
        opponent_stats = []

        for idx, row in df.iterrows():
            game_date = row['date']
            team_name = row.get('playerteamName', '')
            opp_team = row.get('opponentteamName', '')
            player_id = row.get('personId', None)

            if not team_name or not opp_team or pd.isna(game_date):
                # Pad with zeros — use pre-built template copies
                teammate_stats.append(dict(teammate_zero))
                opponent_stats.append(dict(opponent_zero))
                continue

            # Compute top-N teammates (excluding the target player)
            teammate_ctx = compute_topn_context(
                team_name=team_name,
                game_date=game_date,
                full_dataset=full_dataset,
                exclude_player_id=player_id,
                window=teammate_window,
                top_n=top_n,
                injury_filter=injury_filter,
                player_positions=player_positions,
                player_demographics=player_demographics,
                player_height_weights=player_height_weights,
                team_index=team_index
            )

            # Compute top-N opponents
            opponent_ctx = compute_topn_context(
                team_name=opp_team,
                game_date=game_date,
                full_dataset=full_dataset,
                exclude_player_id=None,  # Don't exclude anyone for opponents
                window=opponent_window,
                top_n=top_n,
                injury_filter=injury_filter,
                player_positions=player_positions,
                player_demographics=player_demographics,
                player_height_weights=player_height_weights,
                team_index=team_index
            )

            # Add with prefixes
            teammate_stats.append({f'teammate_{k.split(f"top{top_n}_")[1]}': v for k, v in teammate_ctx.items()})
            opponent_stats.append({f'opponent_{k.split(f"top{top_n}_")[1]}': v for k, v in opponent_ctx.items()})

        teammate_df = pd.DataFrame(teammate_stats, index=df.index)
        opponent_df = pd.DataFrame(opponent_stats, index=df.index)
        df = pd.concat([df, teammate_df, opponent_df], axis=1)
    else:
        # Pad with zeros if disabled or no full_dataset
        # Generate the full feature template for padding
        sample_ctx = compute_topn_context('', pd.Timestamp.now(), pd.DataFrame(), top_n=top_n)
        for k in sample_ctx:
            df[f'teammate_{k.split(f"top{top_n}_")[1]}'] = 0
            df[f'opponent_{k.split(f"top{top_n}_")[1]}'] = 0

    return df


def _legacy_feature_columns(df: pd.DataFrame) -> list:
    """REFERENCE ONLY — pre-P1 exclusion-list feature selection.

    Kept so ``test_feature_registry.py`` can prove ``BaseFeatureSet.for_rf()``
    is behavior-identical (same columns, same order) to the legacy implementation
    that ``get_feature_columns`` used before the feature-architecture P1 wiring.
    Production paths use ``get_feature_columns`` -> ``BaseFeatureSet.for_rf()``.
    Do not call this directly.
    """
    # Exclude targets, metadata, and actual game stats (we only use rolling averages as inputs)
    exclude_cols = (
        TARGETS +
        ['date', 'gameDate', 'comment', 'gameId', 'personId',
         'firstName', 'lastName', 'playerteamCity', 'playerteamName',
         'opponentteamCity', 'opponentteamName', 'gameType', 'gameLabel',
         'gameSubLabel', 'seriesGameNumber', 'playerteamId', 'opponentteamId',
         'startingPosition', 'fieldGoalsAttempted', 'fieldGoalsMade',
         'threePointersAttempted', 'threePointersMade', 'freeThrowsAttempted',
         'freeThrowsMade', 'reboundsDefensive', 'reboundsOffensive',
         'foulsPersonal', 'plusMinusPoints', 'gameDateTimeEst', 'win', 'home',
         # Exclude actual game stats (these are targets, not inputs)
         'MP', 'STL', 'BLK', 'TOV', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB', 'AST', 'PF',
         # Exclude raw stat columns that we don't use
         'numMinutes', 'points', 'reboundsTotal', 'assists', 'steals', 'blocks', 'turnovers',
         'fieldGoalsPercentage', 'threePointersPercentage', 'freeThrowsPercentage',
         # Tokenized categorical codes (int8 metadata, not model features; the
         # dtype filter below would silently drop them anyway)
         'opponent_team', 'position']
    )

    return [c for c in df.columns
            if c not in exclude_cols and df[c].dtype in [np.float64, np.int64, int, float]]


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Get list of feature columns (excluding targets and metadata).

    Delegates to the typed feature base (P1 of docs/feature_architecture.md):
    ``BaseFeatureSet(df).for_rf()`` is the tree-safe projection. Behavior is
    preserved — ``test_feature_registry.py`` enforces equivalence with the legacy
    exclusion-list implementation (``_legacy_feature_columns``).

    Args:
        df: DataFrame with engineered features

    Returns:
        List of feature column names
    """
    return BaseFeatureSet(df).for_rf()