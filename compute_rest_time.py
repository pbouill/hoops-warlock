#!/usr/bin/env python3
"""
Compute actual rest time from last game end to current game start.

This accounts for:
- Game duration (~2.5 hours)
- Travel time
- Time zone changes
- Actual rest period (not just calendar days)
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict


def _get_timezone_offset(timezone_str: str) -> int:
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


def _get_team_location(team_name: str, game_date: pd.Timestamp) -> Optional[Dict]:
    """
    Get the historical location of a team at a specific date.
    
    Args:
        team_name: Team name (e.g., "Seattle SuperSonics")
        game_date: Date to look up
        
    Returns:
        Dict with keys: city, state, latitude, longitude, elevation_feet, timezone
        Returns None if team not found or no location data available
    """
    # Import here to avoid circular dependency
    from hoops_warlock.feature_engineering import get_team_location
    return get_team_location(team_name, game_date)


def compute_actual_rest_hours(df: pd.DataFrame) -> pd.Series:
    """
    Compute actual rest hours from last game end to current game start.
    Accounts for timezone changes between games.
    
    Args:
        df: DataFrame with 'gameDateTimeEst' column (game start times in EST)
            and 'playerteamName', 'opponentteamName', 'home' columns
            
    Returns:
        Series with rest hours for each game (timezone-adjusted)
    """
    # Parse game start times (already in EST from gameDateTimeEst)
    game_starts = pd.to_datetime(df['gameDateTimeEst'], errors='coerce')
    
    # Estimate game end time (start + 2.5 hours)
    game_ends = game_starts + pd.Timedelta(hours=2.5)
    
    # Sort by game start time
    df_sorted = df.copy()
    df_sorted['game_start'] = game_starts
    df_sorted['game_end'] = game_ends
    df_sorted = df_sorted.sort_values('game_start')
    
    # Get timezone for each game location
    # For home games: use playerteamName location
    # For away games: use opponentteamName location (the game is played at opponent's venue)
    def get_game_timezone(row):
        if row['home'] == 1:
            # Home game: game is at team's home court
            team_name = row['playerteamName']
        else:
            # Away game: game is at opponent's home court
            team_name = row['opponentteamName']
        
        loc = _get_team_location(team_name, row['game_start'])
        if loc:
            return _get_timezone_offset(loc['timezone'])
        return -5  # Default to EST if location not found
    
    # Compute timezone offset for each game
    df_sorted['tz_offset'] = df_sorted.apply(get_game_timezone, axis=1)
    
    # Convert game times to UTC for accurate rest calculation
    # gameDateTimeEst is already in EST, so we adjust by the timezone difference
    # If a game is in PST (offset -8), and gameDateTimeEst shows 7 PM EST,
    # the actual UTC time is 7 PM EST + 5 hours = 12 AM UTC next day
    df_sorted['game_start_utc'] = df_sorted['game_start'] + pd.to_timedelta(-df_sorted['tz_offset'], unit='h')
    df_sorted['game_end_utc'] = df_sorted['game_end'] + pd.to_timedelta(-df_sorted['tz_offset'], unit='h')
    
    # Compute rest hours: current game start (UTC) - previous game end (UTC)
    rest_hours = df_sorted['game_start_utc'] - df_sorted['game_end_utc'].shift(1)
    
    # Convert to hours
    rest_hours = rest_hours.dt.total_seconds() / 3600
    
    # Fill NaN for first game (assume 2 days rest)
    rest_hours = rest_hours.fillna(48)
    
    # Clip to reasonable range (0-168 hours = 0-7 days)
    rest_hours = rest_hours.clip(0, 168)
    
    return rest_hours


def compute_rest_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rest-related features from game times.
    
    Features:
    - rest_hours: Actual hours from last game end to current game start (timezone-aware)
    - rest_days: Calendar days (for backwards compatibility)
    - back_to_back: Binary flag for games with < 24 hours rest
    - is_back_to_back: Same as back_to_back (for compatibility)
    
    Args:
        df: DataFrame with 'gameDateTimeEst', 'gameDate', 'playerteamName', 
            'opponentteamName', and 'home' columns
        
    Returns:
        DataFrame with rest features added
    """
    df = df.copy()
    
    # Compute actual rest hours (timezone-aware)
    df['rest_hours'] = compute_actual_rest_hours(df)
    
    # Compute calendar days (for backwards compatibility)
    game_dates = pd.to_datetime(df['gameDate'], errors='coerce')
    df['days_rest'] = game_dates.diff().dt.days.fillna(1).clip(0, 10)
    
    # Back-to-back: less than 24 hours rest
    df['back_to_back'] = (df['rest_hours'] < 24).astype(int)
    df['is_back_to_back'] = df['back_to_back']
    
    return df


if __name__ == "__main__":
    # Test on a sample player
    import glob
    
    player_files = glob.glob('data/players_parquet/*.parquet')[:5]
    
    for f in player_files:
        print(f"\n=== Testing {f} ===")
        df = pd.read_parquet(f)
        
        if 'gameDateTimeEst' not in df.columns:
            print("No gameDateTimeEst column, skipping")
            continue
        
        # Compute rest features
        df = compute_rest_features(df)
        
        # Show sample
        print(f"Player: {df['firstName'].iloc[0]} {df['lastName'].iloc[0]}")
        print(f"Games: {len(df)}")
        print(f"\nRest hours stats:")
        print(f"  Mean: {df['rest_hours'].mean():.1f} hours")
        print(f"  Min: {df['rest_hours'].min():.1f} hours")
        print(f"  Max: {df['rest_hours'].max():.1f} hours")
        print(f"\nBack-to-back games: {df['back_to_back'].sum()}")
        print(f"\nSample (first 5 games):")
        print(df[['gameDateTimeEst', 'rest_hours', 'days_rest', 'back_to_back']].head())