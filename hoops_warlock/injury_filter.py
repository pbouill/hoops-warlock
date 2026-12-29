#!/usr/bin/env python3
"""
Shared injury filtering utilities.

Provides methods to filter out injured players from various contexts:
- Feature engineering (teammate/opponent selection)
- Lineup optimization
- Forecasting
"""

import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Set, Optional
import logging

from hoops_warlock.paths import DB_PATH

logger = logging.getLogger(__name__)


def get_injured_players_on_date(
    team_name: str,
    target_date: str,
    db_path: str = str(DB_PATH),
    include_day_to_day: bool = False
) -> Set[str]:
    """
    Get set of player slugs (bbref-style) who were injured on a specific date.
    
    Returns ALL injured players (not filtered by team) since the caller
    will filter by team when selecting top 8 teammates/opponents.
    
    Args:
        team_name: Team name (kept for API compatibility, not used for filtering)
        target_date: Date to check (YYYY-MM-DD format)
        db_path: Path to SQLite database
        include_day_to_day: Whether to include day-to-day injuries (default: False)
    
    Returns:
        Set of player slugs (bbref-style) who were injured on that date
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get ALL injury reports active on the target date
    # No team filtering here - the caller filters by team context
    query = """
        SELECT player_slug, injury_status, report_date, expected_return_date
        FROM injury_reports
        WHERE report_date <= ?
        AND (
            expected_return_date IS NULL 
            OR expected_return_date > ?
            OR injury_status IN ('Out', 'Day-To-Day', 'Probable')
        )
    """
    
    cursor.execute(query, [target_date, target_date])
    injured_reports = cursor.fetchall()
    
    conn.close()
    
    # Filter based on injury status
    injured_players = set()
    for player_slug, injury_status, report_date, expected_return_date in injured_reports:
        # Skip if we don't want day-to-day injuries
        if not include_day_to_day and injury_status == 'Day-To-Day':
            continue
        
        # Skip if we don't want probable injuries
        if not include_day_to_day and injury_status == 'Probable':
            continue
        
        injured_players.add(player_slug)
    
    logger.debug(f"Found {len(injured_players)} injured players for {team_name} on {target_date}")
    return injured_players


def filter_out_injured_players(
    player_ids: List[int],
    team_name: str,
    target_date: str,
    player_slug_mapping: dict,
    db_path: str = str(DB_PATH),
    include_day_to_day: bool = False
) -> List[int]:
    """
    Filter out injured players from a list of player IDs.
    
    Args:
        player_ids: List of player IDs (personId from Kaggle dataset)
        team_name: Team name (e.g., 'Denver Nuggets')
        target_date: Date to check (YYYY-MM-DD format)
        player_slug_mapping: Dict mapping personId to player_slug
        db_path: Path to SQLite database
        include_day_to_day: Whether to include day-to-day injuries (default: False)
    
    Returns:
        List of player IDs excluding injured players
    """
    injured_slugs = get_injured_players_on_date(
        team_name=team_name,
        target_date=target_date,
        db_path=db_path,
        include_day_to_day=include_day_to_day
    )
    
    if not injured_slugs:
        return player_ids
    
    # Convert injured slugs to personIds (normalize to string for comparison)
    injured_ids = set()
    for person_id, player_slug in player_slug_mapping.items():
        if player_slug in injured_slugs:
            injured_ids.add(str(person_id))
    
    # Filter out injured players (normalize player_ids to string for comparison)
    filtered_ids = [pid for pid in player_ids if str(pid) not in injured_ids]
    
    logger.debug(f"Filtered out {len(injured_ids)} injured players, {len(filtered_ids)} remaining")
    return filtered_ids


def get_player_slug_mapping(db_path: str = str(DB_PATH)) -> dict:
    """
    Get mapping of personId to bbref_slug from the database.
    
    Uses the players table which has bbref_slug matching injury_reports.player_slug.
    Falls back to nba_players if players table doesn't have the mapping.
    
    Args:
        db_path: Path to SQLite database
    
    Returns:
        Dict mapping personId (int/str) to bbref_slug (str)
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # First try players table (has bbref_slug that matches injury_reports)
    cursor.execute("""
        SELECT kaggle_person_id, bbref_slug FROM players 
        WHERE kaggle_person_id IS NOT NULL AND bbref_slug IS NOT NULL
    """)
    rows = cursor.fetchall()
    
    mapping = {}
    for row in rows:
        # Normalize person_id to string for consistent lookup
        pid = str(row[0]).replace('.0', '') if row[0] else None
        if pid:
            mapping[pid] = row[1]
    
    # Also add nba_players mapping as fallback (for players not in players table)
    cursor.execute("""
        SELECT kaggle_player_id, player_slug FROM nba_players 
        WHERE kaggle_player_id IS NOT NULL
    """)
    rows = cursor.fetchall()
    for row in rows:
        pid = str(row[0]).replace('.0', '') if row[0] else None
        if pid and pid not in mapping:
            mapping[pid] = row[1]
    
    conn.close()
    
    logger.debug(f"Loaded player slug mapping with {len(mapping)} entries")
    return mapping


def is_player_injured(
    player_slug: str,
    target_date: str,
    db_path: str = str(DB_PATH),
    include_day_to_day: bool = False
) -> bool:
    """
    Check if a specific player was injured on a specific date.
    
    Args:
        player_slug: Player slug (e.g., 'gordoa01')
        target_date: Date to check (YYYY-MM-DD format)
        db_path: Path to SQLite database
        include_day_to_day: Whether to include day-to-day injuries (default: False)
    
    Returns:
        True if player was injured on that date
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get injury reports for this player
    cursor.execute("""
        SELECT injury_status, report_date, expected_return_date
        FROM injury_reports
        WHERE player_slug = ?
        AND report_date <= ?
        AND (
            expected_return_date IS NULL 
            OR expected_return_date > ?
            OR injury_status IN ('Out', 'Day-To-Day', 'Probable')
        )
    """, (player_slug, target_date, target_date))
    
    injured_reports = cursor.fetchall()
    conn.close()
    
    for injury_status, report_date, expected_return_date in injured_reports:
        # Skip if we don't want day-to-day injuries
        if not include_day_to_day and injury_status == 'Day-To-Day':
            continue
        
        # Skip if we don't want probable injuries
        if not include_day_to_day and injury_status == 'Probable':
            continue
        
        return True
    
    return False


# Example usage:
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    # Example: Check if Aaron Gordon was injured on 2024-12-15
    injured = is_player_injured('gordoa01', '2024-12-15')
    print(f"Aaron Gordon injured on 2024-12-15: {injured}")
    
    # Example: Get all injured players for Denver Nuggets on 2024-12-15
    injured_players = get_injured_players_on_date('Denver Nuggets', '2024-12-15')
    print(f"Injured players for Denver Nuggets on 2024-12-15: {injured_players}")
    
    # Example: Filter out injured players from a list
    player_ids = [203932, 203999, 1628983]  # Example personIds
    slug_mapping = get_player_slug_mapping()
    filtered = filter_out_injured_players(player_ids, 'Denver Nuggets', '2024-12-15', slug_mapping)
    print(f"Filtered player IDs: {filtered}")