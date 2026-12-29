#!/usr/bin/env python3
"""
Player demographics data loader.

Loads player age, experience, and position data from the database for feature
engineering. Provides:
  - load_player_demographics(player_slug): per-slug age/experience (as of a date)
  - load_demographics_bulk(player_slugs): one-query static attributes for a
    cross-player cohort (position, birth_date, draft_year, first-game date)
  - _age_experience_at(...): shared age/experience math so training pipelines
    can compute demographics as of each game date (leakage-safe) instead of
    leaking today's age into past games.
"""

import sqlite3
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional
import logging

from hoops_warlock.paths import DB_PATH

logger = logging.getLogger(__name__)

# Columns the bulk loader pulls (static per-player attributes).
_PLAYERS_COLS = ("player_slug, position, birth_date, draft_year, "
                 "kaggle_data_start_date, height_inches, weight_lbs")


def _age_experience_at(birth_date_str, draft_year, kaggle_start_date_str, reference_date):
    """Compute (player_age, nba_experience) as of reference_date.

    Single source of truth for the demographics math, shared by
    load_player_demographics and the cross-player pipeline. Age is fractional
    years since birth; experience is years since draft (NBA season starts
    ~October), falling back to first-game date when draft_year is missing/-1.
    """
    age = 0.0
    experience = 0.0

    if birth_date_str:
        try:
            birth_date = pd.to_datetime(birth_date_str)
            age = max(0.0, float((reference_date - birth_date).days / 365.25))
        except Exception:  # noqa: BLE001
            logger.warning("Error calculating age from birth_date")

    if draft_year and draft_year > 0:
        try:
            experience = max(0.0, float(
                (reference_date.year - draft_year) + (reference_date.month - 10) / 12.0
            ))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Error calculating experience from draft_year {draft_year}: {e}")
    elif kaggle_start_date_str:
        try:
            first_game = pd.to_datetime(kaggle_start_date_str)
            experience = max(0.0, float((reference_date - first_game).days / 365.25))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Error calculating experience from first game: {e}")

    return age, experience


def load_player_demographics(player_slug: str, as_of_date: str = None) -> Dict:
    """
    Load player demographics (age, experience) from the database.
    
    Args:
        player_slug: Player slug (e.g., 'tatumj01')
        as_of_date: Date to calculate demographics as of (YYYY-MM-DD). 
                    If None, uses current date.
    
    Returns:
        Dict with player demographics
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT birth_date, draft_year, kaggle_data_start_date
            FROM players 
            WHERE player_slug = ?
        ''', (player_slug,))
        
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            logger.warning(f"Player {player_slug} not found in database")
            return {'player_age': 0.0, 'nba_experience': 0.0}
        
        birth_date_str, draft_year, kaggle_start_date = row
        
        # Use as_of_date if provided, otherwise current date
        if as_of_date:
            reference_date = pd.to_datetime(as_of_date)
        else:
            reference_date = pd.to_datetime(datetime.now().strftime('%Y-%m-%d'))
        
        age, experience = _age_experience_at(
            birth_date_str, draft_year, kaggle_start_date, reference_date
        )
        demographics = {'player_age': age, 'nba_experience': experience}
        
        logger.info(
            f"Loaded demographics for {player_slug} as of {as_of_date or 'today'}: "
            f"age={age:.1f}, experience={experience:.1f}"
        )
        return demographics
        
    except Exception as e:
        logger.error(f"Error loading player demographics for {player_slug}: {e}")
        return {'player_age': 0.0, 'nba_experience': 0.0}


def load_demographics_bulk(player_slugs: Optional[List[str]] = None) -> Dict[str, Dict]:
    """Bulk-load static player attributes for a cohort (or all players).

    One query instead of N per-slug calls — the cross-player (generalized)
    pipeline needs demographics + position for many players. Returns the raw
    attributes; age/experience are time-varying and computed downstream via
    _age_experience_at as of each game date, so nothing leaks future info.

    Args:
        player_slugs: cohort slugs to load; None = every player in app.db.

    Returns:
        {player_slug: {'position': str|None, 'birth_date': str|None,
                       'draft_year': int|None, 'kaggle_data_start_date': str|None,
                       'height_inches': int|None, 'weight_lbs': int|None}}
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        if player_slugs:
            placeholders = ','.join('?' * len(player_slugs))
            cursor.execute(
                f'SELECT {_PLAYERS_COLS} FROM players WHERE player_slug IN ({placeholders})',
                list(player_slugs),
            )
        else:
            cursor.execute(f'SELECT {_PLAYERS_COLS} FROM players')
        rows = cursor.fetchall()
        conn.close()

        result = {
            slug: {
                'position': pos,
                'birth_date': bd,
                'draft_year': dy,
                'kaggle_data_start_date': ksd,
                'height_inches': h,
                'weight_lbs': w,
            }
            for slug, pos, bd, dy, ksd, h, w in rows
        }
        logger.info(f"Bulk-loaded demographics for {len(result)} players")
        return result
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error bulk-loading demographics: {e}")
        return {}


def add_player_demographics(df: pd.DataFrame, player_slug: str, use_game_dates: bool = False) -> pd.DataFrame:
    """
    Add player demographics (age, experience) to a dataframe.
    
    Args:
        df: Player games dataframe
        player_slug: Player slug
        use_game_dates: If True, calculate demographics as of each game date (for training).
                       If False, use current date (for prediction).
    
    Returns:
        DataFrame with added demographic features
    """
    df = df.copy()
    
    if use_game_dates and 'gameDate' in df.columns:
        # For training: calculate demographics per game date
        ages = []
        experiences = []
        for _, row in df.iterrows():
            game_date = row['gameDate']
            if pd.notna(game_date):
                date_str = pd.to_datetime(game_date).strftime('%Y-%m-%d')
            else:
                date_str = None
            demo = load_player_demographics(player_slug, as_of_date=date_str)
            ages.append(demo['player_age'])
            experiences.append(demo['nba_experience'])
        
        df['player_age'] = ages
        df['nba_experience'] = experiences
    else:
        # For prediction: use current date
        demographics = load_player_demographics(player_slug)
        df['player_age'] = demographics['player_age']
        df['nba_experience'] = demographics['nba_experience']
    
    return df


# Example usage:
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    # Test with Tatum
    demographics = load_player_demographics('tatumj01')
    print(f"Tatum demographics: {demographics}")
    
    # Test with Gordon
    demographics = load_player_demographics('gordoa01')
    print(f"Gordon demographics: {demographics}")

    # Bulk-load a small cohort (cross-player pipeline prereq)
    bulk = load_demographics_bulk(['tatumj01', 'gordoa01', 'jamesl01'])
    print(f"Bulk cohort ({len(bulk)}): {bulk}")