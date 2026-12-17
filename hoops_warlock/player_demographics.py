#!/usr/bin/env python3
"""
Player demographics data loader.

Loads player age and experience data from the database for feature engineering.
"""

import sqlite3
import pandas as pd
from datetime import datetime
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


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
        conn = sqlite3.connect('app.db')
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
        
        demographics = {
            'player_age': 0.0,
            'nba_experience': 0.0
        }
        
        # Use as_of_date if provided, otherwise current date
        if as_of_date:
            reference_date = pd.to_datetime(as_of_date)
        else:
            reference_date = pd.to_datetime(datetime.now().strftime('%Y-%m-%d'))
        
        # Calculate age as of reference date (fractional years since last birthday)
        if birth_date_str:
            try:
                birth_date = pd.to_datetime(birth_date_str)
                # Calculate exact age in years (including fractional part)
                age_years = (reference_date - birth_date).days / 365.25
                demographics['player_age'] = max(0.0, float(age_years))
            except Exception as e:
                logger.warning(f"Error calculating age for {player_slug}: {e}")
        
        # Calculate NBA experience
        # Prefer draft year if valid, otherwise use first game date
        if draft_year and draft_year > 0:
            try:
                # Experience = years since draft (as float for partial years)
                experience = (reference_date.year - draft_year) + \
                           (reference_date.month - 10) / 12.0  # NBA season starts ~October
                demographics['nba_experience'] = max(0.0, float(experience))
            except Exception as e:
                logger.warning(f"Error calculating experience for {player_slug}: {e}")
        elif kaggle_start_date:
            # Fallback: use first game date
            try:
                first_game_date = pd.to_datetime(kaggle_start_date)
                experience = (reference_date - first_game_date).days / 365.25
                demographics['nba_experience'] = max(0.0, float(experience))
            except Exception as e:
                logger.warning(f"Error calculating experience from first game for {player_slug}: {e}")
        
        logger.info(f"Loaded demographics for {player_slug} as of {as_of_date or 'today'}: age={demographics['player_age']:.1f}, experience={demographics['nba_experience']:.1f}")
        return demographics
        
    except Exception as e:
        logger.error(f"Error loading player demographics for {player_slug}: {e}")
        return {'player_age': 0.0, 'nba_experience': 0.0}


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