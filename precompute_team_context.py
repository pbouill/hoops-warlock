#!/usr/bin/env python3
"""
Pre-compute team context for all team-game combinations and cache to parquet files.

This eliminates the need for team parquet files during training and reduces memory pressure.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
from tqdm import tqdm
import sys

# Add the current directory to the path so we can import hoops_warlock
sys.path.insert(0, str(Path(__file__).parent))

from hoops_warlock.feature_engineering import compute_team_context

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
TEAM_PARQUET_DIR = DATA_DIR / "team_parquet"
CACHE_DIR = DATA_DIR / "team_context_cache"
CACHE_DIR.mkdir(exist_ok=True)

def load_team_coords():
    """Load team coordinates from the home court table."""
    try:
        home_court_df = pd.read_parquet(DATA_DIR / "home_court_table.parquet")
        team_coords = {}
        for _, row in home_court_df.iterrows():
            team_coords[row['team_name']] = {
                'latitude': row['latitude'],
                'longitude': row['longitude'],
                'elevation_feet': row['elevation_feet'],
                'timezone': row['timezone']
            }
        return team_coords
    except Exception as e:
        logger.error(f"Failed to load home court table: {e}")
        return {}

def precompute_team_context():
    """Pre-compute team context for all team-game combinations."""
    
    logger.info("Loading team coordinates...")
    team_coords = load_team_coords()
    logger.info(f"Loaded coordinates for {len(team_coords)} teams")
    
    logger.info("Loading full dataset...")
    # Load the full dataset for context computation
    full_dataset = pd.read_parquet(DATA_DIR / "players_parquet_clean")
    logger.info(f"Loaded full dataset: {len(full_dataset)} rows")
    
    logger.info("Loading team parquet files...")
    team_files = list(TEAM_PARQUET_DIR.glob("*.parquet"))
    logger.info(f"Found {len(team_files)} team files")
    
    total_contexts = 0
    
    for team_file in tqdm(team_files, desc="Processing teams"):
        team_name = team_file.stem
        
        # Load team data
        try:
            team_df = pd.read_parquet(team_file)
            team_df['gameDate'] = pd.to_datetime(team_df['gameDate'])
        except Exception as e:
            logger.error(f"Failed to load {team_file}: {e}")
            continue
        
        # Pre-compute context for each game
        team_contexts = []
        
        for _, game_row in tqdm(team_df.iterrows(), desc=f"Games for {team_name}", leave=False):
            game_date = game_row['gameDate']
            
            try:
                # Compute team context for this game
                context = compute_team_context(
                    team_name=team_name,
                    game_date=game_date,
                    full_dataset=full_dataset,
                    team_coords=team_coords
                )
                
                # Add game date and team name for lookup
                context['game_date'] = game_date
                context['team_name'] = team_name
                
                team_contexts.append(context)
                
            except Exception as e:
                logger.warning(f"Failed to compute context for {team_name} on {game_date}: {e}")
                continue
        
        if team_contexts:
            # Save to cache
            context_df = pd.DataFrame(team_contexts)
            cache_file = CACHE_DIR / f"{team_name}_context.parquet"
            context_df.to_parquet(cache_file, index=False)
            total_contexts += len(context_df)
            logger.info(f"Saved {len(context_df)} contexts for {team_name}")
    
    logger.info(f"Pre-computation complete: {total_contexts} total contexts")

if __name__ == "__main__":
    precompute_team_context()