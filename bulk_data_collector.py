#!/usr/bin/env python3
"""
Bulk NBA data collection for hoops-warlock.
Downloads historical player stats from multiple sources and loads into SQLite cache.

Sources:
1. Kaggle NBA Stats dataset (1947-present, Basketball-Reference data)
2. nba_api (stats.nba.com, game-level data)

Usage:
    python bulk_data_collector.py --source kaggle --seasons 2020-2025
    python bulk_data_collector.py --source nba_api --seasons 2020-2025
    python bulk_data_collector.py --source all --seasons 2020-2025
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

# Import cache models
from hoops_warlock.stats_cache import PlayerGameStats, TeamGameStats, Base


def init_db():
    """Create all tables."""
    Base.metadata.create_all(engine)
    logger.info('Database tables created/verified')


def download_kaggle_dataset():
    """Download the Kaggle NBA Stats dataset."""
    try:
        import kagglehub
        
        logger.info('Downloading Kaggle NBA Stats dataset...')
        path = kagglehub.dataset_download('sumitrodatta/nba-aba-baa-stats')
        logger.info(f'Dataset downloaded to: {path}')
        return path
    except Exception as e:
        logger.error(f'Failed to download Kaggle dataset: {e}')
        return None


def load_kaggle_data(dataset_path: str, seasons: list[int]):
    """Load player stats from Kaggle dataset into SQLite."""
    path = Path(dataset_path)
    
    # Key files we need:
    # - Player Per Game.csv (per game stats)
    # - Advanced.csv (advanced metrics)
    # - Player Totals.csv (season totals)
    
    per_game_file = path / 'Player Per Game.csv'
    advanced_file = path / 'Advanced.csv'
    totals_file = path / 'Player Totals.csv'
    
    if not per_game_file.exists():
        logger.error(f'Per game file not found: {per_game_file}')
        return
    
    logger.info(f'Loading per game stats from {per_game_file}')
    df = pd.read_csv(per_game_file)
    
    # Filter to requested seasons
    df = df[df['season'] >= seasons[0]]
    df = df[df['season'] <= seasons[1]]
    
    logger.info(f'Loaded {len(df)} player-season records for {seasons[0]}-{seasons[1]}')
    
    # Load into database
    with SessionLocal() as session:
        for _, row in df.iterrows():
            # Check if already exists
            existing = session.query(PlayerGameStats).filter_by(
                player_slug=row['player_id'],
                season=int(row['season'])
            ).first()
            
            if existing:
                continue  # Skip if already cached
            
            # Convert to our schema
            game = PlayerGameStats(
                player_slug=row['player_id'],
                season=int(row['season']),
                game_date=f"{int(row['season'])}-season",  # Aggregate by season for now
                opponent=' league ',
                is_home=1,
                result='',
                mp=row.get('mp_per_game', 0),
                gs=row.get('gs', 0),
                pts=row.get('pts_per_game', 0),
                trb=row.get('trb_per_game', 0),
                ast=row.get('ast_per_game', 0),
                stl=row.get('stl_per_game', 0),
                blk=row.get('blk_per_game', 0),
                tov=row.get('tov_per_game', 0),
                pf=row.get('pf_per_game', 0),
                fg=row.get('fg_per_game', 0),
                fga=row.get('fga_per_game', 0),
                three_pt=row.get('3p_per_game', 0),
                three_pta=row.get('3pa_per_game', 0),
                ft=row.get('ft_per_game', 0),
                fta=row.get('fta_per_game', 0),
                orb=row.get('orb_per_game', 0),
                drb=row.get('drb_per_game', 0),
                gmsc=row.get('gmsc', 0),
                fantasy_points=calculate_fantasy_points(row),
                scraped_at=datetime.now().isoformat()
            )
            session.add(game)
        
        session.commit()
    
    logger.info(f'Loaded {len(df)} player-season records into database')


def calculate_fantasy_points(row) -> float:
    """Calculate fantasy points from per-game stats."""
    pts = row.get('pts_per_game', 0) or 0
    trb = row.get('trb_per_game', 0) or 0
    ast = row.get('ast_per_game', 0) or 0
    stl = row.get('stl_per_game', 0) or 0
    blk = row.get('blk_per_game', 0) or 0
    tov = row.get('tov_per_game', 0) or 0
    
    return pts * 1.0 + trb * 1.2 + ast * 1.5 + stl * 3.0 + blk * 3.0 + tov * -1.0


def load_nba_api_data(seasons: list[int]):
    """Load game-level data from nba_api."""
    try:
        from nba_api.stats.endpoints import leaguegamelog, playergamelog, commonteamyears
        
        logger.info('Loading data from nba_api...')
        
        for season in range(seasons[0], seasons[1] + 1):
            logger.info(f'Loading season {season}...')
            
            # Get league game log
            try:
                game_log = leaguegamelog.LeagueGameLog(
                    season=season,
                    season_type_all_star='Regular Season',
                    player_or_team_abbreviation='P'
                )
                df = game_log.get_data_frames()[0]
                
                logger.info(f'  Loaded {len(df)} player game logs')
                
                # Load into database
                with SessionLocal() as session:
                    for _, row in df.iterrows():
                        # Parse player ID
                        player_name = row.get('PLAYER_NAME', '')
                        player_slug = name_to_slug(player_name)
                        
                        # Parse date
                        game_date = row.get('GAME_DATE', '')
                        if not game_date:
                            continue
                        
                        # Check if already exists
                        existing = session.query(PlayerGameStats).filter_by(
                            player_slug=player_slug,
                            season=season,
                            game_date=game_date
                        ).first()
                        
                        if existing:
                            continue
                        
                        # Convert to our schema
                        game = PlayerGameStats(
                            player_slug=player_slug,
                            season=season,
                            game_date=game_date,
                            opponent=row.get('MATCHUP', ''),
                            is_home=1 if '@' not in row.get('MATCHUP', '') else 0,
                            result=row.get('PLUS_MINUS', ''),
                            mp=float(row.get('MIN', '0:00').split(':')[0]) + float(row.get('MIN', '0:00').split(':')[1]) / 60 if ':' in str(row.get('MIN', '')) else 0,
                            gs=1 if row.get('START_POSITION') else 0,
                            pts=float(row.get('PTS', 0) or 0),
                            trb=float(row.get('REB', 0) or 0),
                            ast=float(row.get('AST', 0) or 0),
                            stl=float(row.get('STL', 0) or 0),
                            blk=float(row.get('BLK', 0) or 0),
                            tov=float(row.get('TOV', 0) or 0),
                            pf=float(row.get('PF', 0) or 0),
                            fg=float(row.get('FGM', 0) or 0),
                            fga=float(row.get('FGA', 0) or 0),
                            three_pt=float(row.get('FG3M', 0) or 0),
                            three_pta=float(row.get('FG3A', 0) or 0),
                            ft=float(row.get('FTM', 0) or 0),
                            fta=float(row.get('FTA', 0) or 0),
                            orb=float(row.get('OREB', 0) or 0),
                            drb=float(row.get('DREB', 0) or 0),
                            gmsc=float(row.get('GmSc', 0) or 0),
                            fantasy_points=calculate_fantasy_points_nba(row),
                            scraped_at=datetime.now().isoformat()
                        )
                        session.add(game)
                    
                    session.commit()
                    
            except Exception as e:
                logger.error(f'  Failed to load season {season}: {e}')
                continue
                
    except ImportError:
        logger.error('nba_api not installed. Run: uv pip install nba-api')


def calculate_fantasy_points_nba(row) -> float:
    """Calculate fantasy points from nba_api row."""
    pts = float(row.get('PTS', 0) or 0)
    trb = float(row.get('REB', 0) or 0)
    ast = float(row.get('AST', 0) or 0)
    stl = float(row.get('STL', 0) or 0)
    blk = float(row.get('BLK', 0) or 0)
    tov = float(row.get('TOV', 0) or 0)
    
    return pts * 1.0 + trb * 1.2 + ast * 1.5 + stl * 3.0 + blk * 3.0 + tov * -1.0


def name_to_slug(name: str) -> str:
    """Convert player name to basketball-reference slug."""
    # Simple conversion - may need refinement
    parts = name.lower().split()
    if len(parts) < 2:
        return name.lower().replace(' ', '')
    
    first = parts[0]
    last = parts[-1]
    
    # Remove special characters
    last = ''.join(c for c in last if c.isalnum())
    first_initial = first[0] if first else ''
    
    return f"{last[:5]}{first_initial[:3]}01"


def get_cache_status():
    """Show current cache status."""
    with SessionLocal() as session:
        player_count = session.query(PlayerGameStats).count()
        team_count = session.query(TeamGameStats).count()
        
        # Get season range
        seasons = session.query(PlayerGameStats.season).distinct().all()
        season_list = sorted([s[0] for s in seasons])
        
        # Get player count
        players = session.query(PlayerGameStats.player_slug).distinct().count()
        
        print(f'\nCache Status:')
        print(f'  Player game records: {player_count:,}')
        print(f'  Team game records: {team_count:,}')
        print(f'  Unique players: {players:,}')
        print(f'  Seasons: {season_list}')


def main():
    parser = argparse.ArgumentParser(description='Bulk NBA data collection')
    parser.add_argument('--source', choices=['kaggle', 'nba_api', 'all'], default='all',
                        help='Data source to use')
    parser.add_argument('--seasons', type=str, default='2020-2025',
                        help='Season range (e.g., 2020-2025)')
    parser.add_argument('--status', action='store_true',
                        help='Show cache status and exit')
    
    args = parser.parse_args()
    
    if args.status:
        get_cache_status()
        return
    
    # Parse seasons
    try:
        start, end = map(int, args.seasons.split('-'))
        seasons = [start, end]
    except:
        logger.error('Invalid season format. Use YYYY-YYYY')
        return
    
    init_db()
    
    if args.source in ['kaggle', 'all']:
        dataset_path = download_kaggle_dataset()
        if dataset_path:
            load_kaggle_data(dataset_path, seasons)
    
    if args.source in ['nba_api', 'all']:
        load_nba_api_data(seasons)
    
    get_cache_status()


if __name__ == '__main__':
    main()