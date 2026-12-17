#!/usr/bin/env python3
"""
Infer injuries from game log gaps.
If a player stops playing for a period, they were likely injured.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy import func

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.injury_backfill import InjuryReport, parse_injury_text

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def infer_injuries_from_gaps(min_gap_days: int = 7) -> list[dict]:
    """
    Infer injuries from gaps in game logs.
    
    If a player plays, then stops for N+ days, then resumes,
    they were likely injured during that gap.
    """
    logger.info(f'Inferring injuries from gaps >= {min_gap_days} days...')
    
    inferred_injuries = []
    
    with SessionLocal() as session:
        # Get all players with game data
        players = session.query(PlayerGameStats.player_slug).distinct().all()
        player_slugs = [p[0] for p in players]
        
        logger.info(f'Checking {len(player_slugs)} players for injury gaps...')
        
        for player_slug in player_slugs:
            # Get all games for this player, sorted by date
            # Filter out season aggregates (game_date contains 'season')
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == player_slug,
                ~PlayerGameStats.game_date.like('%season%')
            ).order_by(PlayerGameStats.game_date).all()
            
            if len(games) < 2:
                continue
            
            # Find gaps
            for i in range(len(games) - 1):
                current_date = datetime.strptime(games[i].game_date, '%Y-%m-%d')
                next_date = datetime.strptime(games[i + 1].game_date, '%Y-%m-%d')
                
                gap_days = (next_date - current_date).days
                
                if gap_days >= min_gap_days:
                    # Found a gap - likely an injury
                    injury = {
                        'player_slug': player_slug,
                        'player_name': player_slug,  # Would need to map to real name
                        'injury_type': f'Inferred injury ({gap_days} day gap)',
                        'injury_status': 'Out',
                        'report_date': games[i].game_date,
                        'expected_return_date': games[i + 1].game_date,
                        'expected_return_days': gap_days,
                        'parsed_confidence': 0.7,  # Lower confidence since inferred
                        'raw_text': f'Gap from {games[i].game_date} to {games[i + 1].game_date} ({gap_days} days)',
                    }
                    inferred_injuries.append(injury)
        
        logger.info(f'Inferred {len(inferred_injuries)} injuries from gaps')
    
    return inferred_injuries


def backfill_inferred_injuries(min_gap_days: int = 7):
    """Backfill inferred injuries to database."""
    injuries = infer_injuries_from_gaps(min_gap_days)
    
    with SessionLocal() as session:
        for injury_data in injuries:
            # Check if already exists
            existing = session.query(InjuryReport).filter_by(
                player_slug=injury_data['player_slug'],
                report_date=injury_data['report_date'],
            ).first()
            
            if existing:
                continue  # Skip if already exists
            
            # Save to database
            injury = InjuryReport(
                player_slug=injury_data['player_slug'],
                player_name=injury_data['player_name'],
                injury_type=injury_data['injury_type'],
                injury_status=injury_data['injury_status'],
                report_date=injury_data['report_date'],
                expected_return_date=injury_data['expected_return_date'],
                expected_return_days=injury_data['expected_return_days'],
                parsed_confidence=injury_data['parsed_confidence'],
                raw_text=injury_data['raw_text'],
                created_at=datetime.now().isoformat(),
            )
            session.add(injury)
        
        session.commit()
    
    logger.info(f'Backfilled {len(injuries)} inferred injuries')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Injury Inference from Game Log Gaps')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Infer injuries from gaps >= 7 days
    backfill_inferred_injuries(min_gap_days=7)
    
    # Show results
    with SessionLocal() as session:
        count = session.query(InjuryReport).count()
        print(f'\nTotal injury reports in database: {count}')
        
        # Show sample
        injuries = session.query(InjuryReport).limit(10).all()
        print('\nSample inferred injuries:')
        for injury in injuries:
            print(f'  {injury.report_date}: {injury.player_name} - {injury.injury_type}')
            if injury.expected_return_date:
                print(f'    Expected return: {injury.expected_return_date} ({injury.expected_return_days} days)')