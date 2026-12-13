#!/usr/bin/env python3
"""
Real injury report scraper using Basketball-Reference player pages.
Scrapes injury history from player game logs and box scores.
"""

import re
import time
import logging
import requests
from datetime import datetime, timedelta
from typing import Optional
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO

from hoops_warlock.injury_backfill import InjuryReport, init_injury_db, parse_injury_text
from hoops_warlock.stats_cache import PlayerGameStats
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
}

BR = 'https://www.basketball-reference.com'


def fetch(url: str, retries: int = 3, delay: float = 3.0) -> Optional[str]:
    """Fetch URL with retries."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.text
            if r.status_code == 429:
                wait = delay * (attempt + 1)
                logger.warning(f'429 rate-limited, waiting {wait:.0f}s...')
                time.sleep(wait)
                continue
            logger.error(f'{url} -> {r.status_code}')
            return None
        except Exception as e:
            logger.error(f'{url} -> error: {e}')
            time.sleep(delay)
    return None


def scrape_player_injury_history(player_slug: str, season: int) -> list[dict]:
    """
    Scrape injury history for a player from Basketball-Reference.
    
    Basketball-Reference player pages have injury information in:
    1. Game log (games missed due to injury)
    2. Player page header (current injury status)
    3. News/articles section
    """
    logger.info(f'Scraping injury history for {player_slug} season {season}...')
    
    injuries = []
    
    # Get player game log
    url = f'{BR}/players/{player_slug[0]}/{player_slug}/gamelog/{season}/'
    html = fetch(url)
    
    if not html:
        logger.warning(f'Failed to fetch game log for {player_slug}')
        return injuries
    
    try:
        # Parse game log to find missed games
        tables = pd.read_html(StringIO(html))
        
        # Look for game log table
        for table in tables:
            if 'Date' in table.columns and 'Result' in table.columns:
                # Check for injury-related notes
                for _, row in table.iterrows():
                    result = str(row.get('Result', ''))
                    notes = str(row.get('Notes', ''))
                    
                    # Look for injury indicators
                    if 'injur' in notes.lower() or 'out' in result.lower():
                        injuries.append({
                            'player_slug': player_slug,
                            'player_name': player_slug,  # Would need to map to real name
                            'injury_type': notes,
                            'injury_status': 'Out',
                            'report_date': row['Date'].strftime('%Y-%m-%d') if hasattr(row['Date'], 'strftime') else str(row['Date']),
                            'raw_text': f'{notes} - Out',
                        })
        
        logger.info(f'Found {len(injuries)} injuries for {player_slug}')
        
    except Exception as e:
        logger.error(f'Failed to parse game log for {player_slug}: {e}')
    
    return injuries


def scrape_nba_com_injury_report() -> list[dict]:
    """
    Scrape current injury report from NBA.com.
    
    NBA.com has an injury report page that lists current injuries.
    """
    logger.info('Scraping NBA.com injury report...')
    
    injuries = []
    
    url = 'https://www.nba.com/injury-report'
    html = fetch(url)
    
    if not html:
        logger.warning('Failed to fetch NBA.com injury report')
        return injuries
    
    try:
        soup = BeautifulSoup(html, 'html.parser')
        
        # Look for injury report table
        # NBA.com uses a specific structure for injury reports
        injury_sections = soup.find_all('div', {'class': 'injury-report'})
        
        for section in injury_sections:
            # Parse player name, injury type, status
            player_elem = section.find('h3') or section.find('h4')
            injury_elem = section.find('p') or section.find('span')
            
            if player_elem and injury_elem:
                player_name = player_elem.get_text(strip=True)
                injury_text = injury_elem.get_text(strip=True)
                
                injuries.append({
                    'player_name': player_name,
                    'injury_type': injury_text,
                    'injury_status': 'Unknown',
                    'report_date': datetime.now().strftime('%Y-%m-%d'),
                    'raw_text': f'{injury_text}',
                })
        
        logger.info(f'Found {len(injuries)} injuries from NBA.com')
        
    except Exception as e:
        logger.error(f'Failed to parse NBA.com injury report: {e}')
    
    return injuries


def backfill_real_injuries(seasons: list[int], player_slugs: list[str]):
    """
    Backfill real injury reports for players across seasons.
    
    This scrapes actual injury data from Basketball-Reference and NBA.com.
    """
    logger.info(f'Backfilling real injury reports for {len(player_slugs)} players across {len(seasons)} seasons')
    
    all_injuries = []
    
    # Scrape player game logs for injury history
    for player_slug in player_slugs:
        for season in seasons:
            player_injuries = scrape_player_injury_history(player_slug, season)
            all_injuries.extend(player_injuries)
            
            # Rate limiting
            time.sleep(1)
    
    # Scrape current injury report from NBA.com
    current_injuries = scrape_nba_com_injury_report()
    all_injuries.extend(current_injuries)
    
    # Parse and store
    with SessionLocal() as session:
        for injury_data in all_injuries:
            # Parse the injury text
            parsed = parse_injury_text(injury_data['raw_text'])
            
            # Calculate expected return date
            report_date = datetime.strptime(injury_data['report_date'], '%Y-%m-%d')
            if parsed['expected_return_days']:
                expected_return = report_date + timedelta(days=parsed['expected_return_days'])
                expected_return_str = expected_return.strftime('%Y-%m-%d')
            else:
                expected_return_str = None
            
            # Check if already exists
            existing = session.query(InjuryReport).filter_by(
                player_slug=injury_data.get('player_slug', ''),
                report_date=injury_data['report_date'],
                injury_type=injury_data['injury_type'],
            ).first()
            
            if existing:
                continue  # Skip if already exists
            
            # Save to database
            injury = InjuryReport(
                player_slug=injury_data.get('player_slug', ''),
                player_name=injury_data['player_name'],
                injury_type=injury_data['injury_type'],
                injury_status=injury_data['injury_status'],
                report_date=injury_data['report_date'],
                expected_return_date=expected_return_str,
                expected_return_days=parsed['expected_return_days'],
                parsed_confidence=parsed['confidence'],
                raw_text=injury_data['raw_text'],
                created_at=datetime.now().isoformat(),
            )
            session.add(injury)
        
        session.commit()
    
    logger.info(f'Backfilled {len(all_injuries)} real injury reports')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Real Injury Report Scraper')
    print('=' * 50)
    
    # Initialize database
    init_injury_db()
    
    # Get list of players from cache
    with SessionLocal() as session:
        players = session.query(PlayerGameStats.player_slug).distinct().limit(10).all()
        player_slugs = [p[0] for p in players]
    
    print(f'\nScraping injury history for {len(player_slugs)} players...')
    print(f'Players: {player_slugs[:5]}...')
    
    # Backfill for recent seasons
    seasons = [2024, 2025]
    backfill_real_injuries(seasons, player_slugs)
    
    # Show results
    with SessionLocal() as session:
        count = session.query(InjuryReport).count()
        print(f'\nTotal injury reports in database: {count}')
        
        # Show sample
        injuries = session.query(InjuryReport).limit(5).all()
        print('\nSample injury reports:')
        for injury in injuries:
            print(f'  {injury.report_date}: {injury.player_name} - {injury.injury_type} ({injury.injury_status})')
            if injury.expected_return_date:
                print(f'    Expected return: {injury.expected_return_date}')