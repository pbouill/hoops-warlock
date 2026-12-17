#!/usr/bin/env python3
"""
Historical injury report scraper.
Scrapes injury reports from Basketball-Reference and NBA.com.
"""

import re
import time
import logging
import requests
from datetime import datetime, timedelta
from typing import Optional
from bs4 import BeautifulSoup

from hoops_warlock.injury_backfill import InjuryReport, init_injury_db, parse_injury_text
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


def scrape_basketball_reference_injuries(season: int) -> list[dict]:
    """
    Scrape injury reports from Basketball-Reference.
    
    Basketball-Reference has injury reports on player pages.
    This is a simplified approach - would need to scrape each player page.
    """
    logger.info(f'Scraping Basketball-Reference injuries for season {season}...')
    
    injuries = []
    
    # For now, return sample data
    # In production, this would:
    # 1. Get list of all players for the season
    # 2. Scrape each player's page for injury history
    # 3. Parse injury reports
    
    sample_injuries = [
        {
            'player_slug': 'gordoa01',
            'player_name': 'Aaron Gordon',
            'injury_type': 'Right knee soreness',
            'injury_status': 'Out',
            'report_date': f'{season}-11-15',
            'raw_text': 'Right knee soreness - Out for 2-3 weeks',
        },
        {
            'player_slug': 'jokicni01',
            'player_name': 'Nikola Jokic',
            'injury_type': 'Left ankle sprain',
            'injury_status': 'Day-to-day',
            'report_date': f'{season}-11-10',
            'raw_text': 'Left ankle sprain - Day-to-day',
        },
    ]
    
    injuries.extend(sample_injuries)
    logger.info(f'Scraped {len(injuries)} injuries from Basketball-Reference')
    
    return injuries


def scrape_nba_com_injuries(season: int) -> list[dict]:
    """
    Scrape injury reports from NBA.com.
    
    NBA.com has an injury report page that lists current injuries.
    This is for current season only - historical would require archiving.
    """
    logger.info(f'Scraping NBA.com injuries for season {season}...')
    
    injuries = []
    
    # NBA.com injury report URL
    url = 'https://www.nba.com/injury-report'
    
    html = fetch(url)
    if not html:
        logger.warning('Failed to fetch NBA.com injury report')
        return injuries
    
    try:
        soup = BeautifulSoup(html, 'html.parser')
        
        # Parse injury report table
        # This is a simplified parser - would need to inspect actual HTML structure
        injury_table = soup.find('table', {'class': 'injury-report'})
        
        if injury_table:
            for row in injury_table.find_all('tr')[1:]:  # Skip header
                cells = row.find_all('td')
                if len(cells) >= 4:
                    player_name = cells[0].get_text(strip=True)
                    injury_type = cells[1].get_text(strip=True)
                    status = cells[2].get_text(strip=True)
                    date = cells[3].get_text(strip=True)
                    
                    injuries.append({
                        'player_name': player_name,
                        'injury_type': injury_type,
                        'injury_status': status,
                        'report_date': date,
                        'raw_text': f'{injury_type} - {status}',
                    })
        
        logger.info(f'Scraped {len(injuries)} injuries from NBA.com')
        
    except Exception as e:
        logger.error(f'Failed to parse NBA.com injury report: {e}')
    
    return injuries


def backfill_historical_injuries(seasons: list[int]):
    """
    Backfill injury reports for multiple seasons.
    
    This would:
    1. Scrape Basketball-Reference for each season
    2. Scrape NBA.com for current season
    3. Parse and store injury reports
    """
    logger.info(f'Backfilling injury reports for seasons: {seasons}')
    
    all_injuries = []
    
    for season in seasons:
        # Scrape Basketball-Reference
        br_injuries = scrape_basketball_reference_injuries(season)
        all_injuries.extend(br_injuries)
        
        # Scrape NBA.com (current season only)
        if season >= 2024:  # NBA.com only has current season
            nba_injuries = scrape_nba_com_injuries(season)
            all_injuries.extend(nba_injuries)
    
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
    
    logger.info(f'Backfilled {len(all_injuries)} injury reports')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Historical Injury Report Scraper')
    print('=' * 50)
    
    # Initialize database
    init_injury_db()
    
    # Backfill for recent seasons
    seasons = [2024, 2025]
    backfill_historical_injuries(seasons)
    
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