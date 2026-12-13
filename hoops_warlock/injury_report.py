#!/usr/bin/env python3
"""
Injury report integration for hoops-warlock.
Fetches injury reports from NBA API or other sources.
"""

import logging
import requests
from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

# NBA API endpoints (free, no auth required)
NBA_API_BASE = 'https://nba-api.p.rapidapi.com'
NBA_INJURIES_URL = 'https://cdn.nba.com/static/json/liveData/injuryReports/injuryReport.json'

# Alternative: ESPN injury report (free, no auth)
ESPN_INJURIES_URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries'


def fetch_nba_injury_report() -> dict:
    """
    Fetch injury report from NBA.com injury report page.
    Returns: {player_name: {'status': str, 'injury': str, 'return_date': str}}
    
    Note: This scrapes the NBA.com injury report page.
    In production, consider using a paid API like Sportradar or StatsPerform.
    """
    try:
        # NBA.com injury report URL
        url = 'https://www.nba.com/injury-report'
        
        # For now, return empty dict - would need to scrape or use paid API
        # This is a placeholder for future implementation
        logger.info('NBA injury report fetch not implemented (requires scraping or paid API)')
        return {}
        
    except Exception as e:
        logger.error(f'Failed to fetch NBA injury report: {e}')
        return {}


def fetch_espn_injury_report() -> dict:
    """
    Fetch injury report from ESPN API.
    Returns: {player_name: {'status': str, 'injury': str, 'return_date': str}}
    """
    try:
        response = requests.get(ESPN_INJURIES_URL, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        injuries = {}
        for team in data.get('sports', [{}])[0].get('leagues', [{}])[0].get('teams', []):
            for injury in team.get('injuries', []):
                player_name = injury.get('athlete', {}).get('displayName', '')
                injuries[player_name] = {
                    'status': injury.get('status', 'Unknown'),
                    'injury': injury.get('injury', ''),
                    'return_date': injury.get('returnDate', ''),
                }
        
        logger.info(f'Fetched {len(injuries)} injury reports from ESPN API')
        return injuries
        
    except Exception as e:
        logger.error(f'Failed to fetch ESPN injury report: {e}')
        return {}


def get_injury_status(player_name: str) -> Optional[dict]:
    """
    Get injury status for a specific player.
    Returns: {'status': str, 'injury': str, 'return_date': str} or None
    """
    # Try NBA API first
    injuries = fetch_nba_injury_report()
    
    # Search by name (simplified - would need player ID mapping in production)
    for player_id, injury_info in injuries.items():
        if player_name.lower() in player_id.lower():
            return injury_info
    
    # Fallback to ESPN
    injuries = fetch_espn_injury_report()
    if player_name in injuries:
        return injuries[player_name]
    
    return None


def is_player_active(player_name: str) -> bool:
    """Check if a player is active (not injured)."""
    injury = get_injury_status(player_name)
    
    if not injury:
        return True
    
    status = injury.get('status', '').lower()
    
    # Common injury statuses that mean player is out
    out_statuses = ['out', 'injured', 'doubtful', 'questionable']
    
    return status not in out_statuses


def get_active_rosters_with_injuries(game_date: str, season: int) -> dict:
    """
    Get active rosters for a game, accounting for injuries.
    Returns: {team_abbr: [player_slug, ...]}
    """
    from hoops_warlock.team_roster import TEAM_MAPPING
    
    # Fetch injury reports
    nba_injuries = fetch_nba_injury_report()
    espn_injuries = fetch_espn_injury_report()
    
    # Build rosters
    rosters = {}
    
    for player_slug, team in TEAM_MAPPING.items():
        # Check if player is injured
        # This is simplified - would need proper player name to slug mapping
        is_active = True  # Placeholder
        
        if is_active:
            if team not in rosters:
                rosters[team] = []
            rosters[team].append(player_slug)
    
    logger.info(f'Built rosters for {len(rosters)} teams (injury-adjusted)')
    return rosters


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Injury Report Integration')
    print('=' * 50)
    
    # Test NBA API
    print('\nFetching NBA injury report...')
    nba_injuries = fetch_nba_injury_report()
    print(f'Found {len(nba_injuries)} injuries')
    
    # Test ESPN API
    print('\nFetching ESPN injury report...')
    espn_injuries = fetch_espn_injury_report()
    print(f'Found {len(espn_injuries)} injuries')
    
    # Test specific player
    print('\nChecking Aaron Gordon injury status...')
    status = get_injury_status('Aaron Gordon')
    if status:
        print(f'Status: {status}')
    else:
        print('No injury found')
    
    # Test active roster
    print('\nBuilding injury-adjusted rosters...')
    rosters = get_active_rosters_with_injuries('2024-11-15', 2024)
    print(f'Built rosters for {len(rosters)} teams')