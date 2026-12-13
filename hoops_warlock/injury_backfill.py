#!/usr/bin/env python3
"""
Injury report backfill and classification system.
Parses injury report text into structured timelines.
"""

import re
import logging
from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    __abstract__ = True


class InjuryReport(Base):
    """Cached injury report data."""
    __tablename__ = 'injury_reports'
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_slug: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    player_name: Mapped[str] = mapped_column(String(100), nullable=False)
    injury_type: Mapped[str] = mapped_column(String(100), nullable=False)
    injury_status: Mapped[str] = mapped_column(String(50), nullable=False)  # Out, Day-to-day, Probable, etc.
    report_date: Mapped[str] = mapped_column(String(10), nullable=False)  # YYYY-MM-DD
    expected_return_date: Mapped[Optional[str]] = mapped_column(String(10))  # YYYY-MM-DD
    expected_return_days: Mapped[Optional[int]] = mapped_column(Integer)  # Days until return
    parsed_confidence: Mapped[float] = mapped_column(default=0.0)  # 0-1 confidence in parsing
    raw_text: Mapped[str] = mapped_column(Text, default='')
    created_at: Mapped[str] = mapped_column(String(30), default='')
    
    def __repr__(self):
        return f'<InjuryReport {self.player_name} {self.injury_type} {self.injury_status}>'


def init_injury_db():
    """Create injury report tables."""
    Base.metadata.create_all(engine)
    logger.info('Injury report tables created/verified')


def parse_injury_text(text: str) -> dict:
    """
    Parse injury report text into structured data.
    
    Examples:
    - "Right knee soreness - Out for 2-3 weeks" -> {'status': 'Out', 'duration': '2-3 weeks'}
    - "Left ankle sprain - Day-to-day" -> {'status': 'Day-to-day', 'duration': None}
    - "Rest - Probable" -> {'status': 'Probable', 'duration': None}
    """
    result = {
        'status': 'Unknown',
        'duration': None,
        'expected_return_days': None,
        'confidence': 0.0,
    }
    
    text_lower = text.lower()
    
    # Parse status
    if 'out' in text_lower or 'ruled out' in text_lower:
        result['status'] = 'Out'
        result['confidence'] = 0.9
    elif 'day-to-day' in text_lower or 'dtd' in text_lower:
        result['status'] = 'Day-to-day'
        result['confidence'] = 0.9
    elif 'probable' in text_lower:
        result['status'] = 'Probable'
        result['confidence'] = 0.8
    elif 'questionable' in text_lower:
        result['status'] = 'Questionable'
        result['confidence'] = 0.8
    elif 'rest' in text_lower:
        result['status'] = 'Rest'
        result['confidence'] = 0.7
    
    # Parse duration
    duration_patterns = [
        (r'(\d+)-(\d+)\s*weeks?', lambda m: (int(m.group(1)) + int(m.group(2))) // 2 * 7),
        (r'(\d+)\s*weeks?', lambda m: int(m.group(1)) * 7),
        (r'(\d+)-(\d+)\s*days?', lambda m: (int(m.group(1)) + int(m.group(2))) // 2),
        (r'(\d+)\s*days?', lambda m: int(m.group(1))),
        (r'season[- ]ending', lambda m: 365),  # Assume end of season
        (r'out for season', lambda m: 365),
    ]
    
    for pattern, extractor in duration_patterns:
        match = re.search(pattern, text_lower)
        if match:
            result['expected_return_days'] = extractor(match)
            result['duration'] = match.group(0)
            result['confidence'] = max(result['confidence'], 0.8)
            break
    
    return result


def backfill_injury_reports():
    """
    Backfill injury reports from historical data.
    
    This would:
    1. Scrape historical injury reports from Basketball-Reference or NBA.com
    2. Parse injury text into structured data
    3. Store in injury_reports table
    
    For now, this is a placeholder that creates sample data.
    """
    logger.info('Backfilling injury reports...')
    
    # Sample injury data (in production, this would come from scraping)
    sample_injuries = [
        {
            'player_slug': 'gordoa01',
            'player_name': 'Aaron Gordon',
            'injury_type': 'Right knee soreness',
            'injury_status': 'Out',
            'report_date': '2024-11-15',
            'raw_text': 'Right knee soreness - Out for 2-3 weeks',
        },
        {
            'player_slug': 'jokicni01',
            'player_name': 'Nikola Jokic',
            'injury_type': 'Left ankle sprain',
            'injury_status': 'Day-to-day',
            'report_date': '2024-11-10',
            'raw_text': 'Left ankle sprain - Day-to-day',
        },
        {
            'player_slug': 'jamesl01',
            'player_name': 'LeBron James',
            'injury_type': 'Rest',
            'injury_status': 'Rest',
            'report_date': '2024-11-05',
            'raw_text': 'Rest - Probable',
        },
    ]
    
    with SessionLocal() as session:
        for injury_data in sample_injuries:
            # Parse the injury text
            parsed = parse_injury_text(injury_data['raw_text'])
            
            # Calculate expected return date
            report_date = datetime.strptime(injury_data['report_date'], '%Y-%m-%d')
            if parsed['expected_return_days']:
                expected_return = report_date + timedelta(days=parsed['expected_return_days'])
                expected_return_str = expected_return.strftime('%Y-%m-%d')
            else:
                expected_return_str = None
            
            # Save to database
            injury = InjuryReport(
                player_slug=injury_data['player_slug'],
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
    
    logger.info(f'Backfilled {len(sample_injuries)} injury reports')


def get_player_injury_history(player_slug: str) -> list[InjuryReport]:
    """Get injury history for a player."""
    with SessionLocal() as session:
        return session.query(InjuryReport).filter_by(
            player_slug=player_slug
        ).order_by(InjuryReport.report_date.desc()).all()


def is_player_injured(player_slug: str, game_date: str) -> bool:
    """Check if a player was injured on a specific date."""
    with SessionLocal() as session:
        injuries = session.query(InjuryReport).filter(
            InjuryReport.player_slug == player_slug,
            InjuryReport.report_date <= game_date
        ).order_by(InjuryReport.report_date.desc()).all()
        
        if not injuries:
            return False
        
        # Check most recent injury
        latest = injuries[0]
        
        # If player is out and expected return date is after game date, they're injured
        if latest.injury_status == 'Out' and latest.expected_return_date:
            return latest.expected_return_date > game_date
        
        # If day-to-day, assume injured
        if latest.injury_status == 'Day-to-day':
            return True
        
        return False


def get_injury_adjusted_roster(team: str, game_date: str) -> list[str]:
    """Get roster for a team, excluding injured players."""
    from hoops_warlock.team_roster import TEAM_MAPPING
    
    # Get all players on the team
    team_players = [slug for slug, t in TEAM_MAPPING.items() if t == team]
    
    # Filter out injured players
    active_players = []
    for player_slug in team_players:
        if not is_player_injured(player_slug, game_date):
            active_players.append(player_slug)
    
    return active_players


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Injury Report Backfill System')
    print('=' * 50)
    
    # Initialize database
    init_injury_db()
    
    # Backfill sample data
    backfill_injury_reports()
    
    # Test parsing
    print('\nTesting injury text parsing:')
    test_texts = [
        'Right knee soreness - Out for 2-3 weeks',
        'Left ankle sprain - Day-to-day',
        'Rest - Probable',
        'Left hamstring strain - Out for 4-6 weeks',
    ]
    
    for text in test_texts:
        parsed = parse_injury_text(text)
        print(f'  "{text}"')
        print(f'    Status: {parsed["status"]}')
        print(f'    Return days: {parsed["expected_return_days"]}')
        print(f'    Confidence: {parsed["confidence"]}')
    
    # Test injury history
    print('\nInjury history for Aaron Gordon:')
    history = get_player_injury_history('gordoa01')
    for injury in history:
        print(f'  {injury.report_date}: {injury.injury_type} ({injury.injury_status})')
        if injury.expected_return_date:
            print(f'    Expected return: {injury.expected_return_date}')
    
    # Test injury-adjusted roster
    print('\nInjury-adjusted roster for DEN on 2024-11-20:')
    roster = get_injury_adjusted_roster('DEN', '2024-11-20')
    print(f'  Active players: {roster}')