#!/usr/bin/env python3
"""
Build comprehensive team roster mapping from cache.
Parses team codes from opponent field to map players to teams.
"""

import re
import logging
from collections import defaultdict
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def parse_team_from_opponent(opponent_str: str) -> str:
    """
    Parse team code from opponent string.
    
    Examples:
    - "DEN vs. UTA" -> "DEN"
    - "ORL vs. PHX" -> "ORL"
    - "DEN @ CHA" -> "DEN"
    - "LAL @ BOS" -> "LAL"
    """
    if not opponent_str:
        return None
    
    # Extract team code (first 3 characters before space or @)
    match = re.match(r'^([A-Z]{3})\s', opponent_str)
    if match:
        return match.group(1)
    
    return None


def build_team_mapping_from_cache() -> dict[str, str]:
    """
    Build player -> team mapping from game data.
    
    Parses team codes from the opponent field to determine which team each player is on.
    """
    logger.info('Building team mapping from cache...')
    
    with SessionLocal() as session:
        # Get all games
        games = session.query(PlayerGameStats).filter(
            ~PlayerGameStats.game_date.like('%season%')
        ).all()
        
        logger.info(f'Analyzing {len(games)} games...')
        
        # Build mapping
        team_mapping = {}
        
        for game in games:
            player_slug = game.player_slug
            opponent_str = game.opponent
            
            if not opponent_str:
                continue
            
            # Parse team from opponent string
            team = parse_team_from_opponent(opponent_str)
            
            if team:
                team_mapping[player_slug] = team
        
        logger.info(f'Built mapping for {len(team_mapping)} players')
        
        # Show team distribution
        team_counts = defaultdict(int)
        for team in team_mapping.values():
            team_counts[team] += 1
        
        print(f'\nTeam distribution:')
        for team, count in sorted(team_counts.items(), key=lambda x: -x[1]):
            print(f'  {team}: {count} players')
        
        return team_mapping


def save_team_mapping(team_mapping: dict[str, str]):
    """Save team mapping to a file for later use."""
    import json
    
    output_file = 'team_mapping.json'
    
    with open(output_file, 'w') as f:
        json.dump(team_mapping, f, indent=2)
    
    logger.info(f'Saved team mapping to {output_file}')


def load_team_mapping() -> dict[str, str]:
    """Load team mapping from file."""
    import json
    import os
    
    mapping_file = 'team_mapping.json'
    
    if not os.path.exists(mapping_file):
        return {}
    
    with open(mapping_file, 'r') as f:
        return json.load(f)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Team Roster Mapping from Cache')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Build mapping
    team_mapping = build_team_mapping_from_cache()
    
    # Save to file
    save_team_mapping(team_mapping)
    
    print(f'\n✅ Built team mapping for {len(team_mapping)} players')
    print(f'✅ Saved to team_mapping.json')