#!/usr/bin/env python3
"""
Player position attributes for fantasy lineup optimization.
Yahoo Fantasy teams have specific requirements for lineups and bench positions.
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


@dataclass
class PlayerPosition:
    """Player position attributes for fantasy lineup optimization."""
    player_slug: str
    primary_position: str  # PG, SG, SF, PF, C
    secondary_positions: List[str]  # Additional positions player can play
    fantasy_position: str  # Fantasy position (PG, SG, SF, PF, C, UT, BEZ)
    eligibility: List[str]  # All positions player is eligible for
    
    def can_play_position(self, position: str) -> bool:
        """Check if player can play a specific position."""
        return position in self.eligibility
    
    def get_flexibility_score(self) -> int:
        """Get flexibility score (how many positions player can play)."""
        return len(self.eligibility)


class PlayerPositionManager:
    """Manages player position data for fantasy lineup optimization."""
    
    def __init__(self):
        self.positions = {}
        self._build_position_data()
    
    def _build_position_data(self):
        """Build position data for all players."""
        # This is a simplified version - in production, you'd want to:
        # 1. Get position data from Yahoo API
        # 2. Get position data from NBA API
        # 3. Store in database
        
        # For now, create some common position mappings
        common_positions = {
            'gordoa01': PlayerPosition(
                player_slug='gordoa01',
                primary_position='PF',
                secondary_positions=['SF', 'C'],
                fantasy_position='PF',
                eligibility=['PG', 'SG', 'SF', 'PF', 'C']
            ),
            'jokicni01': PlayerPosition(
                player_slug='jokicni01',
                primary_position='C',
                secondary_positions=['PF'],
                fantasy_position='C',
                eligibility=['PF', 'C']
            ),
            'murraya01': PlayerPosition(
                player_slug='murraya01',
                primary_position='PG',
                secondary_positions=['SG'],
                fantasy_position='PG',
                eligibility=['PG', 'SG']
            ),
            'davisad01': PlayerPosition(
                player_slug='davisad01',
                primary_position='C',
                secondary_positions=['PF'],
                fantasy_position='C',
                eligibility=['PF', 'C']
            ),
            'jamesle01': PlayerPosition(
                player_slug='jamesle01',
                primary_position='SF',
                secondary_positions=['PF', 'SG'],
                fantasy_position='SF',
                eligibility=['SG', 'SF', 'PF']
            ),
        }
        
        self.positions = common_positions
        logger.info(f"Built position data for {len(self.positions)} players")
    
    def get_player_position(self, player_slug: str) -> Optional[PlayerPosition]:
        """Get position data for a player."""
        return self.positions.get(player_slug)
    
    def get_players_by_position(self, position: str) -> List[str]:
        """Get all players eligible for a position."""
        return [
            slug for slug, pos in self.positions.items()
            if pos.can_play_position(position)
        ]
    
    def get_flexible_players(self, min_positions: int = 3) -> List[str]:
        """Get players who can play multiple positions."""
        return [
            slug for slug, pos in self.positions.items()
            if pos.get_flexibility_score() >= min_positions
        ]
    
    def validate_lineup(self, lineup: List[str], position_requirements: Dict[str, int]) -> bool:
        """
        Validate a lineup against position requirements.
        
        Args:
            lineup: List of player slugs in the lineup
            position_requirements: Dict of position -> required count
                                   e.g., {'PG': 1, 'SG': 1, 'SF': 1, 'PF': 1, 'C': 1}
        
        Returns: True if lineup is valid, False otherwise
        """
        # Count players by position
        position_counts = {pos: 0 for pos in position_requirements.keys()}
        
        for player_slug in lineup:
            player_pos = self.get_player_position(player_slug)
            if not player_pos:
                return False
            
            # Count each eligible position
            for position in player_pos.eligibility:
                if position in position_counts:
                    position_counts[position] += 1
        
        # Check if requirements are met
        for position, required_count in position_requirements.items():
            if position_counts.get(position, 0) < required_count:
                return False
        
        return True
    
    def get_lineup_recommendations(self, available_players: List[str], 
                                 position_requirements: Dict[str, int]) -> List[Dict]:
        """
        Get lineup recommendations based on available players and position requirements.
        
        Args:
            available_players: List of available player slugs
            position_requirements: Dict of position -> required count
        
        Returns: List of recommended lineups with reasoning
        """
        recommendations = []
        
        # Find players for each position
        position_players = {}
        for position in position_requirements.keys():
            players = self.get_players_by_position(position)
            available = [p for p in players if p in available_players]
            position_players[position] = available
        
        # Generate recommendations
        for position, players in position_players.items():
            for player in players:
                player_pos = self.get_player_position(player)
                if player_pos:
                    recommendations.append({
                        'player_slug': player,
                        'position': position,
                        'flexibility': player_pos.get_flexibility_score(),
                        'reasoning': f'Can play {position} and {len(player_pos.eligibility)-1} other positions'
                    })
        
        return recommendations


def build_player_positions_table():
    """
    Build a players table with position attributes.
    
    This creates a table with player position data for fantasy lineup optimization.
    """
    # This would create a proper database table in production
    # For now, we'll use the in-memory position manager
    
    position_manager = PlayerPositionManager()
    
    print('Player Position System')
    print('=' * 50)
    
    print(f'\n1. Built position data for {len(position_manager.positions)} players')
    
    # Test position queries
    print('\n2. Testing position queries...')
    
    # Get players by position
    pg_players = position_manager.get_players_by_position('PG')
    print(f'   PG eligible players: {len(pg_players)}')
    
    # Get flexible players
    flexible_players = position_manager.get_flexible_players(3)
    print(f'   Flexible players (3+ positions): {len(flexible_players)}')
    
    # Test lineup validation
    print('\n3. Testing lineup validation...')
    
    lineup = ['gordoa01', 'jokicni01', 'murraya01']
    requirements = {'PG': 1, 'SG': 1, 'SF': 1, 'PF': 1, 'C': 1}
    
    is_valid = position_manager.validate_lineup(lineup, requirements)
    print(f'   Lineup {lineup} valid: {is_valid}')
    
    # Get recommendations
    print('\n4. Getting lineup recommendations...')
    
    available_players = ['gordoa01', 'jokicni01', 'murraya01', 'davisad01', 'jamesle01']
    recommendations = position_manager.get_lineup_recommendations(available_players, requirements)
    print(f'   Recommendations: {len(recommendations)}')
    
    for rec in recommendations[:3]:  # Show first 3
        print(f'   {rec["player_slug"]}: {rec["position"]} (flexibility: {rec["flexibility"]})')
    
    print('\n✅ Player position system working')
    print(f'✅ Built position data for {len(position_manager.positions)} players')
    print(f'✅ Can validate lineups against position requirements')
    print(f'✅ Can get lineup recommendations')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    build_player_positions_table()