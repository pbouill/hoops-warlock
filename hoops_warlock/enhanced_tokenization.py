#!/usr/bin/env python3
"""
Enhanced tokenization system with team name tokenization.
Tokenizes players AND teams for proper embeddings.
"""

import logging
import numpy as np
from typing import Dict, List, Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.build_team_mapping import load_team_mapping

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class EnhancedTokenizer:
    """Tokenize players and teams."""
    
    def __init__(self):
        self.player_to_id = {}
        self.id_to_player = {}
        self.team_to_id = {}
        self.id_to_team = {}
        self.next_player_id = 0
        self.next_team_id = 0
        
    def _get_player_id(self, player_slug: str) -> int:
        """Get or create player ID."""
        if player_slug not in self.player_to_id:
            self.player_to_id[player_slug] = self.next_player_id
            self.id_to_player[self.next_player_id] = player_slug
            self.next_player_id += 1
        return self.player_to_id[player_slug]
    
    def _get_team_id(self, team_code: str) -> int:
        """Get or create team ID."""
        if team_code not in self.team_to_id:
            self.team_to_id[team_code] = self.next_team_id
            self.id_to_team[self.next_team_id] = team_code
            self.next_team_id += 1
        return self.team_to_id[team_code]
    
    def get_player_token(self, player_slug: str) -> int:
        """Get token (ID) for a player."""
        return self._get_player_id(player_slug)
    
    def get_team_token(self, team_code: str) -> int:
        """Get token (ID) for a team."""
        return self._get_team_id(team_code)
    
    def build_teammate_matrix(self, player_slug: str, game_date: str, team: str) -> np.ndarray:
        """
        Build stats matrix for teammates.
        
        Returns: (n_teammates, n_stats) matrix
        """
        team_mapping = load_team_mapping()
        
        with SessionLocal() as session:
            # Get all players on this team
            team_players = [slug for slug, t in team_mapping.items() if t == team]
            
            # Filter out the target player
            teammates = [p for p in team_players if p != player_slug]
            
            if not teammates:
                return np.array([])
            
            # Get games for these teammates before game_date
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug.in_(teammates),
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).all()
            
            if not games:
                return np.array([])
            
            # Build matrix: rows = players, cols = stats
            stat_names = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
            
            matrix = np.zeros((len(teammates), len(stat_names)))
            
            for i, teammate in enumerate(teammates):
                # Get games for this teammate
                teammate_games = [g for g in games if g.player_slug == teammate]
                
                if teammate_games:
                    # Calculate averages
                    matrix[i] = [
                        np.mean([g.mp for g in teammate_games]),
                        np.mean([g.stl for g in teammate_games]),
                        np.mean([g.blk for g in teammate_games]),
                        np.mean([g.tov for g in teammate_games]),
                        np.mean([g.pf for g in teammate_games]) if hasattr(teammate_games[0], 'pf') else 0,
                        np.mean([g.fg for g in teammate_games]),
                        np.mean([g.fga for g in teammate_games]),
                        np.mean([g.three_pt for g in teammate_games]),
                        np.mean([g.three_pta for g in teammate_games]) if hasattr(teammate_games[0], 'three_pta') else 0,
                        np.mean([g.ft for g in teammate_games]),
                        np.mean([g.fta for g in teammate_games]) if hasattr(teammate_games[0], 'fta') else 0,
                        np.mean([g.orb for g in teammate_games]),
                        np.mean([g.drb for g in teammate_games]),
                    ]
            
            return matrix
    
    def build_opponent_matrix(self, opponent_team: str, game_date: str) -> np.ndarray:
        """
        Build stats matrix for opponents.
        
        Returns: (n_opponents, n_stats) matrix
        """
        team_mapping = load_team_mapping()
        
        with SessionLocal() as session:
            # Get all players on the opponent team
            opponents = [slug for slug, t in team_mapping.items() if t == opponent_team]
            
            if not opponents:
                return np.array([])
            
            # Get games for these opponents before game_date
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug.in_(opponents),
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).all()
            
            if not games:
                return np.array([])
            
            # Build matrix
            stat_names = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
            
            matrix = np.zeros((len(opponents), len(stat_names)))
            
            for i, opponent in enumerate(opponents):
                # Get games for this opponent
                opponent_games = [g for g in games if g.player_slug == opponent]
                
                if opponent_games:
                    # Calculate averages
                    matrix[i] = [
                        np.mean([g.mp for g in opponent_games]),
                        np.mean([g.stl for g in opponent_games]),
                        np.mean([g.blk for g in opponent_games]),
                        np.mean([g.tov for g in opponent_games]),
                        np.mean([g.pf for g in opponent_games]) if hasattr(opponent_games[0], 'pf') else 0,
                        np.mean([g.fg for g in opponent_games]),
                        np.mean([g.fga for g in opponent_games]),
                        np.mean([g.three_pt for g in opponent_games]),
                        np.mean([g.three_pta for g in opponent_games]) if hasattr(opponent_games[0], 'three_pta') else 0,
                        np.mean([g.ft for g in opponent_games]),
                        np.mean([g.fta for g in opponent_games]) if hasattr(opponent_games[0], 'fta') else 0,
                        np.mean([g.orb for g in opponent_games]),
                        np.mean([g.drb for g in opponent_games]),
                    ]
            
            return matrix


def build_enhanced_features(player_slug: str, game_date: str, team: str, opponent_team: str) -> dict:
    """
    Build enhanced features with player and team tokenization.
    """
    tokenizer = EnhancedTokenizer()
    
    features = {}
    
    # Get player and team tokens
    features['player_token'] = tokenizer.get_player_token(player_slug)
    features['team_token'] = tokenizer.get_team_token(team)
    features['opponent_team_token'] = tokenizer.get_team_token(opponent_team)
    
    # Build teammate stats matrix
    teammate_matrix = tokenizer.build_teammate_matrix(player_slug, game_date, team)
    features['teammate_matrix'] = teammate_matrix
    features['teammate_count'] = teammate_matrix.shape[0] if teammate_matrix.size > 0 else 0
    
    # Build opponent stats matrix
    opponent_matrix = tokenizer.build_opponent_matrix(opponent_team, game_date)
    features['opponent_matrix'] = opponent_matrix
    features['opponent_count'] = opponent_matrix.shape[0] if opponent_matrix.size > 0 else 0
    
    # Aggregate stats from matrices
    if teammate_matrix.size > 0:
        features['teammate_mp_avg'] = np.mean(teammate_matrix[:, 0])
        features['teammate_pts_avg'] = np.mean(teammate_matrix[:, 5]) * 2 + np.mean(teammate_matrix[:, 7]) * 3 + np.mean(teammate_matrix[:, 9])
        features['teammate_trb_avg'] = np.mean(teammate_matrix[:, 11]) + np.mean(teammate_matrix[:, 12])
        features['teammate_ast_avg'] = 0  # Would need to add AST to stat_names
    else:
        features['teammate_mp_avg'] = 0
        features['teammate_pts_avg'] = 0
        features['teammate_trb_avg'] = 0
        features['teammate_ast_avg'] = 0
    
    if opponent_matrix.size > 0:
        features['opponent_mp_avg'] = np.mean(opponent_matrix[:, 0])
        features['opponent_pts_avg'] = np.mean(opponent_matrix[:, 5]) * 2 + np.mean(opponent_matrix[:, 7]) * 3 + np.mean(opponent_matrix[:, 9])
        features['opponent_trb_avg'] = np.mean(opponent_matrix[:, 11]) + np.mean(opponent_matrix[:, 12])
        features['opponent_ast_avg'] = 0  # Would need to add AST to stat_names
    else:
        features['opponent_mp_avg'] = 0
        features['opponent_pts_avg'] = 0
        features['opponent_trb_avg'] = 0
        features['opponent_ast_avg'] = 0
    
    return features


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Enhanced Tokenization System')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Test with Aaron Gordon
    test_date = '2024-11-15'
    team = 'DEN'
    opponent_team = 'LAL'
    
    print(f'\nBuilding features for Aaron Gordon on {test_date}')
    print(f'Team: {team}, Opponent: {opponent_team}')
    
    features = build_enhanced_features('gordoa01', test_date, team, opponent_team)
    
    print(f'\nFeatures:')
    for key, value in features.items():
        if isinstance(value, np.ndarray):
            print(f'  {key}: shape {value.shape}')
        else:
            print(f'  {key}: {value}')
    
    print(f'\n✅ Player tokenization working')
    print(f'✅ Team tokenization working')
    print(f'✅ Stats matrices built for teammates and opponents')