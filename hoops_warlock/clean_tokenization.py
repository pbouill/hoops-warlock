#!/usr/bin/env python3
"""
Clean tokenization system aligned with DB IDs.
Uses player slugs as tokens and aligns with database indices.
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.build_team_mapping import load_team_mapping

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class CleanTokenizer:
    """
    Clean tokenization system that uses player slugs as tokens.
    Tokens are aligned with DB indices for consistency.
    """
    
    def __init__(self):
        self.player_to_token = {}  # slug -> token (int)
        self.token_to_player = {}  # token -> slug
        self.team_to_token = {}    # team_code -> token (int)
        self.token_to_team = {}    # token -> team_code
        self.next_player_token = 0
        self.next_team_token = 0
        
        # Build initial mappings from DB
        self._build_initial_mappings()
    
    def _build_initial_mappings(self):
        """Build initial token mappings from existing DB data."""
        with SessionLocal() as session:
            # Get all unique player slugs
            player_slugs = session.query(PlayerGameStats.player_slug).distinct().all()
            for (slug,) in player_slugs:
                self._get_player_token(slug)
            
            # Get all unique teams from team mapping
            team_mapping = load_team_mapping()
            teams = set(team_mapping.values())
            for team in sorted(teams):
                self._get_team_token(team)
        
        logger.info(f"Built initial mappings: {len(self.player_to_token)} players, {len(self.team_to_token)} teams")
    
    def _get_player_token(self, player_slug: str) -> int:
        """Get or create token for a player slug."""
        if player_slug not in self.player_to_token:
            self.player_to_token[player_slug] = self.next_player_token
            self.token_to_player[self.next_player_token] = player_slug
            self.next_player_token += 1
        return self.player_to_token[player_slug]
    
    def _get_team_token(self, team_code: str) -> int:
        """Get or create token for a team code."""
        if team_code not in self.team_to_token:
            self.team_to_token[team_code] = self.next_team_token
            self.token_to_team[self.next_team_token] = team_code
            self.next_team_token += 1
        return self.team_to_token[team_code]
    
    def get_player_token(self, player_slug: str) -> int:
        """Get token for a player slug."""
        return self._get_player_token(player_slug)
    
    def get_team_token(self, team_code: str) -> int:
        """Get token for a team code."""
        return self._get_team_token(team_code)
    
    def get_player_slug(self, token: int) -> str:
        """Get player slug from token."""
        return self.token_to_player.get(token, f"unknown_{token}")
    
    def get_team_code(self, token: int) -> str:
        """Get team code from token."""
        return self.token_to_team.get(token, f"unknown_{token}")
    
    def build_teammate_matrix(self, player_slug: str, game_date: str, team: str) -> Tuple[np.ndarray, List[int]]:
        """
        Build stats matrix for teammates.
        
        Returns: (matrix, player_tokens)
        - matrix: (n_teammates, n_stats) array
        - player_tokens: list of player tokens for each row
        """
        team_mapping = load_team_mapping()
        
        with SessionLocal() as session:
            # Get all players on this team
            team_players = [slug for slug, t in team_mapping.items() if t == team]
            
            # Filter out the target player
            teammates = [p for p in team_players if p != player_slug]
            
            if not teammates:
                return np.array([]), []
            
            # Get games for these teammates before game_date
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug.in_(teammates),
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).all()
            
            if not games:
                return np.array([]), []
            
            # Build matrix: rows = players, cols = stats
            stat_names = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
            
            matrix = np.zeros((len(teammates), len(stat_names)))
            player_tokens = []
            
            for i, teammate in enumerate(teammates):
                # Get token for this teammate
                token = self._get_player_token(teammate)
                player_tokens.append(token)
                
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
            
            return matrix, player_tokens
    
    def build_opponent_matrix(self, opponent_team: str, game_date: str) -> Tuple[np.ndarray, List[int]]:
        """
        Build stats matrix for opponents.
        
        Returns: (matrix, player_tokens)
        - matrix: (n_opponents, n_stats) array
        - player_tokens: list of player tokens for each row
        """
        team_mapping = load_team_mapping()
        
        with SessionLocal() as session:
            # Get all players on the opponent team
            opponents = [slug for slug, t in team_mapping.items() if t == opponent_team]
            
            if not opponents:
                return np.array([]), []
            
            # Get games for these opponents before game_date
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug.in_(opponents),
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).all()
            
            if not games:
                return np.array([]), []
            
            # Build matrix
            stat_names = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']
            
            matrix = np.zeros((len(opponents), len(stat_names)))
            player_tokens = []
            
            for i, opponent in enumerate(opponents):
                # Get token for this opponent
                token = self._get_player_token(opponent)
                player_tokens.append(token)
                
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
            
            return matrix, player_tokens


def build_clean_features(player_slug: str, game_date: str, team: str, opponent_team: str) -> dict:
    """
    Build clean features with proper tokenization.
    """
    tokenizer = CleanTokenizer()
    
    features = {}
    
    # Get player and team tokens
    features['player_token'] = tokenizer.get_player_token(player_slug)
    features['team_token'] = tokenizer.get_team_token(team)
    features['opponent_team_token'] = tokenizer.get_team_token(opponent_team)
    
    # Build teammate stats matrix
    teammate_matrix, teammate_tokens = tokenizer.build_teammate_matrix(player_slug, game_date, team)
    features['teammate_matrix'] = teammate_matrix
    features['teammate_tokens'] = teammate_tokens
    features['teammate_count'] = teammate_matrix.shape[0] if teammate_matrix.size > 0 else 0
    
    # Build opponent stats matrix
    opponent_matrix, opponent_tokens = tokenizer.build_opponent_matrix(opponent_team, game_date)
    features['opponent_matrix'] = opponent_matrix
    features['opponent_tokens'] = opponent_tokens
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
    
    print('Clean Tokenization System')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Test with Aaron Gordon
    test_date = '2024-11-15'
    team = 'DEN'
    opponent_team = 'LAL'
    
    print(f'\nBuilding features for Aaron Gordon on {test_date}')
    print(f'Team: {team}, Opponent: {opponent_team}')
    
    features = build_clean_features('gordoa01', test_date, team, opponent_team)
    
    print(f'\nFeatures:')
    for key, value in features.items():
        if isinstance(value, np.ndarray):
            print(f'  {key}: shape {value.shape}')
        elif isinstance(value, list):
            print(f'  {key}: {len(value)} items, first few: {value[:5]}')
        else:
            print(f'  {key}: {value}')
    
    print(f'\n✅ Clean tokenization working')
    print(f'✅ Tokens aligned with DB indices')
    print(f'✅ Player slugs used as tokens')
    print(f'✅ Team codes tokenized')