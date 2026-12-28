# TODO: delete after feat/teams-module lands
"""
Tokenization system for ML features
Handles player, team, and categorical feature tokenization for consistent encoding
"""

import json
import logging
from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


class Tokenizer:
    """Base tokenizer class for categorical features"""
    
    def __init__(self, name: str):
        self.name = name
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.vocab_size = 0
        
    def add_token(self, token: str) -> int:
        """Add a token and return its ID"""
        if token not in self.token_to_id:
            token_id = self.vocab_size
            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token
            self.vocab_size += 1
        return self.token_to_id[token]
    
    def get_token_id(self, token: str) -> int:
        """Get token ID, adding if necessary"""
        return self.add_token(token)
    
    def get_token(self, token_id: int) -> str:
        """Get token from ID"""
        return self.id_to_token.get(token_id, "<UNK>")
    
    def encode(self, token: str) -> int:
        """Encode token to ID"""
        return self.get_token_id(token)
    
    def decode(self, token_id: int) -> str:
        """Decode ID to token"""
        return self.get_token(token_id)
    
    def save(self, filepath: str):
        """Save tokenizer to file"""
        data = {
            'name': self.name,
            'token_to_id': self.token_to_id,
            'id_to_token': {str(k): v for k, v in self.id_to_token.items()},
            'vocab_size': self.vocab_size
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str):
        """Load tokenizer from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.token_to_id = data['token_to_id']
        self.id_to_token = {int(k): v for k, v in data['id_to_token'].items()}
        self.vocab_size = data['vocab_size']


class PlayerTokenizer(Tokenizer):
    """Tokenizer for player IDs and names"""
    
    def __init__(self):
        super().__init__("player")
        self.player_aliases: Dict[str, str] = {}  # alias -> canonical_id
        
    def add_player(self, player_id: str, aliases: List[str] = None):
        """Add a player with optional aliases"""
        self.add_token(player_id)
        
        if aliases:
            for alias in aliases:
                self.player_aliases[alias] = player_id
    
    def resolve_alias(self, alias: str) -> Optional[str]:
        """Resolve an alias to canonical player ID"""
        return self.player_aliases.get(alias)
    
    def encode_player(self, player_identifier: str) -> int:
        """Encode player identifier (ID or alias) to token ID"""
        # Try to resolve alias first
        canonical_id = self.resolve_alias(player_identifier)
        if canonical_id:
            player_identifier = canonical_id
        
        return self.encode(player_identifier)


class TeamTokenizer(Tokenizer):
    """Tokenizer for team identifiers"""
    
    def __init__(self):
        super().__init__("team")
        self.team_aliases: Dict[str, str] = {}  # alias -> canonical_abbr
        
    def add_team(self, team_abbr: str, aliases: List[str] = None):
        """Add a team with optional aliases"""
        self.add_token(team_abbr)
        
        if aliases:
            for alias in aliases:
                self.team_aliases[alias] = team_abbr
    
    def resolve_alias(self, alias: str) -> Optional[str]:
        """Resolve an alias to canonical team abbreviation"""
        return self.team_aliases.get(alias)
    
    def encode_team(self, team_identifier: str) -> int:
        """Encode team identifier (abbr or alias) to token ID"""
        # Try to resolve alias first
        canonical_abbr = self.resolve_alias(team_identifier)
        if canonical_abbr:
            team_identifier = canonical_abbr
        
        return self.encode(team_identifier)


class PositionTokenizer(Tokenizer):
    """Tokenizer for player positions"""
    
    def __init__(self):
        super().__init__("position")
        self.position_mapping = {
            'PG': 'PG', 'Point Guard': 'PG',
            'SG': 'SG', 'Shooting Guard': 'SG',
            'SF': 'SF', 'Small Forward': 'SF',
            'PF': 'PF', 'Power Forward': 'PF',
            'C': 'C', 'Center': 'C'
        }
    
    def encode_position(self, position: str) -> int:
        """Encode position to token ID"""
        canonical_position = self.position_mapping.get(position, position)
        return self.encode(canonical_position)


class InjuryStatusTokenizer(Tokenizer):
    """Tokenizer for injury status"""
    
    def __init__(self):
        super().__init__("injury_status")
        self.status_mapping = {
            'healthy': 'healthy',
            'questionable': 'questionable',
            'doubtful': 'doubtful',
            'out': 'out',
            'inactive': 'inactive',
            'probable': 'probable'
        }
    
    def encode_status(self, status: str) -> int:
        """Encode injury status to token ID"""
        canonical_status = self.status_mapping.get(status, status)
        return self.encode(canonical_status)


class SeasonPhaseTokenizer(Tokenizer):
    """Tokenizer for season phase"""
    
    def __init__(self):
        super().__init__("season_phase")
        self.phase_mapping = {
            'preseason': 'preseason',
            'regular': 'regular',
            'playin': 'playin',
            'playoff': 'playoff'
        }
    
    def encode_phase(self, phase: str) -> int:
        """Encode season phase to token ID"""
        canonical_phase = self.phase_mapping.get(phase, phase)
        return self.encode(canonical_phase)


class PerformanceTrendTokenizer(Tokenizer):
    """Tokenizer for performance trend"""
    
    def __init__(self):
        super().__init__("performance_trend")
        self.trend_mapping = {
            'declining': 'declining',
            'stable': 'stable',
            'improving': 'improving'
        }
    
    def encode_trend(self, trend: str) -> int:
        """Encode performance trend to token ID"""
        canonical_trend = self.trend_mapping.get(trend, trend)
        return self.encode(canonical_trend)


class FeatureTokenizer:
    """Comprehensive feature tokenizer for ML models"""
    
    def __init__(self):
        self.player_tokenizer = PlayerTokenizer()
        self.team_tokenizer = TeamTokenizer()
        self.position_tokenizer = PositionTokenizer()
        self.injury_status_tokenizer = InjuryStatusTokenizer()
        self.season_phase_tokenizer = SeasonPhaseTokenizer()
        self.performance_trend_tokenizer = PerformanceTrendTokenizer()
        
        self._setup_default_tokens()
    
    def _setup_default_tokens(self):
        """Setup default tokens for common values"""
        # Add special tokens
        self.player_tokenizer.add_token("<PAD>")  # Padding
        self.player_tokenizer.add_token("<UNK>")  # Unknown
        self.team_tokenizer.add_token("<PAD>")
        self.team_tokenizer.add_token("<UNK>")
        
        # Add common teams
        nba_teams = [
            'ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CHO', 'CLE', 'DAL', 'DEN', 'DET',
            'GSW', 'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP',
            'NYK', 'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS'
        ]
        
        for team in nba_teams:
            self.team_tokenizer.add_team(team)
        
        # Add positions
        positions = ['PG', 'SG', 'SF', 'PF', 'C']
        for position in positions:
            self.position_tokenizer.add_token(position)
        
        # Add injury statuses
        injury_statuses = ['healthy', 'questionable', 'doubtful', 'out', 'inactive', 'probable']
        for status in injury_statuses:
            self.injury_status_tokenizer.add_token(status)
        
        # Add season phases
        season_phases = ['preseason', 'regular', 'playin', 'playoff']
        for phase in season_phases:
            self.season_phase_tokenizer.add_token(phase)
        
        # Add performance trends
        trends = ['declining', 'stable', 'improving']
        for trend in trends:
            self.performance_trend_tokenizer.add_token(trend)
    
    def add_player(self, player_id: str, aliases: List[str] = None):
        """Add a player to the tokenizer"""
        self.player_tokenizer.add_player(player_id, aliases)
    
    def add_team(self, team_abbr: str, aliases: List[str] = None):
        """Add a team to the tokenizer"""
        self.team_tokenizer.add_team(team_abbr, aliases)
    
    def encode_features(self, features: Dict) -> Dict[str, int]:
        """Encode a feature dictionary to token IDs"""
        encoded = {}
        
        # Encode categorical features
        if 'player_id' in features:
            encoded['player_id'] = self.player_tokenizer.encode_player(features['player_id'])
        
        if 'team' in features:
            encoded['team'] = self.team_tokenizer.encode_team(features['team'])
        
        if 'opponent' in features:
            encoded['opponent'] = self.team_tokenizer.encode_team(features['opponent'])
        
        if 'position' in features:
            encoded['position'] = self.position_tokenizer.encode_position(features['position'])
        
        if 'injury_status' in features:
            encoded['injury_status'] = self.injury_status_tokenizer.encode_status(features['injury_status'])
        
        if 'season_phase' in features:
            encoded['season_phase'] = self.season_phase_tokenizer.encode_phase(features['season_phase'])
        
        if 'performance_trend' in features:
            encoded['performance_trend'] = self.performance_trend_tokenizer.encode_trend(features['performance_trend'])
        
        # Add numeric features as-is
        numeric_features = ['day_of_week', 'is_home', 'days_rest', 'back_to_back', 
                          'games_played_this_season', 'minutes_per_game_season',
                          'active_teammates_count', 'star_teammates_count',
                          'active_opponents_count', 'opponent_defensive_rating',
                          'minutes_limit']
        
        for feature in numeric_features:
            if feature in features:
                encoded[feature] = features[feature]
        
        return encoded
    
    def get_vocab_sizes(self) -> Dict[str, int]:
        """Get vocabulary sizes for all tokenizers"""
        return {
            'player': self.player_tokenizer.vocab_size,
            'team': self.team_tokenizer.vocab_size,
            'position': self.position_tokenizer.vocab_size,
            'injury_status': self.injury_status_tokenizer.vocab_size,
            'season_phase': self.season_phase_tokenizer.vocab_size,
            'performance_trend': self.performance_trend_tokenizer.vocab_size
        }
    
    def save(self, filepath: str):
        """Save all tokenizers to file"""
        data = {
            'player': {
                'token_to_id': self.player_tokenizer.token_to_id,
                'id_to_token': {str(k): v for k, v in self.player_tokenizer.id_to_token.items()},
                'vocab_size': self.player_tokenizer.vocab_size,
                'player_aliases': self.player_tokenizer.player_aliases
            },
            'team': {
                'token_to_id': self.team_tokenizer.token_to_id,
                'id_to_token': {str(k): v for k, v in self.team_tokenizer.id_to_token.items()},
                'vocab_size': self.team_tokenizer.vocab_size,
                'team_aliases': self.team_tokenizer.team_aliases
            },
            'position': {
                'token_to_id': self.position_tokenizer.token_to_id,
                'id_to_token': {str(k): v for k, v in self.position_tokenizer.id_to_token.items()},
                'vocab_size': self.position_tokenizer.vocab_size
            },
            'injury_status': {
                'token_to_id': self.injury_status_tokenizer.token_to_id,
                'id_to_token': {str(k): v for k, v in self.injury_status_tokenizer.id_to_token.items()},
                'vocab_size': self.injury_status_tokenizer.vocab_size
            },
            'season_phase': {
                'token_to_id': self.season_phase_tokenizer.token_to_id,
                'id_to_token': {str(k): v for k, v in self.season_phase_tokenizer.id_to_token.items()},
                'vocab_size': self.season_phase_tokenizer.vocab_size
            },
            'performance_trend': {
                'token_to_id': self.performance_trend_tokenizer.token_to_id,
                'id_to_token': {str(k): v for k, v in self.performance_trend_tokenizer.id_to_token.items()},
                'vocab_size': self.performance_trend_tokenizer.vocab_size
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str):
        """Load all tokenizers from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Load player tokenizer
        self.player_tokenizer.token_to_id = data['player']['token_to_id']
        self.player_tokenizer.id_to_token = {int(k): v for k, v in data['player']['id_to_token'].items()}
        self.player_tokenizer.vocab_size = data['player']['vocab_size']
        self.player_tokenizer.player_aliases = data['player']['player_aliases']
        
        # Load team tokenizer
        self.team_tokenizer.token_to_id = data['team']['token_to_id']
        self.team_tokenizer.id_to_token = {int(k): v for k, v in data['team']['id_to_token'].items()}
        self.team_tokenizer.vocab_size = data['team']['vocab_size']
        self.team_tokenizer.team_aliases = data['team']['team_aliases']
        
        # Load other tokenizers
        for tokenizer_name in ['position', 'injury_status', 'season_phase', 'performance_trend']:
            tokenizer = getattr(self, f'{tokenizer_name}_tokenizer')
            tokenizer.token_to_id = data[tokenizer_name]['token_to_id']
            tokenizer.id_to_token = {int(k): v for k, v in data[tokenizer_name]['id_to_token'].items()}
            tokenizer.vocab_size = data[tokenizer_name]['vocab_size']


def create_tokenizer() -> FeatureTokenizer:
    """Create a new feature tokenizer"""
    return FeatureTokenizer()


def load_tokenizer(filepath: str) -> FeatureTokenizer:
    """Load a feature tokenizer from file"""
    tokenizer = FeatureTokenizer()
    tokenizer.load(filepath)
    return tokenizer