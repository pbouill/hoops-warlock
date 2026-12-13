"""
Player Performance Prediction Model for Fantasy Basketball
Predicts: 1) Minutes played, 2) Stats per minute
Uses historical data + contextual features
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PlayerGameContext:
    """Context for a player's game"""
    player_id: str
    player_name: str
    team: str
    opponent: str
    date: datetime
    is_home: bool
    day_of_week: int  # 0=Monday, 6=Sunday
    season_phase: str  # 'preseason', 'regular', 'playoff', 'playin'
    days_rest: int  # Days of rest before game
    back_to_back: bool  # Is this a back-to-back?
    minutes_limit: Optional[int] = None  # If player has minutes restriction
    injury_status: Optional[str] = None  # 'healthy', 'questionable', etc.
    
    # Teammate context
    active_teammates: List[str] = None  # List of active teammate IDs
    star_teammates: List[str] = None  # List of star teammate IDs
    
    # Opponent context
    active_opponents: List[str] = None  # List of active opponent IDs
    defensive_rating: Optional[float] = None  # Opponent's defensive rating
    
    # Season context
    games_played_this_season: int = 0
    minutes_per_game_season: float = 0.0
    performance_trend: str = 'stable'  # 'improving', 'declining', 'stable'


@dataclass
class PlayerGameStats:
    """Player game statistics"""
    player_id: str
    player_name: str
    team: str
    opponent: str
    date: datetime
    
    # Playing time
    minutes_played: float
    games_played: int
    
    # Basic stats
    points: float = 0.0
    rebounds: float = 0.0
    assists: float = 0.0
    steals: float = 0.0
    blocks: float = 0.0
    turnovers: float = 0.0
    personal_fouls: float = 0.0
    
    # Shooting stats
    field_goals_made: float = 0.0
    field_goals_attempted: float = 0.0
    three_pointers_made: float = 0.0
    three_pointers_attempted: float = 0.0
    free_throws_made: float = 0.0
    free_throws_attempted: float = 0.0
    
    # Advanced stats
    plus_minus: float = 0.0
    offensive_rating: float = 0.0
    defensive_rating: float = 0.0
    usage_percentage: float = 0.0
    
    # Fantasy stats
    fantasy_points: float = 0.0


class PlayerPerformanceModel:
    """Model for predicting player performance"""
    
    def __init__(self):
        self.season_data = {}
        self.player_history = {}
        
    def extract_features(self, context: PlayerGameContext) -> Dict[str, float]:
        """Extract features from game context"""
        features = {
            # Temporal features
            'day_of_week': context.day_of_week,
            'is_home': 1 if context.is_home else 0,
            'days_rest': context.days_rest,
            'back_to_back': 1 if context.back_to_back else 0,
            
            # Season context
            'season_phase': self._encode_season_phase(context.season_phase),
            'games_played_this_season': context.games_played_this_season,
            'minutes_per_game_season': context.minutes_per_game_season,
            
            # Performance trend
            'performance_trend': self._encode_trend(context.performance_trend),
            
            # Team context
            'active_teammates_count': len(context.active_teammates or []),
            'star_teammates_count': len(context.star_teammates or []),
            
            # Opponent context
            'active_opponents_count': len(context.active_opponents or []),
            'opponent_defensive_rating': context.defensive_rating or 0.0,
            
            # Injury status
            'injury_status': self._encode_injury_status(context.injury_status),
            'minutes_limit': context.minutes_limit or 0,
        }
        
        return features
    
    def _encode_season_phase(self, phase: str) -> int:
        """Encode season phase as numeric"""
        encoding = {
            'preseason': 0,
            'regular': 1,
            'playin': 2,
            'playoff': 3
        }
        return encoding.get(phase, 1)
    
    def _encode_trend(self, trend: str) -> int:
        """Encode performance trend"""
        encoding = {
            'declining': -1,
            'stable': 0,
            'improving': 1
        }
        return encoding.get(trend, 0)
    
    def _encode_injury_status(self, status: Optional[str]) -> int:
        """Encode injury status"""
        encoding = {
            'healthy': 0,
            'questionable': 1,
            'doubtful': 2,
            'out': 3,
            'inactive': 4
        }
        return encoding.get(status, 0)
    
    def predict_minutes(self, context: PlayerGameContext) -> float:
        """Predict minutes played"""
        features = self.extract_features(context)
        
        # Simple rule-based prediction for now
        # In production, this would be a trained ML model
        
        base_minutes = context.minutes_per_game_season
        
        # Adjust for rest
        if context.days_rest == 0:  # Back-to-back
            base_minutes *= 0.85
        elif context.days_rest == 1:
            base_minutes *= 0.95
        
        # Adjust for home/away
        if context.is_home:
            base_minutes *= 1.05
        
        # Adjust for injury status
        if context.injury_status in ['questionable', 'doubtful']:
            base_minutes *= 0.7
        
        # Adjust for minutes limit
        if context.minutes_limit:
            base_minutes = min(base_minutes, context.minutes_limit)
        
        return max(0, base_minutes)
    
    def predict_stats_per_minute(self, context: PlayerGameContext) -> Dict[str, float]:
        """Predict stats per minute"""
        features = self.extract_features(context)
        
        # Base rates (these would come from historical data)
        base_rates = {
            'points_per_minute': 0.25,  # Typical NBA player
            'rebounds_per_minute': 0.08,
            'assists_per_minute': 0.05,
            'steals_per_minute': 0.01,
            'blocks_per_minute': 0.01,
            'turnovers_per_minute': 0.02,
        }
        
        # Adjust based on context
        adjustments = {
            'points_per_minute': 1.0,
            'rebounds_per_minute': 1.0,
            'assists_per_minute': 1.0,
            'steals_per_minute': 1.0,
            'blocks_per_minute': 1.0,
            'turnovers_per_minute': 1.0,
        }
        
        # Adjust for opponent defensive rating
        if context.defensive_rating:
            # Higher defensive rating = worse defense = more points
            defensive_adjustment = 1.0 + (110 - context.defensive_rating) / 100
            adjustments['points_per_minute'] *= defensive_adjustment
        
        # Adjust for home/away
        if context.is_home:
            for stat in adjustments:
                adjustments[stat] *= 1.02  # 2% boost at home
        
        return {
            stat: base_rates[stat] * adjustments[stat] 
            for stat in base_rates
        }
    
    def predict_game_performance(self, context: PlayerGameContext) -> PlayerGameStats:
        """Predict full game performance"""
        predicted_minutes = self.predict_minutes(context)
        stats_per_minute = self.predict_stats_per_minute(context)
        
        return PlayerGameStats(
            player_id=context.player_id,
            player_name=context.player_name,
            team=context.team,
            opponent=context.opponent,
            date=context.date,
            minutes_played=predicted_minutes,
            games_played=1,
            points=predicted_minutes * stats_per_minute['points_per_minute'],
            rebounds=predicted_minutes * stats_per_minute['rebounds_per_minute'],
            assists=predicted_minutes * stats_per_minute['assists_per_minute'],
            steals=predicted_minutes * stats_per_minute['steals_per_minute'],
            blocks=predicted_minutes * stats_per_minute['blocks_per_minute'],
            turnovers=predicted_minutes * stats_per_minute['turnovers_per_minute'],
            fantasy_points=self._calculate_fantasy_points(
                predicted_minutes, stats_per_minute
            )
        )
    
    def _calculate_fantasy_points(self, minutes: float, stats_per_minute: Dict[str, float]) -> float:
        """Calculate fantasy points based on standard scoring"""
        # Standard fantasy scoring:
        # Points: 1 point
        # Rebounds: 1.2 points
        # Assists: 1.5 points
        # Steals: 3 points
        # Blocks: 3 points
        # Turnovers: -1 point
        
        points = minutes * stats_per_minute['points_per_minute'] * 1.0
        rebounds = minutes * stats_per_minute['rebounds_per_minute'] * 1.2
        assists = minutes * stats_per_minute['assists_per_minute'] * 1.5
        steals = minutes * stats_per_minute['steals_per_minute'] * 3.0
        blocks = minutes * stats_per_minute['blocks_per_minute'] * 3.0
        turnovers = minutes * stats_per_minute['turnovers_per_minute'] * -1.0
        
        return points + rebounds + assists + steals + blocks + turnovers


class DatasetBuilder:
    """Build datasets for training the prediction model"""
    
    def __init__(self, bbref_client):
        self.bbref_client = bbref_client
        self.model = PlayerPerformanceModel()
    
    def build_historical_dataset(self, season: int = 2024) -> pd.DataFrame:
        """Build dataset from historical game data"""
        logger.info(f"Building historical dataset for season {season}")
        
        # This would fetch historical game data and build the dataset
        # For now, return a placeholder
        return pd.DataFrame()
    
    def extract_game_context(self, game_data: Dict) -> PlayerGameContext:
        """Extract context from game data"""
        # This would parse game data and extract contextual features
        pass
    
    def prepare_training_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare training data (features and targets)"""
        # This would prepare the training dataset
        pass