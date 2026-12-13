"""
Pydantic models for Basketball Reference data
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import date, datetime
from enum import Enum


class Position(str, Enum):
    """Player position enum"""
    PG = "PG"  # Point Guard
    SG = "SG"  # Shooting Guard
    SF = "SF"  # Small Forward
    PF = "PF"  # Power Forward
    C = "C"    # Center


class PlayerStats(BaseModel):
    """Player statistics model"""
    player_name: str = Field(..., description="Player full name")
    team: str = Field(..., description="Team abbreviation")
    position: Optional[Position] = Field(None, description="Player position")
    age: Optional[int] = Field(None, description="Player age")
    
    # Basic stats
    games_played: Optional[int] = Field(None, description="Games played")
    minutes_per_game: Optional[float] = Field(None, description="Minutes per game")
    points_per_game: Optional[float] = Field(None, description="Points per game")
    rebounds_per_game: Optional[float] = Field(None, description="Rebounds per game")
    assists_per_game: Optional[float] = Field(None, description="Assists per game")
    steals_per_game: Optional[float] = Field(None, description="Steals per game")
    blocks_per_game: Optional[float] = Field(None, description="Blocks per game")
    turnovers_per_game: Optional[float] = Field(None, description="Turnovers per game")
    
    # Shooting stats
    field_goal_percentage: Optional[float] = Field(None, description="Field goal percentage")
    three_point_percentage: Optional[float] = Field(None, description="Three point percentage")
    free_throw_percentage: Optional[float] = Field(None, description="Free throw percentage")
    
    # Advanced stats
    player_efficiency_rating: Optional[float] = Field(None, description="Player Efficiency Rating")
    true_shooting_percentage: Optional[float] = Field(None, description="True shooting percentage")
    effective_field_goal_percentage: Optional[float] = Field(None, description="Effective field goal percentage")
    usage_percentage: Optional[float] = Field(None, description="Usage percentage")
    
    # Fantasy stats
    fantasy_points: Optional[float] = Field(None, description="Fantasy points per game")
    
    class Config:
        use_enum_values = True


class TeamStats(BaseModel):
    """Team statistics model"""
    team: str = Field(..., description="Team abbreviation")
    season: int = Field(..., description="Season year")
    
    # Basic stats
    games_played: Optional[int] = Field(None, description="Games played")
    wins: Optional[int] = Field(None, description="Wins")
    losses: Optional[int] = Field(None, description="Losses")
    win_percentage: Optional[float] = Field(None, description="Win percentage")
    
    # Team stats per game
    points_per_game: Optional[float] = Field(None, description="Points per game")
    rebounds_per_game: Optional[float] = Field(None, description="Rebounds per game")
    assists_per_game: Optional[float] = Field(None, description="Assists per game")
    steals_per_game: Optional[float] = Field(None, description="Steals per game")
    blocks_per_game: Optional[float] = Field(None, description="Blocks per game")
    turnovers_per_game: Optional[float] = Field(None, description="Turnovers per game")
    
    # Shooting stats
    field_goal_percentage: Optional[float] = Field(None, description="Field goal percentage")
    three_point_percentage: Optional[float] = Field(None, description="Three point percentage")
    free_throw_percentage: Optional[float] = Field(None, description="Free throw percentage")
    
    # Rankings
    offensive_rank: Optional[int] = Field(None, description="Offensive ranking")
    defensive_rank: Optional[int] = Field(None, description="Defensive ranking")
    pace_rank: Optional[int] = Field(None, description="Pace ranking")


class TeamRoster(BaseModel):
    """Team roster model"""
    team: str = Field(..., description="Team abbreviation")
    season: int = Field(..., description="Season year")
    players: List[PlayerStats] = Field(..., description="List of players on roster")


class GameSchedule(BaseModel):
    """Game schedule model"""
    date: date = Field(..., description="Game date")
    home_team: str = Field(..., description="Home team abbreviation")
    away_team: str = Field(..., description="Away team abbreviation")
    home_score: Optional[int] = Field(None, description="Home team score")
    away_score: Optional[int] = Field(None, description="Away team score")
    status: Optional[str] = Field(None, description="Game status")
    arena: Optional[str] = Field(None, description="Arena name")
    attendance: Optional[int] = Field(None, description="Attendance")


class InjuryReport(BaseModel):
    """Injury report model"""
    player_name: str = Field(..., description="Player full name")
    team: str = Field(..., description="Team abbreviation")
    injury: str = Field(..., description="Injury description")
    status: str = Field(..., description="Injury status")
    expected_return: Optional[date] = Field(None, description="Expected return date")
    
    class Config:
        use_enum_values = True


class BasketballReferenceResponse(BaseModel):
    """Generic response model for Basketball Reference data"""
    data: Any = Field(..., description="Response data")
    source: str = Field(default="basketball-reference", description="Data source")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")
    success: bool = Field(default=True, description="Whether the request was successful")
    error: Optional[str] = Field(None, description="Error message if failed")