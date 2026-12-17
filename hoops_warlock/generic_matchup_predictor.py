#!/usr/bin/env python3
"""
Generic league matchup prediction system.
Works for both our team and opponents with the same prediction logic.
Accepts current roster and current totals as inputs for refinement.
"""

import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.clean_tokenization import CleanTokenizer

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


@dataclass
class LeagueConfig:
    """League scoring configuration."""
    categories: List[str]
    
    def __post_init__(self):
        if not self.categories:
            self.categories = ['fg_pct', 'ft_pct', 'pts', '3pm', 'reb', 'stl', 'blk', 'td', 'tov', 'ast']


@dataclass
class RosterPlayer:
    """Player on a roster."""
    player_slug: str
    player_name: str
    team: str
    position: str
    games_played: int = 0


@dataclass
class CurrentTotals:
    """Current category totals for a team in a matchup week."""
    fg_pct: float = 0.0
    ft_pct: float = 0.0
    pts: float = 0.0
    three_pm: float = 0.0
    reb: float = 0.0
    stl: float = 0.0
    blk: float = 0.0
    td: float = 0.0
    tov: float = 0.0
    ast: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'fg_pct': self.fg_pct,
            'ft_pct': self.ft_pct,
            'pts': self.pts,
            '3pm': self.three_pm,
            'reb': self.reb,
            'stl': self.stl,
            'blk': self.blk,
            'td': self.td,
            'tov': self.tov,
            'ast': self.ast,
        }


@dataclass
class MatchupWeek:
    """A matchup week with roster and schedule."""
    week_number: int
    start_date: str
    end_date: str
    roster: List[RosterPlayer]
    opponent_roster: List[RosterPlayer]
    schedule: List[Tuple[str, str]]  # (date, opponent_team)


class GenericMatchupPredictor:
    """
    Generic matchup predictor that works for both our team and opponents.
    Accepts current roster and current totals as inputs for refinement.
    """
    
    def __init__(self, league_config: LeagueConfig):
        self.config = league_config
        self.tokenizer = CleanTokenizer()
        
    def get_player_schedule(self, player_slug: str, start_date: str, end_date: str) -> List[Tuple[str, str]]:
        """
        Get a player's schedule for a date range.
        
        Returns: List of (date, opponent_team) tuples
        """
        with SessionLocal() as session:
            # Get games for this player in the date range
            games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == player_slug,
                PlayerGameStats.game_date >= start_date,
                PlayerGameStats.game_date <= end_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).order_by(PlayerGameStats.game_date).all()
            
            schedule = []
            for game in games:
                # Parse opponent from opponent field
                opponent_str = game.opponent
                if 'vs. ' in opponent_str:
                    opponent_team = opponent_str.split('vs. ')[-1].strip()
                elif ' @ ' in opponent_str:
                    opponent_team = opponent_str.split(' @ ')[-1].strip()
                else:
                    opponent_team = opponent_str
                
                schedule.append((game.game_date, opponent_team))
            
            return schedule
    
    def predict_player_stats(self, player_slug: str, game_date: str) -> Dict[str, float]:
        """
        Predict a player's stats for a specific game.
        
        This would use the trained per-player models.
        For now, we'll use a simplified approach.
        """
        with SessionLocal() as session:
            # Get recent games for this player
            recent_games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug == player_slug,
                PlayerGameStats.game_date < game_date,
                ~PlayerGameStats.game_date.like('%season%')
            ).order_by(PlayerGameStats.game_date.desc()).limit(10).all()
            
            if not recent_games:
                # No history, use league average
                return {
                    'fg_pct': 0.45,
                    'ft_pct': 0.75,
                    'pts': 15.0,
                    '3pm': 1.0,
                    'reb': 5.0,
                    'stl': 0.5,
                    'blk': 0.3,
                    'td': 0.0,
                    'tov': 1.5,
                    'ast': 2.0,
                }
            
            # Use average of recent games
            return {
                'fg_pct': np.mean([g.fg / g.fga if g.fga > 0 else 0 for g in recent_games]),
                'ft_pct': np.mean([g.ft / g.fta if g.fta > 0 else 0 for g in recent_games]),
                'pts': np.mean([g.pts for g in recent_games]),
                '3pm': np.mean([g.three_pt for g in recent_games]),
                'reb': np.mean([g.trb for g in recent_games]),
                'stl': np.mean([g.stl for g in recent_games]),
                'blk': np.mean([g.blk for g in recent_games]),
                'td': 0.0,  # Would need to calculate triple-doubles
                'tov': np.mean([g.tov for g in recent_games]),
                'ast': np.mean([g.ast for g in recent_games]),
            }
    
    def predict_remaining_week_totals(
        self, 
        roster: List[RosterPlayer],
        week: MatchupWeek,
        current_totals: CurrentTotals
    ) -> Dict[str, float]:
        """
        Predict remaining category totals for a roster over the rest of a matchup week.
        
        Args:
            roster: List of players on the roster
            week: Matchup week information
            current_totals: Current category totals (already played games)
            
        Returns: Dict of category -> predicted remaining total
        """
        remaining_totals = {cat: 0.0 for cat in self.config.categories}
        
        for player in roster:
            # Get player's schedule for the remaining part of the week
            # (after current date, assuming current_totals represents games played so far)
            schedule = self.get_player_schedule(player.player_slug, week.start_date, week.end_date)
            
            # Predict stats for each remaining game
            for game_date, opponent_team in schedule:
                game_stats = self.predict_player_stats(player.player_slug, game_date)
                
                # Add to remaining totals
                for cat in self.config.categories:
                    remaining_totals[cat] += game_stats.get(cat, 0.0)
        
        return remaining_totals
    
    def predict_final_week_totals(
        self,
        roster: List[RosterPlayer],
        week: MatchupWeek,
        current_totals: CurrentTotals
    ) -> Dict[str, float]:
        """
        Predict final category totals for a roster at the end of a matchup week.
        
        Args:
            roster: List of players on the roster
            week: Matchup week information
            current_totals: Current category totals (already played games)
            
        Returns: Dict of category -> final predicted total
        """
        # Get remaining totals
        remaining_totals = self.predict_remaining_week_totals(roster, week, current_totals)
        
        # Add current totals to remaining totals
        final_totals = {}
        current_dict = current_totals.to_dict()
        
        for cat in self.config.categories:
            final_totals[cat] = current_dict.get(cat, 0.0) + remaining_totals.get(cat, 0.0)
        
        return final_totals
    
    def predict_matchup(
        self,
        our_roster: List[RosterPlayer],
        opponent_roster: List[RosterPlayer],
        week: MatchupWeek,
        our_current_totals: CurrentTotals,
        opponent_current_totals: CurrentTotals
    ) -> Dict[str, Tuple[float, float]]:
        """
        Predict matchup outcome for a week.
        
        Args:
            our_roster: Our roster
            opponent_roster: Opponent's roster
            week: Matchup week information
            our_current_totals: Our current category totals
            opponent_current_totals: Opponent's current category totals
            
        Returns: Dict of category -> (our_final_total, opponent_final_total)
        """
        our_final = self.predict_final_week_totals(our_roster, week, our_current_totals)
        opponent_final = self.predict_final_week_totals(opponent_roster, week, opponent_current_totals)
        
        matchup = {}
        for cat in self.config.categories:
            matchup[cat] = (our_final.get(cat, 0.0), opponent_final.get(cat, 0.0))
        
        return matchup
    
    def recommend_roster_moves(
        self,
        our_roster: List[RosterPlayer],
        opponent_roster: List[RosterPlayer],
        week: MatchupWeek,
        our_current_totals: CurrentTotals,
        opponent_current_totals: CurrentTotals,
        available_players: List[RosterPlayer]
    ) -> List[Dict]:
        """
        Recommend roster moves based on matchup predictions.
        
        Returns: List of recommended moves with reasoning
        """
        # Predict current matchup
        current_matchup = self.predict_matchup(
            our_roster, opponent_roster, week,
            our_current_totals, opponent_current_totals
        )
        
        recommendations = []
        
        # Find categories where we're losing
        losing_categories = []
        for cat, (our_val, opp_val) in current_matchup.items():
            if our_val < opp_val:
                losing_categories.append(cat)
        
        # For each losing category, find players who could help
        for cat in losing_categories:
            # Find available players who excel in this category
            for player in available_players:
                # Predict their stats
                player_stats = self.predict_player_stats(player.player_slug, week.start_date)
                
                # Check if they're better than our current players in this category
                if player_stats.get(cat, 0) > 0:
                    recommendations.append({
                        'player_slug': player.player_slug,
                        'player_name': player.player_name,
                        'category': cat,
                        'predicted_value': player_stats.get(cat, 0),
                        'reasoning': f'Could help in {cat} category'
                    })
        
        return recommendations


def main():
    logging.basicConfig(level=logging.INFO)
    
    print('='*70)
    print('GENERIC MATCHUP PREDICTION SYSTEM')
    print('='*70)
    
    # Initialize database
    init_db()
    
    # Create league config
    league_config = LeagueConfig(
        categories=['fg_pct', 'ft_pct', 'pts', '3pm', 'reb', 'stl', 'blk', 'td', 'tov', 'ast']
    )
    
    # Create predictor
    predictor = GenericMatchupPredictor(league_config)
    
    # Test with Aaron Gordon
    test_player = RosterPlayer(
        player_slug='gordoa01',
        player_name='Aaron Gordon',
        team='DEN',
        position='PF'
    )
    
    # Test schedule
    print('\n1. Getting Aaron Gordon\'s schedule...')
    schedule = predictor.get_player_schedule('gordoa01', '2024-11-15', '2024-11-22')
    print(f'   Found {len(schedule)} games')
    for date, opponent in schedule[:5]:  # Show first 5
        print(f'   {date}: vs {opponent}')
    
    # Test prediction
    print('\n2. Predicting Aaron Gordon\'s stats for 2024-11-15...')
    stats = predictor.predict_player_stats('gordoa01', '2024-11-15')
    print(f'   Predicted stats:')
    for cat, value in stats.items():
        print(f'     {cat}: {value:.2f}')
    
    # Test with current totals
    print('\n3. Testing with current totals...')
    current_totals = CurrentTotals(
        fg_pct=0.48,
        ft_pct=0.72,
        pts=85.0,
        three_pm=8.0,
        reb=35.0,
        stl=4.0,
        blk=3.0,
        td=0.0,
        tov=12.0,
        ast=18.0
    )
    
    week = MatchupWeek(
        week_number=1,
        start_date='2024-11-15',
        end_date='2024-11-22',
        roster=[test_player],
        opponent_roster=[],
        schedule=schedule
    )
    
    final_totals = predictor.predict_final_week_totals([test_player], week, current_totals)
    print(f'   Final predicted totals:')
    for cat, value in final_totals.items():
        print(f'     {cat}: {value:.2f}')
    
    print('\n' + '='*70)
    print('DONE')


if __name__ == '__main__':
    main()