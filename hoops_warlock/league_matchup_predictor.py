#!/usr/bin/env python3
"""
League matchup prediction system.
Predicts category totals for matchup weeks to inform roster moves.

League config: fg%, ft%, pts, 3pts, reb, stl, blocks, triple-doubles, turnovers, assists
"""

import logging
import numpy as np
import pandas as pd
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
    # Categories: fg%, ft%, pts, 3pts, reb, stl, blocks, triple-doubles, turnovers, assists
    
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
class MatchupWeek:
    """A matchup week with roster and schedule."""
    week_number: int
    start_date: str
    end_date: str
    roster: List[RosterPlayer]
    opponent_roster: List[RosterPlayer]
    schedule: List[Tuple[str, str]]  # (date, opponent_team)


class LeagueMatchupPredictor:
    """Predict category totals for matchup weeks."""
    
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
        # Placeholder - in production, this would use the trained model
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
    
    def predict_roster_week_totals(self, roster: List[RosterPlayer], week: MatchupWeek) -> Dict[str, float]:
        """
        Predict total category stats for a roster over a matchup week.
        
        Returns: Dict of category -> total value
        """
        totals = {cat: 0.0 for cat in self.config.categories}
        
        for player in roster:
            # Get player's schedule for the week
            schedule = self.get_player_schedule(player.player_slug, week.start_date, week.end_date)
            
            # Predict stats for each game
            for game_date, opponent_team in schedule:
                game_stats = self.predict_player_stats(player.player_slug, game_date)
                
                # Add to totals
                for cat in self.config.categories:
                    totals[cat] += game_stats.get(cat, 0.0)
        
        return totals
    
    def predict_matchup(self, our_roster: List[RosterPlayer], 
                      opponent_roster: List[RosterPlayer],
                      week: MatchupWeek) -> Dict[str, Tuple[float, float]]:
        """
        Predict matchup outcome for a week.
        
        Returns: Dict of category -> (our_total, opponent_total)
        """
        our_totals = self.predict_roster_week_totals(our_roster, week)
        opponent_totals = self.predict_roster_week_totals(opponent_roster, week)
        
        matchup = {}
        for cat in self.config.categories:
            matchup[cat] = (our_totals.get(cat, 0.0), opponent_totals.get(cat, 0.0))
        
        return matchup
    
    def recommend_roster_moves(self, our_roster: List[RosterPlayer],
                              opponent_roster: List[RosterPlayer],
                              week: MatchupWeek,
                              available_players: List[RosterPlayer]) -> List[Dict]:
        """
        Recommend roster moves based on matchup predictions.
        
        Returns: List of recommended moves with reasoning
        """
        # Predict current matchup
        current_matchup = self.predict_matchup(our_roster, opponent_roster, week)
        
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
    print('LEAGUE MATCHUP PREDICTION SYSTEM')
    print('='*70)
    
    # Initialize database
    init_db()
    
    # Create league config
    league_config = LeagueConfig(
        categories=['fg_pct', 'ft_pct', 'pts', '3pm', 'reb', 'stl', 'blk', 'td', 'tov', 'ast']
    )
    
    # Create predictor
    predictor = LeagueMatchupPredictor(league_config)
    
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
    
    # Test roster prediction
    print('\n3. Predicting roster week totals...')
    week = MatchupWeek(
        week_number=1,
        start_date='2024-11-15',
        end_date='2024-11-22',
        roster=[test_player],
        opponent_roster=[],
        schedule=schedule
    )
    
    roster_totals = predictor.predict_roster_week_totals([test_player], week)
    print(f'   Roster totals for week:')
    for cat, value in roster_totals.items():
        print(f'     {cat}: {value:.2f}')
    
    print('\n' + '='*70)
    print('DONE')


if __name__ == '__main__':
    main()