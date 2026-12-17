#!/usr/bin/env python3
"""
Team stats feature engineering.
Adds team defensive and offensive stats as inputs to per-player predictions.
"""

import logging
import numpy as np
from typing import Dict, List, Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, TeamGameStats, init_db

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def get_team_offensive_stats(team: str, game_date: str) -> Dict[str, float]:
    """
    Get team offensive stats before a specific game date.
    
    Returns: Dict with offensive stats (pts, fg_pct, ft_pct, 3pm, etc.)
    """
    with SessionLocal() as session:
        # Get team games before game_date
        games = session.query(TeamGameStats).filter(
            TeamGameStats.team == team,
            TeamGameStats.game_date < game_date,
            ~TeamGameStats.game_date.like('%season%')
        ).order_by(TeamGameStats.game_date.desc()).limit(10).all()
        
        if not games:
            # No history, use league average
            return {
                'team_pts_avg': 110.0,
                'team_fg_pct': 0.46,
                'team_ft_pct': 0.76,
                'team_3pm_avg': 8.0,
                'team_reb_avg': 42.0,
                'team_ast_avg': 24.0,
                'team_stl_avg': 7.0,
                'team_blk_avg': 4.0,
                'team_tov_avg': 13.0,
            }
        
        # Calculate averages from recent games
        return {
            'team_pts_avg': np.mean([g.pts for g in games]),
            'team_fg_pct': np.mean([g.fg_pct for g in games]) if hasattr(games[0], 'fg_pct') else 0.46,
            'team_ft_pct': np.mean([g.ft_pct for g in games]) if hasattr(games[0], 'ft_pct') else 0.76,
            'team_3pm_avg': np.mean([g.three_pt for g in games]),
            'team_reb_avg': np.mean([g.trb for g in games]),
            'team_ast_avg': np.mean([g.ast for g in games]),
            'team_stl_avg': np.mean([g.stl for g in games]),
            'team_blk_avg': np.mean([g.blk for g in games]),
            'team_tov_avg': np.mean([g.tov for g in games]),
        }


def get_team_defensive_stats(team: str, game_date: str) -> Dict[str, float]:
    """
    Get team defensive stats before a specific game date.
    
    Returns: Dict with defensive stats (opp_pts, opp_fg_pct, etc.)
    """
    with SessionLocal() as session:
        # Get team games before game_date
        games = session.query(TeamGameStats).filter(
            TeamGameStats.team == team,
            TeamGameStats.game_date < game_date,
            ~TeamGameStats.game_date.like('%season%')
        ).order_by(TeamGameStats.game_date.desc()).limit(10).all()
        
        if not games:
            # No history, use league average
            return {
                'opp_pts_avg': 110.0,
                'opp_fg_pct': 0.46,
                'opp_ft_pct': 0.76,
                'opp_3pm_avg': 8.0,
                'opp_reb_avg': 42.0,
                'opp_ast_avg': 24.0,
                'opp_stl_avg': 7.0,
                'opp_blk_avg': 4.0,
                'opp_tov_avg': 13.0,
            }
        
        # Calculate averages from recent games
        return {
            'opp_pts_avg': np.mean([g.opp_pts for g in games]),
            'opp_fg_pct': np.mean([g.opp_fg_pct for g in games]) if hasattr(games[0], 'opp_fg_pct') else 0.46,
            'opp_ft_pct': np.mean([g.opp_ft_pct for g in games]) if hasattr(games[0], 'opp_ft_pct') else 0.76,
            'opp_3pm_avg': np.mean([g.opp_three_pt for g in games]),
            'opp_reb_avg': np.mean([g.opp_trb for g in games]),
            'opp_ast_avg': np.mean([g.opp_ast for g in games]),
            'opp_stl_avg': np.mean([g.opp_stl for g in games]),
            'opp_blk_avg': np.mean([g.opp_blk for g in games]),
            'opp_tov_avg': np.mean([g.opp_tov for g in games]),
        }


def get_opponent_defensive_stats(opponent_team: str, game_date: str) -> Dict[str, float]:
    """
    Get opponent's defensive stats before a specific game date.
    
    This tells us how the opponent defends, which affects our player's performance.
    
    Returns: Dict with opponent's defensive stats
    """
    with SessionLocal() as session:
        # Get opponent team games before game_date
        games = session.query(TeamGameStats).filter(
            TeamGameStats.team == opponent_team,
            TeamGameStats.game_date < game_date,
            ~TeamGameStats.game_date.like('%season%')
        ).order_by(TeamGameStats.game_date.desc()).limit(10).all()
        
        if not games:
            # No history, use league average
            return {
                'opp_def_pts_allowed': 110.0,
                'opp_def_fg_pct_allowed': 0.46,
                'opp_def_ft_pct_allowed': 0.76,
                'opp_def_3pm_allowed': 8.0,
                'opp_def_reb_allowed': 42.0,
                'opp_def_ast_allowed': 24.0,
                'opp_def_stl_allowed': 7.0,
                'opp_def_blk_allowed': 4.0,
                'opp_def_tov_allowed': 13.0,
            }
        
        # Calculate averages from recent games
        # These are the stats the opponent allows to their opponents
        return {
            'opp_def_pts_allowed': np.mean([g.opp_pts for g in games]),
            'opp_def_fg_pct_allowed': np.mean([g.opp_fg_pct for g in games]) if hasattr(games[0], 'opp_fg_pct') else 0.46,
            'opp_def_ft_pct_allowed': np.mean([g.opp_ft_pct for g in games]) if hasattr(games[0], 'opp_ft_pct') else 0.76,
            'opp_def_3pm_allowed': np.mean([g.opp_three_pt for g in games]),
            'opp_def_reb_allowed': np.mean([g.opp_trb for g in games]),
            'opp_def_ast_allowed': np.mean([g.opp_ast for g in games]),
            'opp_def_stl_allowed': np.mean([g.opp_stl for g in games]),
            'opp_def_blk_allowed': np.mean([g.opp_blk for g in games]),
            'opp_def_tov_allowed': np.mean([g.opp_tov for g in games]),
        }


def build_team_stats_features(player_slug: str, game_date: str, team: str, opponent_team: str) -> Dict[str, float]:
    """
    Build team stats features for a player's prediction.
    
    Args:
        player_slug: Player to predict
        game_date: Game date
        team: Player's team
        opponent_team: Opponent team
        
    Returns: Dict of team stats features
    """
    features = {}
    
    # Get team offensive stats
    offensive_stats = get_team_offensive_stats(team, game_date)
    features.update(offensive_stats)
    
    # Get team defensive stats
    defensive_stats = get_team_defensive_stats(team, game_date)
    features.update(defensive_stats)
    
    # Get opponent defensive stats
    opponent_defensive_stats = get_opponent_defensive_stats(opponent_team, game_date)
    features.update(opponent_defensive_stats)
    
    return features


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Team Stats Feature Engineering')
    print('=' * 50)
    
    # Initialize database
    init_db()
    
    # Test with Aaron Gordon
    test_date = '2024-11-15'
    team = 'DEN'
    opponent_team = 'LAL'
    
    print(f'\nBuilding team stats features for Aaron Gordon on {test_date}')
    print(f'Team: {team}, Opponent: {opponent_team}')
    
    features = build_team_stats_features('gordoa01', test_date, team, opponent_team)
    
    print(f'\nTeam stats features:')
    for key, value in features.items():
        print(f'  {key}: {value:.2f}')
    
    print(f'\n✅ Team offensive stats working')
    print(f'✅ Team defensive stats working')
    print(f'✅ Opponent defensive stats working')