#!/usr/bin/env python3
"""
Teammate and opponent context loader.
Loads aggregate stats for teammates and opponents from SQLite cache.
"""

import pandas as pd
import numpy as np
from typing import Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


def load_all_games(season: int) -> pd.DataFrame:
    """Load all game-level data for a season."""
    with SessionLocal() as session:
        games = session.query(PlayerGameStats).filter_by(
            season=season
        ).all()
        
        # Filter to game-level data only (not season aggregates)
        games = [g for g in games if 'season' not in g.game_date]
        
        data = []
        for g in games:
            data.append({
                'player_slug': g.player_slug,
                'date': pd.Timestamp(g.game_date),
                'opponent': g.opponent,
                'is_home': g.is_home,
                'MP': g.mp,
                'PTS': g.pts,
                'TRB': g.trb,
                'AST': g.ast,
                'STL': g.stl,
                'BLK': g.blk,
                'TOV': g.tov,
                'FGM': g.fg,
                'FGA': g.fga,
                '3PM': g.three_pt,
                'FTM': g.ft,
                'OREB': g.orb,
                'DRB': g.drb,
                'WON': g.won,
            })
        
        df = pd.DataFrame(data)
        return df


def get_teammates_for_game(player_slug: str, game_date: pd.Timestamp, season: int) -> list[str]:
    """Get list of teammate slugs for a specific game."""
    with SessionLocal() as session:
        # Find all players who played on the same date
        # This is a simplified approach - ideally we'd have team roster data
        same_day_games = session.query(PlayerGameStats).filter(
            PlayerGameStats.season == season,
            PlayerGameStats.game_date == game_date.strftime('%Y-%m-%d')
        ).all()
        
        # Filter out the target player
        teammates = [g.player_slug for g in same_day_games if g.player_slug != player_slug]
        return list(set(teammates))


def get_opponents_for_game(player_slug: str, game_date: pd.Timestamp, season: int) -> list[str]:
    """Get list of opponent slugs for a specific game."""
    with SessionLocal() as session:
        # Find the target player's game
        player_game = session.query(PlayerGameStats).filter(
            PlayerGameStats.player_slug == player_slug,
            PlayerGameStats.season == season,
            PlayerGameStats.game_date == game_date.strftime('%Y-%m-%d')
        ).first()
        
        if not player_game:
            return []
        
        # Find all players on the same date but different "team"
        # This is simplified - we're using opponent field as proxy
        same_day_games = session.query(PlayerGameStats).filter(
            PlayerGameStats.season == season,
            PlayerGameStats.game_date == game_date.strftime('%Y-%m-%d')
        ).all()
        
        # Filter out the target player and their teammates
        # For now, just return all other players
        opponents = [g.player_slug for g in same_day_games if g.player_slug != player_slug]
        return list(set(opponents))


def calculate_aggregate_stats(games: list[PlayerGameStats]) -> dict:
    """Calculate aggregate stats for a list of games."""
    if not games:
        return {}
    
    return {
        'avg_pts': np.mean([g.pts for g in games]),
        'avg_trb': np.mean([g.trb for g in games]),
        'avg_ast': np.mean([g.ast for g in games]),
        'avg_fantasy': np.mean([g.fantasy_points for g in games]),
        'count': len(games),
    }


def add_teammate_context(df: pd.DataFrame, season: int) -> pd.DataFrame:
    """Add teammate aggregate stats to dataframe."""
    all_games = load_all_games(season)
    
    # For each game in df, find teammates and calculate their aggregate stats
    teammate_stats = []
    
    for idx, row in df.iterrows():
        player_slug = row.get('player_slug', 'unknown')
        game_date = row['date']
        
        # Get teammates
        teammates = get_teammates_for_game(player_slug, game_date, season)
        
        if not teammates:
            teammate_stats.append({
                'teammate_pts_avg': 0.0,
                'teammate_trb_avg': 0.0,
                'teammate_ast_avg': 0.0,
                'teammate_fantasy_avg': 0.0,
                'teammate_count': 0,
            })
            continue
        
        # Get teammate games from this season
        with SessionLocal() as session:
            teammate_games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug.in_(teammates),
                PlayerGameStats.season == season
            ).all()
        
        # Calculate aggregate stats
        if teammate_games:
            stats = calculate_aggregate_stats(teammate_games)
            teammate_stats.append({
                'teammate_pts_avg': stats.get('avg_pts', 0.0),
                'teammate_trb_avg': stats.get('avg_trb', 0.0),
                'teammate_ast_avg': stats.get('avg_ast', 0.0),
                'teammate_fantasy_avg': stats.get('avg_fantasy', 0.0),
                'teammate_count': stats.get('count', 0),
            })
        else:
            teammate_stats.append({
                'teammate_pts_avg': 0.0,
                'teammate_trb_avg': 0.0,
                'teammate_ast_avg': 0.0,
                'teammate_fantasy_avg': 0.0,
                'teammate_count': 0,
            })
    
    # Add to dataframe
    teammate_df = pd.DataFrame(teammate_stats)
    df = pd.concat([df.reset_index(drop=True), teammate_df], axis=1)
    
    return df


def add_opponent_context(df: pd.DataFrame, season: int) -> pd.DataFrame:
    """Add opponent aggregate stats to dataframe."""
    all_games = load_all_games(season)
    
    # For each game in df, find opponents and calculate their aggregate stats
    opponent_stats = []
    
    for idx, row in df.iterrows():
        player_slug = row.get('player_slug', 'unknown')
        game_date = row['date']
        
        # Get opponents
        opponents = get_opponents_for_game(player_slug, game_date, season)
        
        if not opponents:
            opponent_stats.append({
                'opponent_pts_avg': 0.0,
                'opponent_trb_avg': 0.0,
                'opponent_ast_avg': 0.0,
                'opponent_fantasy_avg': 0.0,
                'opponent_count': 0,
            })
            continue
        
        # Get opponent games from this season
        with SessionLocal() as session:
            opponent_games = session.query(PlayerGameStats).filter(
                PlayerGameStats.player_slug.in_(opponents),
                PlayerGameStats.season == season
            ).all()
        
        # Calculate aggregate stats
        if opponent_games:
            stats = calculate_aggregate_stats(opponent_games)
            opponent_stats.append({
                'opponent_pts_avg': stats.get('avg_pts', 0.0),
                'opponent_trb_avg': stats.get('avg_trb', 0.0),
                'opponent_ast_avg': stats.get('avg_ast', 0.0),
                'opponent_fantasy_avg': stats.get('avg_fantasy', 0.0),
                'opponent_count': stats.get('count', 0),
            })
        else:
            opponent_stats.append({
                'opponent_pts_avg': 0.0,
                'opponent_trb_avg': 0.0,
                'opponent_ast_avg': 0.0,
                'opponent_fantasy_avg': 0.0,
                'opponent_count': 0,
            })
    
    # Add to dataframe
    opponent_df = pd.DataFrame(opponent_stats)
    df = pd.concat([df.reset_index(drop=True), opponent_df], axis=1)
    
    return df


if __name__ == '__main__':
    init_db()
    
    print('Loading all games for 2024 season...')
    all_games = load_all_games(2024)
    print(f'Loaded {len(all_games)} game records')
    print(f'Unique players: {all_games["player_slug"].nunique()}')
    print(f'Date range: {all_games["date"].min()} to {all_games["date"].max()}')