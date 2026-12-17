#!/usr/bin/env python3
"""
Test the two-pass prediction system across multiple dates and players.
Compare pass 1 vs pass 2 predictions to see if context helps.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from hoops_warlock.stats_cache import PlayerGameStats, init_db
from hoops_warlock.build_team_mapping import load_team_mapping
from hoops_warlock.two_pass_predictor import TwoPassPredictor

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

# Targets
TARGETS = ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']


def get_test_dates(n_dates: int = 10) -> List[str]:
    """Get N random test dates from the dataset."""
    with SessionLocal() as session:
        # Get unique dates
        dates = session.query(PlayerGameStats.game_date).filter(
            ~PlayerGameStats.game_date.like('%season%'),
            PlayerGameStats.game_date >= '2024-01-01',
            PlayerGameStats.game_date <= '2024-12-31'
        ).distinct().all()
        
        all_dates = sorted([d[0] for d in dates])
        
        # Sample N dates
        if len(all_dates) > n_dates:
            np.random.seed(42)
            selected = np.random.choice(all_dates, size=n_dates, replace=False)
            return sorted(selected)
        return all_dates


def get_players_with_models() -> List[str]:
    """Get list of players who have trained models."""
    from pathlib import Path
    models_dir = Path('./trained_models')
    if not models_dir.exists():
        return []
    
    return [f.stem for f in models_dir.glob('*.pkl')]


def test_two_pass_system(test_dates: List[str], target_players: List[str]) -> Dict:
    """Test the two-pass system across multiple dates and players."""
    
    predictor = TwoPassPredictor()
    
    print(f'\nTesting two-pass system:')
    print(f'  - {len(test_dates)} test dates')
    print(f'  - {len(target_players)} target players')
    print(f'  - {len(predictor.player_models)} trained models loaded')
    
    all_results = []
    
    for date in test_dates:
        print(f'\n{"="*70}')
        print(f'Testing date: {date}')
        print(f'{"="*70}')
        
        # Pass 1: predict all players for this date
        pass1_predictions = predictor.predict_all_players_for_game_day(date)
        print(f'Pass 1: {len(pass1_predictions)} players predicted')
        
        # Pass 2: predict each target player with context
        for player in target_players:
            result = predictor.evaluate_two_pass_system(date, player)
            
            if 'error' not in result:
                all_results.append(result)
                
                # Print summary
                print(f'\n{player}:')
                print(f'  Pass 1 MAE: {result["pass1_mae"]:.2f}')
                print(f'  Pass 2 MAE: {result["pass2_mae"]:.2f}')
                print(f'  Improvement: {result["mae_improvement"]:+.2f}')
    
    return {'results': all_results, 'dates': test_dates, 'players': target_players}


def analyze_results(results: Dict) -> Dict:
    """Analyze the test results and compute aggregate statistics."""
    
    all_results = results['results']
    
    if not all_results:
        return {'error': 'No results to analyze'}
    
    # Aggregate metrics
    pass1_maes = [r['pass1_mae'] for r in all_results]
    pass2_maes = [r['pass2_mae'] for r in all_results]
    improvements = [r['mae_improvement'] for r in all_results]
    
    # Per-stat analysis
    stat_analysis = {}
    for stat in TARGETS:
        p1_errors = []
        p2_errors = []
        
        for result in all_results:
            if stat in result['stat_comparison']:
                p1_errors.append(result['stat_comparison'][stat]['pass1_error'])
                p2_errors.append(result['stat_comparison'][stat]['pass2_error'])
        
        if p1_errors:
            stat_analysis[stat] = {
                'pass1_mae': np.mean(p1_errors),
                'pass2_mae': np.mean(p2_errors),
                'improvement': np.mean(p1_errors) - np.mean(p2_errors),
                'count': len(p1_errors),
            }
    
    # Count improvements
    improved_count = sum(1 for imp in improvements if imp > 0)
    worse_count = sum(1 for imp in improvements if imp < 0)
    same_count = len(improvements) - improved_count - worse_count
    
    analysis = {
        'total_tests': len(all_results),
        'pass1_avg_mae': np.mean(pass1_maes),
        'pass2_avg_mae': np.mean(pass2_maes),
        'avg_improvement': np.mean(improvements),
        'improved_count': improved_count,
        'worse_count': worse_count,
        'same_count': same_count,
        'improvement_rate': improved_count / len(all_results) if all_results else 0,
        'stat_analysis': stat_analysis,
    }
    
    return analysis


def print_analysis(analysis: Dict):
    """Print a formatted analysis report."""
    
    if 'error' in analysis:
        print(f'\nError: {analysis["error"]}')
        return
    
    print(f'\n{"="*70}')
    print('TWO-PASS SYSTEM ANALYSIS')
    print(f'{"="*70}\n')
    
    print(f'Total test cases: {analysis["total_tests"]}')
    print(f'\nOverall Performance:')
    print(f'  Pass 1 Average MAE: {analysis["pass1_avg_mae"]:.2f}')
    print(f'  Pass 2 Average MAE: {analysis["pass2_avg_mae"]:.2f}')
    print(f'  Average Improvement: {analysis["avg_improvement"]:+.2f}')
    print(f'\nImprovement Breakdown:')
    print(f'  Improved: {analysis["improved_count"]} ({analysis["improvement_rate"]*100:.1f}%)')
    print(f'  Worse: {analysis["worse_count"]}')
    print(f'  Same: {analysis["same_count"]}')
    
    print(f'\nPer-Stat Analysis:')
    print(f'{"Stat":<8} {"Pass1 MAE":>12} {"Pass2 MAE":>12} {"Improvement":>12} {"Tests":>8}')
    print(f'{"-"*60}')
    
    for stat, stats in analysis['stat_analysis'].items():
        print(f'{stat:<8} {stats["pass1_mae"]:>12.2f} {stats["pass2_mae"]:>12.2f} '
              f'{stats["improvement"]:>+12.2f} {stats["count"]:>8}')
    
    print(f'\n{"="*70}')


def main():
    logging.basicConfig(level=logging.INFO)
    
    print('='*70)
    print('TWO-PASS PREDICTION SYSTEM TEST')
    print('='*70)
    
    # Initialize database
    init_db()
    
    # Get test dates
    test_dates = get_test_dates(10)
    print(f'\nTest dates: {test_dates}')
    
    # Get players with trained models
    players_with_models = get_players_with_models()
    print(f'\nPlayers with trained models: {len(players_with_models)}')
    
    if not players_with_models:
        print('ERROR: No trained models found. Run train_top_players.py first.')
        return
    
    # Select target players (top 5 from trained models)
    target_players = players_with_models[:5]
    print(f'\nTarget players for testing: {target_players}')
    
    # Test the system
    results = test_two_pass_system(test_dates, target_players)
    
    # Analyze results
    analysis = analyze_results(results)
    print_analysis(analysis)
    
    # Save results
    import json
    with open('two_pass_test_results.json', 'w') as f:
        json.dump({
            'analysis': analysis,
            'test_dates': test_dates,
            'target_players': target_players,
        }, f, indent=2, default=str)
    
    print(f'\nResults saved to: two_pass_test_results.json')
    print('='*70)


if __name__ == '__main__':
    main()