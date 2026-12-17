#!/usr/bin/env python3
"""
Demonstration of the two-pass prediction system.
Shows how Pass 1 predictions feed into Pass 2 for improved context.
"""

import logging
from hoops_warlock.stats_cache import init_db
from hoops_warlock.two_pass_predictor import TwoPassPredictor

logging.basicConfig(level=logging.INFO)

print('='*70)
print('TWO-PASS PREDICTION SYSTEM DEMONSTRATION')
print('='*70)

# Initialize
init_db()
predictor = TwoPassPredictor()

print(f'\n✓ Loaded {len(predictor.player_models)} trained player models')
print(f'✓ Models available: {", ".join(sorted(predictor.player_models.keys())[:5])}...')

# Test date
test_date = '2024-11-15'
print(f'\n{"="*70}')
print(f'TESTING: {test_date}')
print(f'{"="*70}')

# Pass 1: Predict all players
print(f'\n📊 PASS 1: Predicting all players for {test_date}...')
pass1_predictions = predictor.predict_all_players_for_game_day(test_date)
print(f'   ✓ Predicted {len(pass1_predictions)} players')

# Show sample predictions
print(f'\n   Sample predictions (first 3 players):')
for player in sorted(pass1_predictions.keys())[:3]:
    pred = pass1_predictions[player]
    print(f'   {player}:')
    print(f'     MP={pred["MP"]:.1f}, FGM={pred["FGM"]:.1f}, FGA={pred["FGA"]:.1f}, 3PM={pred["3PM"]:.1f}')

# Pass 2: Predict target player with context
target_player = 'bridgm01'
print(f'\n🎯 PASS 2: Predicting {target_player} with Pass 1 context...')
pass2_prediction = predictor.predict_target_player_with_predictions(
    target_player, test_date, pass1_predictions
)

print(f'\n   {target_player} predictions:')
for stat, value in sorted(pass2_prediction.items()):
    print(f'     {stat}: {value:.2f}')

# Compare Pass 1 vs Pass 2 for target player
print(f'\n{"="*70}')
print('COMPARISON: Pass 1 vs Pass 2')
print(f'{"="*70}\n')

pass1_pred = pass1_predictions.get(target_player, {})
if pass1_pred:
    print(f'{"Stat":<8} {"Pass 1":>10} {"Pass 2":>10} {"Difference":>12}')
    print(f'{"-"*45}')
    
    for stat in ['MP', 'STL', 'BLK', 'TOV', 'PF', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA', 'OREB', 'DREB']:
        p1 = pass1_pred.get(stat, 0)
        p2 = pass2_prediction.get(stat, 0)
        diff = p2 - p1
        print(f'{stat:<8} {p1:>10.2f} {p2:>10.2f} {diff:>+12.2f}')
else:
    print(f'No Pass 1 prediction available for {target_player}')

# Show context features used
print(f'\n{"="*70}')
print('CONTEXT FEATURES (from Pass 1)')
print(f'{"="*70}\n')

from hoops_warlock.build_team_mapping import load_team_mapping
team_mapping = load_team_mapping()

target_team = team_mapping.get(target_player)
if target_team:
    teammates = [p for p, t in team_mapping.items() if t == target_team and p != target_player]
    
    print(f'Target player: {target_player} (Team: {target_team})')
    print(f'Teammates in Pass 1 predictions: {len(teammates)}')
    
    if teammates:
        import numpy as np
        teammate_preds = [pass1_predictions.get(p, {}) for p in teammates if p in pass1_predictions]
        
        if teammate_preds:
            avg_mp = np.mean([p.get('MP', 0) for p in teammate_preds])
            avg_pts = np.mean([p.get('FGM', 0) * 2 + p.get('3PM', 0) * 3 + p.get('FTM', 0) for p in teammate_preds])
            avg_trb = np.mean([p.get('OREB', 0) + p.get('DREB', 0) for p in teammate_preds])
            
            print(f'\nTeammate aggregates (used as context):')
            print(f'  Average MP: {avg_mp:.2f}')
            print(f'  Average Points: {avg_pts:.2f}')
            print(f'  Average Rebounds: {avg_trb:.2f}')

print(f'\n{"="*70}')
print('✓ DEMONSTRATION COMPLETE')
print(f'{"="*70}')