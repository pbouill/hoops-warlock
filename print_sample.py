#!/usr/bin/env python3
"""Print a single representative training sample with all features."""

from hoops_warlock.central_player_index import CentralPlayerIndex
from hoops_warlock.feature_engineering import engineer_features, get_feature_columns, TARGETS
from hoops_warlock.player_demographics import add_player_demographics
import pandas as pd
import os
import kagglehub
import json
import logging

logging.basicConfig(level=logging.ERROR)

player = 'reavesau01'
ci = CentralPlayerIndex()
df = ci.load_player_games(player)
df['gameDate'] = pd.to_datetime(df['gameDate'])
df = df.sort_values('gameDate')
df = add_player_demographics(df, player, use_game_dates=True)

dataset_path = kagglehub.dataset_download('eoinamoore/historical-nba-data-and-player-box-scores')
stats_file = os.path.join(dataset_path, 'PlayerStatistics.csv')
print('Loading full dataset...', flush=True)
full_dataset = pd.read_csv(stats_file, low_memory=False)
full_dataset['gameDate'] = pd.to_datetime(full_dataset['gameDate'])
print(f'Loaded {len(full_dataset)} rows', flush=True)

target_date = pd.to_datetime('2026-12-14')
training_df = df[df['gameDate'] < target_date].copy()
print(f'Player games: {len(training_df)}', flush=True)

training_df = engineer_features(
    training_df, 
    full_dataset=full_dataset,
    injury_filter=True,
    teammate_window=4
)

feature_cols = get_feature_columns(training_df)
sample_row = training_df.iloc[-1]

# Build organized output
input_map = {}
for col in sorted(feature_cols):
    val = sample_row[col]
    if isinstance(val, (int, float)) and not pd.isna(val):
        input_map[col] = round(float(val), 3)
    elif isinstance(val, str):
        input_map[col] = val
    else:
        input_map[col] = None

target_map = {}
for t in TARGETS:
    if t in sample_row and not pd.isna(sample_row[t]):
        target_map[t] = round(float(sample_row[t]), 3)

output = {
    'metadata': {
        'player': 'Austin Reaves (reavesau01)',
        'game_date': str(sample_row['gameDate']),
        'opponent': str(sample_row.get('opponentteamName', '?')),
        'home': bool(sample_row.get('is_home', 0)),
        'total_features': len(feature_cols),
        'total_targets': len(TARGETS),
    },
    'inputs': input_map,
    'targets': target_map,
}

print(json.dumps(output, indent=2))