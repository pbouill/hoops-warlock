#!/usr/bin/env python3
"""Test the updated CentralPlayerIndex."""
from hoops_warlock.central_player_index import CentralPlayerIndex

index = CentralPlayerIndex()

# Test get_players_by_team
print('Players on DEN:')
den_players = index.get_players_by_team('DEN')
for p in den_players:
    print(f'  {p["player_slug"]}: {p["full_name"]} (team_code: {p.get("team_code")})')

# Test search
print('\nSearch for "Jokic":')
results = index.search_players('Jokic')
for p in results:
    print(f'  {p["player_slug"]}: {p["full_name"]}')

# Test get_all_players
print('\nAll players (first 5):')
all_players = index.get_all_players()
for p in all_players[:5]:
    print(f'  {p["player_slug"]}: {p["full_name"]}')
