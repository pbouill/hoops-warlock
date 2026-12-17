#!/usr/bin/env python3
"""
Test Basketball Reference Scraper integration
"""

from basketball_reference_scraper import teams, players, seasons
import pandas as pd

def test_basketball_reference():
    """Test basic functionality of basketball-reference-scraper"""
    
    print("🏀 Testing Basketball Reference Scraper Integration")
    print("=" * 50)
    
    # Test 1: Get team stats
    print("\n1. Testing team stats (Lakers 2024):")
    try:
        team_stats = teams.get_team_stats('LAL', 2024)
        print(f"✅ Team stats retrieved: {len(team_stats)} columns")
        print(f"   Sample: {team_stats.head()}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test 2: Get player stats
    print("\n2. Testing player stats (LeBron James):")
    try:
        player_stats = players.get_stats('LeBron James', stat_type='PER_GAME')
        print(f"✅ Player stats retrieved: {len(player_stats)} rows")
        print(f"   Sample: {player_stats.head()}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test 3: Get season schedule
    print("\n3. Testing season schedule (2024):")
    try:
        schedule = seasons.get_schedule(2024)
        print(f"✅ Schedule retrieved: {len(schedule)} games")
        print(f"   Sample: {schedule.head()}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test 4: Get team roster
    print("\n4. Testing team roster (Lakers 2024):")
    try:
        roster = teams.get_roster('LAL', 2024)
        print(f"✅ Roster retrieved: {len(roster)} players")
        print(f"   Sample: {roster.head()}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 Basketball Reference Scraper test complete!")

if __name__ == "__main__":
    test_basketball_reference()