#!/usr/bin/env python3
"""
Simple test for Basketball Reference integration
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hoops_warlock.basketball_reference import get_nba_data

def test_integration():
    """Test the basketball reference integration"""
    
    print("🏀 Testing Basketball Reference Integration")
    print("=" * 40)
    
    # Get the client
    client = get_nba_data()
    
    # Test team stats
    print("\n1. Testing team stats (Lakers 2024):")
    try:
        team_stats = client.get_team_stats('LAL', 2024)
        if not team_stats.empty:
            print(f"✅ Team stats retrieved: {len(team_stats)} rows")
            print(f"   Columns: {list(team_stats.columns[:5])}...")
        else:
            print("⚠️  No team stats returned")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test player stats
    print("\n2. Testing player stats (LeBron James):")
    try:
        player_stats = client.get_player_stats('LeBron James')
        if not player_stats.empty:
            print(f"✅ Player stats retrieved: {len(player_stats)} rows")
            print(f"   Sample: {player_stats.head(1)}")
        else:
            print("⚠️  No player stats returned")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test roster
    print("\n3. Testing team roster (Lakers 2024):")
    try:
        roster = client.get_team_roster('LAL', 2024)
        if not roster.empty:
            print(f"✅ Roster retrieved: {len(roster)} players")
            print(f"   Sample: {roster.head(2)}")
        else:
            print("⚠️  No roster returned")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "=" * 40)
    print("🎉 Integration test complete!")

if __name__ == "__main__":
    test_integration()