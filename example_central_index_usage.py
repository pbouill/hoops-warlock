#!/usr/bin/env python
"""
Example: Using the Central Player Index with Dual Primary Key System.

This script demonstrates practical usage of the central player index
for correlating data across multiple identifier systems.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from hoops_warlock.central_player_index import CentralPlayerIndex
import pandas as pd


def example_1_triple_lookup():
    """Example 1: Look up the same player by all three identifiers."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Triple Identifier Lookup")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    # Look up Jayson Tatum by each identifier
    print("\nLooking up Jayson Tatum:")
    
    player1 = index.get_player_by_slug('tatumj01')
    print(f"  By player_slug 'tatumj01': {player1['full_name']}")
    
    player2 = index.get_player_by_kaggle_id('1628369')
    print(f"  By kaggle_person_id '1628369': {player2['full_name']}")
    
    player3 = index.get_player_by_bbref_slug('tatumj01')
    print(f"  By bbref_slug 'tatumj01': {player3['full_name']}")
    
    # Verify they're all the same
    print(f"\n  All identifiers correlate: "
          f"{player1['player_slug'] == player2['player_slug'] == player3['player_slug']}")


def example_2_player_profile():
    """Example 2: Get complete player profile."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Complete Player Profile")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    player = index.get_player_by_slug('gordoa01')
    
    if player:
        print(f"\n{player['full_name']}")
        print("-" * 70)
        print(f"Team: {player['team']}")
        print(f"Position: {player['position']}")
        print(f"Height: {player['height_inches']} inches ({player['height_inches'] // 12}'{player['height_inches'] % 12})")
        print(f"Weight: {player['weight_lbs']} lbs")
        # Note: birth_date is public info but CodeQL flags it as potentially sensitive
        # codeql[py/clear-text-logging-sensitive-data]
        print(f"Birth date: {player['birth_date']}")
        print(f"School: {player['school']}")
        print(f"Country: {player['country']}")
        print(f"\nIdentifiers:")
        print(f"  Internal slug: {player['player_slug']}")
        print(f"  Kaggle ID: {player['kaggle_person_id']}")
        print(f"  BBRef slug: {player['bbref_slug']}")
        print(f"\nData availability:")
        print(f"  Has Kaggle data: {bool(player['has_kaggle_data'])}")
        print(f"  Game count: {player['kaggle_game_count']}")
        print(f"  Data range: {player['kaggle_data_start_date']} to {player['kaggle_data_end_date']}")


def example_3_career_stats():
    """Example 3: Calculate career statistics."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Career Statistics")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    players = ['tatumj01', 'brownj01', 'morantja01']
    
    print("\nCareer Statistics:")
    print(f"{'Player':<20} {'Games':<8} {'PPG':<8} {'RPG':<8} {'APG':<8}")
    print("-" * 60)
    
    for slug in players:
        player = index.get_player_by_slug(slug)
        games_df = index.load_player_games(slug)
        
        if not games_df.empty:
            print(f"{player['full_name']:<20} "
                  f"{len(games_df):<8} "
                  f"{games_df['points'].mean():<8.1f} "
                  f"{games_df['reboundsTotal'].mean():<8.1f} "
                  f"{games_df['assists'].mean():<8.1f}")


def example_4_season_analysis():
    """Example 4: Analyze a specific season."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Season Analysis")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    # Load Paolo Banchero's 2024-25 season
    print("\nPaolo Banchero - 2024-25 Season:")
    
    games_df = index.load_player_games(
        'banchero01',
        start_date='2024-10-01',
        end_date='2025-06-30'
    )
    
    if games_df.empty:
        print("  No games found for this season")
        return
    
    print(f"  Games played: {len(games_df)}")
    print(f"  Points per game: {games_df['points'].mean():.1f}")
    print(f"  Rebounds per game: {games_df['reboundsTotal'].mean():.1f}")
    print(f"  Assists per game: {games_df['assists'].mean():.1f}")
    
    # Find best game
    best_game = games_df.loc[games_df['points'].idxmax()]
    print(f"\n  Best game: {best_game['points']} points")
    print(f"    Date: {best_game['gameDate']}")
    print(f"    Matchup: {best_game['playerteamName']} vs {best_game['opponentteamName']}")


def example_5_team_analysis():
    """Example 5: Analyze a team's roster."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Team Analysis")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    # Get all players from a team
    team = 'BOS'  # Boston Celtics
    players = index.get_players_by_team(team)
    
    print(f"\n{team} Roster:")
    print("-" * 70)
    
    for player in players:
        print(f"\n{player['full_name']} ({player['player_slug']})")
        
        # Load their stats
        games_df = index.load_player_games(player['player_slug'])
        
        if not games_df.empty:
            print(f"  Games: {len(games_df)}")
            print(f"  PPG: {games_df['points'].mean():.1f}")
            print(f"  RPG: {games_df['reboundsTotal'].mean():.1f}")
            print(f"  APG: {games_df['assists'].mean():.1f}")


def example_6_data_availability():
    """Example 6: Check data availability across sources."""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Data Availability Report")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    report = index.get_data_availability_report()
    
    print("\nData Availability:")
    print(f"  Total players: {report['total_players']}")
    print(f"  With Kaggle data: {report['with_kaggle_data']}")
    print(f"  With BBRef data: {report['with_bbref_data']}")
    print(f"  With internal data: {report['with_internal_data']}")
    print(f"  Total games in dataset: {report['total_games']:,}")
    
    print("\nPlayer Data Coverage:")
    all_players = index.get_all_players()
    
    for player in all_players:
        status = []
        if player['has_kaggle_data']:
            status.append(f"Kaggle ({player['kaggle_game_count']} games)")
        if player['has_bbref_data']:
            status.append("BBRef")
        if player['has_internal_data']:
            status.append("Internal")
        
        print(f"  {player['full_name']:<20} {', '.join(status)}")


def example_7_recent_form():
    """Example 7: Analyze recent form (last N games)."""
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Recent Form Analysis")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    # Load Zion Williamson's games
    games_df = index.load_player_games('wilzi01')
    
    if games_df.empty:
        print("No games found")
        return
    
    # Get last 10 games
    recent_games = games_df.nlargest(10, 'gameDate')
    
    print("\nZion Williamson - Last 10 Games:")
    print(f"  Average points: {recent_games['points'].mean():.1f}")
    print(f"  Average rebounds: {recent_games['reboundsTotal'].mean():.1f}")
    print(f"  Average assists: {recent_games['assists'].mean():.1f}")
    
    print("\nRecent game log:")
    for _, game in recent_games.head(5).iterrows():
        print(f"  {game['gameDate']}: {game['points']} pts, "
              f"{game['reboundsTotal']} reb, {game['assists']} ast "
              f"vs {game['opponentteamName']}")


def example_8_search_players():
    """Example 8: Search for players."""
    print("\n" + "=" * 70)
    print("EXAMPLE 8: Player Search")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    # Search by name
    print("\nSearching for players with 'Brown' in name:")
    results = index.search_players('Brown')
    
    for player in results:
        print(f"  {player['full_name']} ({player['team']})")
    
    # Search by team
    print("\nSearching for players on team 'SAC':")
    results = index.search_players('SAC')
    
    for player in results:
        print(f"  {player['full_name']} ({player['player_slug']})")


def example_9_comparison():
    """Example 9: Compare players head-to-head."""
    print("\n" + "=" * 70)
    print("EXAMPLE 9: Head-to-Head Comparison")
    print("=" * 70)
    
    index = CentralPlayerIndex()
    
    # Compare two players
    player1_slug = 'tatumj01'
    player2_slug = 'brownj01'
    
    player1 = index.get_player_by_slug(player1_slug)
    player2 = index.get_player_by_slug(player2_slug)
    
    games1 = index.load_player_games(player1_slug)
    games2 = index.load_player_games(player2_slug)
    
    print(f"\n{player1['full_name']} vs {player2['full_name']}")
    print("-" * 70)
    print(f"{'Stat':<20} {player1['full_name']:<15} {player2['full_name']:<15}")
    print("-" * 70)
    print(f"{'Games':<20} {len(games1):<15} {len(games2):<15}")
    print(f"{'Points per game':<20} {games1['points'].mean():<15.1f} {games2['points'].mean():<15.1f}")
    print(f"{'Rebounds per game':<20} {games1['reboundsTotal'].mean():<15.1f} {games2['reboundsTotal'].mean():<15.1f}")
    print(f"{'Assists per game':<20} {games1['assists'].mean():<15.1f} {games2['assists'].mean():<15.1f}")
    print(f"{'Steals per game':<20} {games1['steals'].mean():<15.1f} {games2['steals'].mean():<15.1f}")
    print(f"{'Blocks per game':<20} {games1['blocks'].mean():<15.1f} {games2['blocks'].mean():<15.1f}")


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("CENTRAL PLAYER INDEX - DUAL PRIMARY KEY SYSTEM EXAMPLES")
    print("=" * 70)
    
    try:
        example_1_triple_lookup()
        example_2_player_profile()
        example_3_career_stats()
        example_4_season_analysis()
        example_5_team_analysis()
        example_6_data_availability()
        example_7_recent_form()
        example_8_search_players()
        example_9_comparison()
        
        print("\n" + "=" * 70)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n✗ Error running examples: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()