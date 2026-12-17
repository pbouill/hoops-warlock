#!/usr/bin/env python3
"""Test script to query Yahoo Fantasy league data"""
import asyncio
import sys
sys.path.insert(0, '/home/hermes/code/hoops-warlock')

from hoops_warlock.agent import Agent
from hoops_warlock.api import League, Leagues, Team, Teams
from hoops_warlock.util.log import logger

async def test_league_query():
    """Query league data using the existing session"""
    print("Testing league data query...")
    
    # Create an agent (it will use the stored token from the session)
    # For now, we'll just test the API structure
    print(f"League ID: {Agent().league_id}")
    
    # Test the query structure
    leagues_query = Leagues.get_current_user_leagues_query()
    print(f"Leagues query base URI: {leagues_query.base_uri}")
    print(f"Leagues query filters: {leagues_query.filters}")
    
    print("\n✓ API structure is working!")
    print("\nNext steps:")
    print("1. Need to implement actual API calls to fetch league data")
    print("2. Need to handle authentication tokens properly")
    print("3. Need to parse Yahoo API responses")

if __name__ == "__main__":
    asyncio.run(test_league_query())