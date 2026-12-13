#!/usr/bin/env python3
"""
Test the player performance prediction model
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
from hoops_warlock.ml_models import PlayerPerformanceModel, PlayerGameContext

def test_model():
    """Test the prediction model"""
    
    print("🏀 Testing Player Performance Prediction Model")
    print("=" * 50)
    
    # Create model
    model = PlayerPerformanceModel()
    
    # Test case 1: LeBron James vs Denver at home
    context1 = PlayerGameContext(
        player_id='jamesle01',
        player_name='LeBron James',
        team='LAL',
        opponent='DEN',
        date=datetime(2024, 1, 15),
        is_home=True,
        day_of_week=0,  # Monday
        season_phase='regular',
        days_rest=1,
        back_to_back=False,
        minutes_limit=None,
        injury_status='healthy',
        active_teammates=['davisan02', 'russeda01', 'reaveau01'],
        star_teammates=['davisan02'],
        active_opponents=['jokicni01', 'murrayja01', 'gordonaa01'],
        defensive_rating=112.5,
        games_played_this_season=45,
        minutes_per_game_season=35.2,
        performance_trend='stable'
    )
    
    print("\n1. LeBron James vs Denver (Home):")
    prediction1 = model.predict_game_performance(context1)
    print(f"   Predicted minutes: {prediction1.minutes_played:.1f}")
    print(f"   Predicted points: {prediction1.points:.1f}")
    print(f"   Predicted rebounds: {prediction1.rebounds:.1f}")
    print(f"   Predicted assists: {prediction1.assists:.1f}")
    print(f"   Predicted fantasy points: {prediction1.fantasy_points:.1f}")
    
    # Test case 2: Anthony Davis, back-to-back, away game
    context2 = PlayerGameContext(
        player_id='davisan02',
        player_name='Anthony Davis',
        team='LAL',
        opponent='GSW',
        date=datetime(2024, 1, 16),
        is_home=False,
        day_of_week=1,  # Tuesday
        season_phase='regular',
        days_rest=0,  # Back-to-back
        back_to_back=True,
        minutes_limit=None,
        injury_status='healthy',
        active_teammates=['jamesle01', 'russeda01', 'reaveau01'],
        star_teammates=['jamesle01'],
        active_opponents=['curryst01', 'thompsonkl01', 'greenmd01'],
        defensive_rating=108.3,
        games_played_this_season=40,
        minutes_per_game_season=34.8,
        performance_trend='improving'
    )
    
    print("\n2. Anthony Davis vs GSW (Away, Back-to-back):")
    prediction2 = model.predict_game_performance(context2)
    print(f"   Predicted minutes: {prediction2.minutes_played:.1f}")
    print(f"   Predicted points: {prediction2.points:.1f}")
    print(f"   Predicted rebounds: {prediction2.rebounds:.1f}")
    print(f"   Predicted assists: {prediction2.assists:.1f}")
    print(f"   Predicted fantasy points: {prediction2.fantasy_points:.1f}")
    
    # Test case 3: Player with injury
    context3 = PlayerGameContext(
        player_id='jamesle01',
        player_name='LeBron James',
        team='LAL',
        opponent='DEN',
        date=datetime(2024, 1, 17),
        is_home=True,
        day_of_week=2,  # Wednesday
        season_phase='regular',
        days_rest=1,
        back_to_back=False,
        minutes_limit=30,  # Minutes restriction
        injury_status='questionable',
        active_teammates=['davisan02', 'russeda01', 'reaveau01'],
        star_teammates=['davisan02'],
        active_opponents=['jokicni01', 'murrayja01', 'gordonaa01'],
        defensive_rating=112.5,
        games_played_this_season=45,
        minutes_per_game_season=35.2,
        performance_trend='stable'
    )
    
    print("\n3. LeBron James (Injured, Minutes Limit):")
    prediction3 = model.predict_game_performance(context3)
    print(f"   Predicted minutes: {prediction3.minutes_played:.1f}")
    print(f"   Predicted points: {prediction3.points:.1f}")
    print(f"   Predicted rebounds: {prediction3.rebounds:.1f}")
    print(f"   Predicted assists: {prediction3.assists:.1f}")
    print(f"   Predicted fantasy points: {prediction3.fantasy_points:.1f}")
    
    print("\n" + "=" * 50)
    print("🎉 Model test complete!")

if __name__ == "__main__":
    test_model()