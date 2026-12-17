#!/usr/bin/env python3
"""
Test the tokenization system
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hoops_warlock.tokenization import create_tokenizer, load_tokenizer
from hoops_warlock.ml_models import PlayerPerformanceModel, PlayerGameContext
from datetime import datetime

def test_tokenization():
    """Test the tokenization system"""
    
    print("🔤 Testing Tokenization System")
    print("=" * 40)
    
    # Create tokenizer
    tokenizer = create_tokenizer()
    
    # Test player tokenization
    print("\n1. Player Tokenization:")
    tokenizer.add_player('jamesle01', ['LeBron James', 'LBJ', 'King James'])
    tokenizer.add_player('davisan02', ['Anthony Davis', 'AD'])
    
    player_id = tokenizer.player_tokenizer.encode_player('jamesle01')
    player_alias = tokenizer.player_tokenizer.encode_player('LeBron James')
    
    print(f"   LeBron James (ID): {player_id}")
    print(f"   LeBron James (alias): {player_alias}")
    print(f"   Same ID: {player_id == player_alias}")
    
    # Test team tokenization
    print("\n2. Team Tokenization:")
    team_id = tokenizer.team_tokenizer.encode_team('LAL')
    team_alias = tokenizer.team_tokenizer.encode_team('Los Angeles Lakers')
    
    print(f"   Lakers (abbr): {team_id}")
    print(f"   Lakers (alias): {team_alias}")
    print(f"   Same ID: {team_id == team_alias}")
    
    # Test position tokenization
    print("\n3. Position Tokenization:")
    pg_id = tokenizer.position_tokenizer.encode_position('PG')
    pg_full = tokenizer.position_tokenizer.encode_position('Point Guard')
    
    print(f"   PG (abbr): {pg_id}")
    print(f"   Point Guard (full): {pg_full}")
    print(f"   Same ID: {pg_id == pg_full}")
    
    # Test injury status tokenization
    print("\n4. Injury Status Tokenization:")
    healthy_id = tokenizer.injury_status_tokenizer.encode_status('healthy')
    questionable_id = tokenizer.injury_status_tokenizer.encode_status('questionable')
    
    print(f"   Healthy: {healthy_id}")
    print(f"   Questionable: {questionable_id}")
    
    # Test feature encoding
    print("\n5. Feature Encoding:")
    features = {
        'player_id': 'jamesle01',
        'team': 'LAL',
        'opponent': 'DEN',
        'position': 'SF',
        'injury_status': 'healthy',
        'season_phase': 'regular',
        'performance_trend': 'stable',
        'day_of_week': 0,
        'is_home': 1,
        'days_rest': 1,
        'back_to_back': 0,
        'games_played_this_season': 45,
        'minutes_per_game_season': 35.2,
        'active_teammates_count': 3,
        'star_teammates_count': 1,
        'active_opponents_count': 3,
        'opponent_defensive_rating': 112.5,
        'minutes_limit': 0
    }
    
    encoded_features = tokenizer.encode_features(features)
    print(f"   Encoded features: {encoded_features}")
    
    # Test vocabulary sizes
    print("\n6. Vocabulary Sizes:")
    vocab_sizes = tokenizer.get_vocab_sizes()
    for name, size in vocab_sizes.items():
        print(f"   {name}: {size}")
    
    # Test save/load
    print("\n7. Save/Load Test:")
    tokenizer.save('test_tokenizer.json')
    loaded_tokenizer = load_tokenizer('test_tokenizer.json')
    
    # Test that loaded tokenizer works
    loaded_player_id = loaded_tokenizer.player_tokenizer.encode_player('jamesle01')
    print(f"   Loaded player ID: {loaded_player_id}")
    print(f"   Save/Load successful: {loaded_player_id == player_id}")
    
    print("\n" + "=" * 40)
    print("🎉 Tokenization test complete!")

def test_model_with_tokenization():
    """Test the model with tokenization"""
    
    print("\n🏀 Testing Model with Tokenization")
    print("=" * 40)
    
    # Create model with tokenizer
    model = PlayerPerformanceModel()
    
    # Create game context
    context = PlayerGameContext(
        player_id='jamesle01',
        player_name='LeBron James',
        team='LAL',
        opponent='DEN',
        date=datetime(2024, 1, 15),
        is_home=True,
        day_of_week=0,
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
    
    # Extract and encode features
    features = model.extract_features(context)
    encoded_features = model.encode_features(features)
    
    print(f"\n1. Extracted Features:")
    for key, value in features.items():
        print(f"   {key}: {value}")
    
    print(f"\n2. Encoded Features:")
    for key, value in encoded_features.items():
        print(f"   {key}: {value}")
    
    # Test prediction
    prediction = model.predict_game_performance(context)
    
    print(f"\n3. Prediction:")
    print(f"   Minutes: {prediction.minutes_played:.1f}")
    print(f"   Points: {prediction.points:.1f}")
    print(f"   Rebounds: {prediction.rebounds:.1f}")
    print(f"   Assists: {prediction.assists:.1f}")
    print(f"   Fantasy Points: {prediction.fantasy_points:.1f}")
    
    print("\n" + "=" * 40)
    print("🎉 Model with tokenization test complete!")

if __name__ == "__main__":
    test_tokenization()
    test_model_with_tokenization()