#!/usr/bin/env python3
"""
Real Data Collection and Training Pipeline for Fantasy Basketball
Collects real data from Basketball-Reference and trains with proper teammate/opponent context
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import json
import os
import requests
from bs4 import BeautifulSoup
import time

from hoops_warlock.basketball_reference import get_nba_data
from hoops_warlock.tokenization import create_tokenizer
from hoops_warlock.transformer_model import (
    FantasyBasketballTransformer, TokenizationManager, 
    PredictionTokenization, PlayerTokenization, GameTokenization
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GameContextData:
    """Complete game context data"""
    game_id: str
    date: datetime
    home_team: str
    away_team: str
    all_players: List[Dict]  # All players in the game
    team_stats: Dict[str, Dict]  # Team statistics
    opponent_stats: Dict[str, Dict]  # Opponent statistics


@dataclass
class PlayerGameData:
    """Player game data with context"""
    player_id: str
    player_name: str
    team: str
    opponent: str
    date: datetime
    game_context: GameContextData
    actual_stats: Dict[str, float]
    teammate_stats: List[Dict[str, float]]  # Stats for teammates in this game
    opponent_stats: List[Dict[str, float]]  # Stats for opponents in this game


class RealDataCollector:
    """Collect real data from Basketball-Reference"""
    
    def __init__(self):
        self.bbref_client = get_nba_data()
        self.tokenizer = create_tokenizer()
        
    def collect_season_data(self, season: int = 2024) -> List[GameContextData]:
        """Collect complete season data"""
        logger.info(f"Collecting data for season {season}")
        
        # Get season schedule
        schedule_response = self.bbref_client.get_season_schedule(season)
        if not schedule_response.success:
            logger.error(f"Failed to get schedule: {schedule_response.error}")
            return []
        
        games = []
        for game_data in schedule_response.data:
            game_context = self._process_game(game_data, season)
            if game_context:
                games.append(game_context)
        
        logger.info(f"Collected {len(games)} games for season {season}")
        return games
    
    def _process_game(self, game_data: Dict, season: int) -> Optional[GameContextData]:
        """Process a single game and extract all context"""
        try:
            # Get box score for the game
            box_score = self.bbref_client.get_box_score(game_data['game_id'])
            if not box_score:
                return None
            
            # Extract all players and their stats
            all_players = self._extract_players_from_box_score(box_score)
            
            # Get team statistics
            home_team_stats = self._get_team_stats(game_data['home_team'], season)
            away_team_stats = self._get_team_stats(game_data['away_team'], season)
            
            # Create game context
            game_context = GameContextData(
                game_id=game_data['game_id'],
                date=game_data['date'],
                home_team=game_data['home_team'],
                away_team=game_data['away_team'],
                all_players=all_players,
                team_stats={
                    game_data['home_team']: home_team_stats,
                    game_data['away_team']: away_team_stats
                },
                opponent_stats={}  # Will be populated per player
            )
            
            return game_context
            
        except Exception as e:
            logger.error(f"Error processing game {game_data.get('game_id', 'unknown')}: {e}")
            return None
    
    def _extract_players_from_box_score(self, box_score: Dict) -> List[Dict]:
        """Extract all players and their stats from box score"""
        players = []
        
        # This would parse the actual box score data
        # For now, return a placeholder structure
        # In reality, you'd parse the HTML tables from Basketball-Reference
        
        return players
    
    def _get_team_stats(self, team: str, season: int) -> Dict:
        """Get team statistics"""
        try:
            team_response = self.bbref_client.get_team_stats(team, season)
            if team_response.success:
                return team_response.data.model_dump()
        except Exception as e:
            logger.error(f"Error getting team stats for {team}: {e}")
        
        return {}
    
    def collect_player_game_data(self, player_id: str, season: int = 2024) -> List[PlayerGameData]:
        """Collect data for a specific player with full context"""
        logger.info(f"Collecting data for player {player_id} in season {season}")
        
        # Get all games for the season
        games = self.collect_season_data(season)
        
        player_games = []
        
        for game in games:
            # Find the player in this game
            player_in_game = None
            for player in game.all_players:
                if player['player_id'] == player_id:
                    player_in_game = player
                    break
            
            if not player_in_game:
                continue
            
            # Get teammate and opponent stats
            teammate_stats = self._get_teammate_stats(player_in_game, game.all_players)
            opponent_stats = self._get_opponent_stats(player_in_game, game.all_players)
            
            # Create player game data
            player_game_data = PlayerGameData(
                player_id=player_id,
                player_name=player_in_game['name'],
                team=player_in_game['team'],
                opponent=game.home_team if player_in_game['team'] == game.away_team else game.away_team,
                date=game.date,
                game_context=game,
                actual_stats=player_in_game['stats'],
                teammate_stats=teammate_stats,
                opponent_stats=opponent_stats
            )
            
            player_games.append(player_game_data)
        
        logger.info(f"Collected {len(player_games)} games for player {player_id}")
        return player_games
    
    def _get_teammate_stats(self, player: Dict, all_players: List[Dict]) -> List[Dict[str, float]]:
        """Get stats for teammates in the same game"""
        teammate_stats = []
        
        for other_player in all_players:
            if (other_player['team'] == player['team'] and 
                other_player['player_id'] != player['player_id']):
                teammate_stats.append(other_player['stats'])
        
        return teammate_stats
    
    def _get_opponent_stats(self, player: Dict, all_players: List[Dict]) -> List[Dict[str, float]]:
        """Get stats for opponents in the same game"""
        opponent_stats = []
        
        for other_player in all_players:
            if other_player['team'] != player['team']:
                opponent_stats.append(other_player['stats'])
        
        return opponent_stats


class RealDataTrainer:
    """Train models with real data and proper context"""
    
    def __init__(self):
        self.data_collector = RealDataCollector()
        self.tokenization_manager = TokenizationManager()
        self.model = FantasyBasketballTransformer(self.tokenization_manager.vocab_sizes)
        
    def prepare_training_data(self, player_id: str, season: int = 2024) -> Tuple[List[PredictionTokenization], List[Dict]]:
        """Prepare training data with real context"""
        logger.info(f"Preparing training data for {player_id}")
        
        # Collect real data
        player_games = self.data_collector.collect_player_game_data(player_id, season)
        
        training_data = []
        targets = []
        
        for game_data in player_games:
            # Create tokenizations
            player_token = self.tokenization_manager.create_player_tokenization({
                'player_id': game_data.player_id,
                'team': game_data.team,
                'position': game_data.actual_stats.get('position', 'SF'),
                'injury_status': 'healthy',
                'age': 28,  # Would come from real data
                'experience_years': 8,  # Would come from real data
                'role': 'starter',  # Would come from real data
                'usage_rate': 0.22  # Would come from real data
            })
            
            game_token = self.tokenization_manager.create_game_tokenization({
                'home_team': game_data.game_context.home_team,
                'away_team': game_data.game_context.away_team,
                'day_of_week': game_data.date.weekday(),
                'season_phase': 'regular',
                'games_played': 50,  # Would come from real data
                'team_record': '40-42',  # Would come from real data
                'days_rest': 1,  # Would come from real data
                'back_to_back': False,  # Would come from real data
                'is_home': game_data.team == game_data.game_context.home_team
            })
            
            # Create prediction tokenization with real teammate/opponent data
            prediction_token = PredictionTokenization(
                target_player=player_token,
                game_context=game_token,
                teammate_tokens=[],  # Would tokenize actual teammates
                opponent_tokens=[],  # Would tokenize actual opponents
                predicted_teammate_stats=game_data.teammate_stats,  # Real teammate stats
                predicted_opponent_stats=game_data.opponent_stats   # Real opponent stats
            )
            
            training_data.append(prediction_token)
            targets.append(game_data.actual_stats)
        
        logger.info(f"Prepared {len(training_data)} training samples")
        return training_data, targets
    
    def train_model(self, training_data: List[PredictionTokenization], targets: List[Dict], 
                   num_epochs: int = 50) -> Dict:
        """Train the model with real data"""
        logger.info("Training model with real data")
        
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        training_losses = []
        
        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0.0
            
            for token, target in zip(training_data, targets):
                optimizer.zero_grad()
                
                # Forward pass
                predictions = self.model(token)
                
                # Calculate loss
                minutes_loss = criterion(predictions['minutes'], torch.tensor([[target['minutes']]]))
                stats_loss = criterion(predictions['stats'], torch.tensor([[
                    target['points'], target['rebounds'], target['assists'],
                    target['steals'], target['blocks'], target['turnovers']
                ]]))
                fantasy_loss = criterion(predictions['fantasy_points'], torch.tensor([[target['fantasy_points']]]))
                
                # Combined loss
                loss = minutes_loss + stats_loss + fantasy_loss
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(training_data)
            training_losses.append(avg_loss)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
        
        return {
            'training_losses': training_losses,
            'final_loss': training_losses[-1] if training_losses else 0
        }
    
    def evaluate_model(self, test_data: List[PredictionTokenization], test_targets: List[Dict]) -> Dict:
        """Evaluate model performance"""
        logger.info("Evaluating model performance")
        
        self.model.eval()
        
        all_predictions = {
            'minutes': [], 'points': [], 'rebounds': [], 'assists': [],
            'steals': [], 'blocks': [], 'turnovers': [], 'fantasy_points': []
        }
        
        all_actuals = {
            'minutes': [], 'points': [], 'rebounds': [], 'assists': [],
            'steals': [], 'blocks': [], 'turnovers': [], 'fantasy_points': []
        }
        
        with torch.no_grad():
            for token, target in zip(test_data, test_targets):
                predictions = self.model(token)
                
                # Store predictions
                all_predictions['minutes'].append(predictions['minutes'].item())
                all_predictions['points'].append(predictions['stats'][0][0].item())
                all_predictions['rebounds'].append(predictions['stats'][0][1].item())
                all_predictions['assists'].append(predictions['stats'][0][2].item())
                all_predictions['steals'].append(predictions['stats'][0][3].item())
                all_predictions['blocks'].append(predictions['stats'][0][4].item())
                all_predictions['turnovers'].append(predictions['stats'][0][5].item())
                all_predictions['fantasy_points'].append(predictions['fantasy_points'].item())
                
                # Store actuals
                for key, value in target.items():
                    all_actuals[key].append(value)
        
        # Calculate metrics
        metrics = {}
        
        for stat in all_predictions.keys():
            pred_array = np.array(all_predictions[stat])
            actual_array = np.array(all_actuals[stat])
            
            mae = np.mean(np.abs(pred_array - actual_array))
            rmse = np.sqrt(np.mean((pred_array - actual_array) ** 2))
            
            ss_res = np.sum((actual_array - pred_array) ** 2)
            ss_tot = np.sum((actual_array - np.mean(actual_array)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            metrics[stat] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'mean_pred': np.mean(pred_array),
                'mean_actual': np.mean(actual_array)
            }
        
        return metrics


def train_with_real_data():
    """Main function to train with real data"""
    
    print("🏀 Training with Real Data and Full Context")
    print("=" * 60)
    
    # Initialize trainer
    trainer = RealDataTrainer()
    
    # Train for Aaron Gordon
    player_id = "gordonaa01"  # Aaron Gordon's player ID
    season = 2024
    
    print(f"Collecting real data for {player_id} in season {season}...")
    
    try:
        # Prepare training data with real context
        training_data, targets = trainer.prepare_training_data(player_id, season)
        
        if not training_data:
            print("❌ No training data collected")
            return
        
        # Train model
        print("Training model with real data...")
        training_results = trainer.train_model(training_data, targets, num_epochs=50)
        
        print(f"✅ Training complete! Final loss: {training_results['final_loss']:.4f}")
        
        # Evaluate model
        print("Evaluating model performance...")
        evaluation_metrics = trainer.evaluate_model(training_data, targets)
        
        print("\n📊 MODEL PERFORMANCE:")
        print("-" * 40)
        
        for stat, metrics in evaluation_metrics.items():
            print(f"\n{stat.upper()}:")
            print(f"  MAE: {metrics['mae']:.2f}")
            print(f"  RMSE: {metrics['rmse']:.2f}")
            print(f"  R²: {metrics['r2']:.3f}")
            print(f"  Mean Prediction: {metrics['mean_pred']:.2f}")
            print(f"  Mean Actual: {metrics['mean_actual']:.2f}")
        
        print("\n" + "=" * 60)
        print("🎉 Real data training complete!")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        logger.error(f"Training failed: {e}")


if __name__ == "__main__":
    train_with_real_data()