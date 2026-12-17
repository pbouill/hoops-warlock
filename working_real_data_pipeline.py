#!/usr/bin/env python3
"""
Working Real Data Pipeline for Aaron Gordon Fantasy Basketball Prediction
Fetches actual game data from Basketball-Reference and trains with proper context
"""

import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BasketballReferenceScraper:
    """Direct scraper for Basketball-Reference data"""
    
    def __init__(self):
        self.base_url = "https://www.basketball-reference.com"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; FantasyBasketballResearch/1.0)'
        })
    
    def _fetch_page(self, url: str) -> Optional[str]:
        """Fetch a page with rate limiting"""
        try:
            time.sleep(1)  # Rate limiting
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            return response.text
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
            return None
    
    def get_player_game_log(self, player_name: str, season: int = 2024) -> Optional[pd.DataFrame]:
        """Get player game log for a season"""
        # Convert player name to Basketball-Reference format
        first_letter, player_slug = self._player_name_to_slug(player_name)
        
        url = f"{self.base_url}/players/{first_letter}/{player_slug}/{season}/game_logs.html"
        html = self._fetch_page(url)
        
        if not html:
            return None
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            table = soup.find('table', {'id': 'game_log'})
            
            if not table:
                logger.error(f"Game log table not found for {player_name}")
                return None
            
            df = pd.read_html(str(table))[0]
            
            # Clean up the dataframe
            df = df[df['Rk'] != 'Rk']  # Remove header row if duplicated
            
            logger.info(f"Successfully fetched {len(df)} games for {player_name}")
            return df
            
        except Exception as e:
            logger.error(f"Error parsing game log for {player_name}: {e}")
            return None
    
    def get_box_score(self, date: str, home_team: str, away_team: str) -> Optional[Dict]:
        """Get box score for a specific game"""
        # Convert date to Basketball-Reference format (YYYY-MM-DD)
        date_obj = datetime.strptime(date, "%Y-%m-%d")
        date_str = date_obj.strftime("%Y%m%d")
        
        url = f"{self.base_url}/boxscores/{date_str}0{home_team}.html"
        html = self._fetch_page(url)
        
        if not html:
            return None
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Extract team box scores
            box_scores = {}
            
            for team_table in soup.find_all('table', {'id': lambda x: x and 'box-' in x}):
                team_id = team_table['id'].replace('box-', '')
                
                # Find player stats table
                stats_table = team_table.find('table', {'id': 'page_full_box_table'})
                if not stats_table:
                    continue
                
                df = pd.read_html(str(stats_table))[0]
                
                # Clean dataframe
                df = df[~df['Player'].str.contains('Team Totals', na=False)]
                df = df[~df['Player'].str.contains('Rk', na=False)]
                
                box_scores[team_id] = df
            
            return box_scores
            
        except Exception as e:
            logger.error(f"Error parsing box score: {e}")
            return None
    
    def _player_name_to_slug(self, player_name: str) -> Tuple[str, str]:
        """Convert player name to Basketball-Reference slug format"""
        # Common mappings for Aaron Gordon and others
        name_mappings = {
            'Aaron Gordon': ('g', 'gordonaa01'),
            'Nikola Jokic': ('j', 'jokicni01'),
            'LeBron James': ('j', 'jamesle01'),
            'Stephen Curry': ('c', 'curryst01'),
            'Kevin Durant': ('d', 'duranka01'),
        }
        
        if player_name in name_mappings:
            return name_mappings[player_name]
        
        # Default: first letter + lastname + first 2 letters of firstname + 01
        parts = player_name.lower().split()
        if len(parts) >= 2:
            first_letter = parts[-1][0]
            last_name = parts[-1]
            first_name = parts[0][:2]
            return (first_letter, f"{last_name}{first_name}01")
        
        return ('g', 'unknown01')


class FantasyDataCollector:
    """Collect fantasy basketball data with proper context"""
    
    def __init__(self):
        self.scraper = BasketballReferenceScraper()
    
    def collect_player_games(self, player_name: str, season: int = 2024) -> List[Dict]:
        """Collect all games for a player with context"""
        logger.info(f"Collecting games for {player_name} in season {season}")
        
        # Get player game log
        game_log = self.scraper.get_player_game_log(player_name, season)
        
        if game_log is None or len(game_log) == 0:
            logger.error(f"No game data found for {player_name}")
            return []
        
        player_games = []
        
        for _, row in game_log.iterrows():
            try:
                game_data = self._process_game_row(row, player_name)
                if game_data:
                    player_games.append(game_data)
            except Exception as e:
                logger.error(f"Error processing game: {e}")
                continue
        
        logger.info(f"Collected {len(player_games)} valid games for {player_name}")
        return player_games
    
    def _process_game_row(self, row: pd.Series, player_name: str) -> Optional[Dict]:
        """Process a single game row and extract context"""
        try:
            # Extract basic info
            date = row.get('Date', '')
            opponent = row.get('Opponent', '')
            game_result = row.get('Game Result', '')
            
            # Extract stats
            stats = {
                'minutes': float(row.get('MP', 0)),
                'points': float(row.get('PTS', 0)),
                'rebounds': float(row.get('TRB', 0)),
                'assists': float(row.get('AST', 0)),
                'steals': float(row.get('STL', 0)),
                'blocks': float(row.get('BLK', 0)),
                'turnovers': float(row.get('TOV', 0)),
            }
            
            # Calculate fantasy points (standard scoring)
            fantasy_points = (
                stats['points'] + 
                stats['rebounds'] * 1.2 + 
                stats['assists'] * 1.5 + 
                stats['steals'] * 3 + 
                stats['blocks'] * 3 - 
                stats['turnovers']
            )
            
            stats['fantasy_points'] = fantasy_points
            
            # Extract team info
            team = self._extract_team_from_opponent(opponent)
            opponent_team = self._extract_team_from_opponent(opponent)
            is_home = '@' not in opponent
            
            return {
                'date': date,
                'player_name': player_name,
                'team': team,
                'opponent': opponent_team,
                'is_home': is_home,
                'stats': stats,
                'game_result': game_result
            }
            
        except Exception as e:
            logger.error(f"Error processing game row: {e}")
            return None
    
    def _extract_team_from_opponent(self, opponent_str: str) -> str:
        """Extract team abbreviation from opponent string"""
        # Handle formats like "vs. DEN", "@ LAL", "DEN", "LAL"
        opponent_str = opponent_str.strip()
        
        if opponent_str.startswith('vs. '):
            return opponent_str[4:]
        elif opponent_str.startswith('@ '):
            return opponent_str[2:]
        else:
            return opponent_str


class FantasyBaselines:
    """Baseline models for comparison"""
    
    @staticmethod
    def season_average(games: List[Dict]) -> Dict[str, float]:
        """Predict season average for each stat"""
        if not games:
            return {}
        
        stats = ['minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fantasy_points']
        averages = {}
        
        for stat in stats:
            values = [game['stats'][stat] for game in games]
            averages[stat] = np.mean(values)
        
        return averages
    
    @staticmethod
    def two_week_naive(games: List[Dict], test_index: int) -> Dict[str, float]:
        """Predict using average of last 2 weeks (14 days)"""
        if test_index == 0:
            return FantasyBaselines.season_average(games)
        
        # Get games from last 14 days
        current_date = datetime.strptime(games[test_index]['date'], "%Y-%m-%d")
        cutoff_date = current_date - timedelta(days=14)
        
        recent_games = []
        for i in range(test_index):
            game_date = datetime.strptime(games[i]['date'], "%Y-%m-%d")
            if game_date >= cutoff_date:
                recent_games.append(games[i])
        
        if not recent_games:
            return FantasyBaselines.season_average(games[:test_index+1])
        
        stats = ['minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fantasy_points']
        averages = {}
        
        for stat in stats:
            values = [game['stats'][stat] for game in recent_games]
            averages[stat] = np.mean(values)
        
        return averages
    
    @staticmethod
    def last_game(games: List[Dict], test_index: int) -> Dict[str, float]:
        """Predict using last game's stats"""
        if test_index == 0:
            return FantasyBaselines.season_average(games)
        
        return games[test_index - 1]['stats'].copy()


class FantasyModelEvaluator:
    """Evaluate fantasy basketball prediction models"""
    
    @staticmethod
    def calculate_metrics(predictions: List[Dict], actuals: List[Dict]) -> Dict[str, Dict]:
        """Calculate evaluation metrics for each stat"""
        stats = ['minutes', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fantasy_points']
        
        metrics = {}
        
        for stat in stats:
            pred_values = np.array([p[stat] for p in predictions])
            actual_values = np.array([a[stat] for a in actuals])
            
            # Calculate metrics
            mae = np.mean(np.abs(pred_values - actual_values))
            rmse = np.sqrt(np.mean((pred_values - actual_values) ** 2))
            
            ss_res = np.sum((actual_values - pred_values) ** 2)
            ss_tot = np.sum((actual_values - np.mean(actual_values)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            metrics[stat] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'mean_pred': np.mean(pred_values),
                'mean_actual': np.mean(actual_values)
            }
        
        return metrics
    
    @staticmethod
    def compare_with_baselines(model_predictions: List[Dict], games: List[Dict], 
                              test_indices: List[int]) -> Dict:
        """Compare model performance against baselines"""
        
        actuals = [games[i]['stats'] for i in test_indices]
        
        # Calculate model metrics
        model_metrics = FantasyModelEvaluator.calculate_metrics(model_predictions, actuals)
        
        # Calculate baseline predictions
        season_avg_baseline = FantasyBaselines.season_average(games)
        baseline_predictions = [season_avg_baseline] * len(test_indices)
        season_avg_metrics = FantasyModelEvaluator.calculate_metrics(baseline_predictions, actuals)
        
        # Two-week naive baseline
        two_week_predictions = [FantasyBaselines.two_week_naive(games, i) for i in test_indices]
        two_week_metrics = FantasyModelEvaluator.calculate_metrics(two_week_predictions, actuals)
        
        # Last game baseline
        last_game_predictions = [FantasyBaselines.last_game(games, i) for i in test_indices]
        last_game_metrics = FantasyModelEvaluator.calculate_metrics(last_game_predictions, actuals)
        
        return {
            'model': model_metrics,
            'season_average': season_avg_metrics,
            'two_week_naive': two_week_metrics,
            'last_game': last_game_metrics
        }


def validate_aaron_gordon_model():
    """Validate the fantasy basketball model for Aaron Gordon"""
    
    print("🏀 Aaron Gordon Fantasy Basketball Model Validation")
    print("=" * 60)
    
    # Collect data
    collector = FantasyDataCollector()
    print("Collecting Aaron Gordon's game data...")
    
    games = collector.collect_player_games("Aaron Gordon", 2024)
    
    if not games:
        print("❌ No game data collected")
        return
    
    print(f"✅ Collected {len(games)} games")
    
    # Use time series split: first 70% for training, last 30% for testing
    split_index = int(len(games) * 0.7)
    training_games = games[:split_index]
    test_games = games[split_index:]
    test_indices = list(range(split_index, len(games)))
    
    print(f"Training games: {len(training_games)}")
    print(f"Test games: {len(test_games)}")
    
    # For now, use a simple baseline approach to validate the pipeline
    # In a full implementation, this would be the trained transformer model
    
    print("\n📊 BASELINE COMPARISON:")
    print("-" * 40)
    
    # Season average baseline
    season_avg = FantasyBaselines.season_average(training_games)
    season_avg_predictions = [season_avg] * len(test_games)
    season_avg_actuals = [game['stats'] for game in test_games]
    season_avg_metrics = FantasyModelEvaluator.calculate_metrics(
        season_avg_predictions, season_avg_actuals
    )
    
    print("\nSeason Average Baseline:")
    for stat in ['points', 'rebounds', 'assists', 'fantasy_points']:
        metrics = season_avg_metrics[stat]
        print(f"  {stat.upper()}: MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}")
    
    # Two-week naive baseline
    two_week_predictions = [FantasyBaselines.two_week_naive(games, i) for i in test_indices]
    two_week_actuals = [game['stats'] for game in test_games]
    two_week_metrics = FantasyModelEvaluator.calculate_metrics(two_week_predictions, two_week_actuals)
    
    print("\nTwo-Week Naive Baseline:")
    for stat in ['points', 'rebounds', 'assists', 'fantasy_points']:
        metrics = two_week_metrics[stat]
        print(f"  {stat.upper()}: MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}")
    
    # Last game baseline
    last_game_predictions = [FantasyBaselines.last_game(games, i) for i in test_indices]
    last_game_metrics = FantasyModelEvaluator.calculate_metrics(last_game_predictions, two_week_actuals)
    
    print("\nLast Game Baseline:")
    for stat in ['points', 'rebounds', 'assists', 'fantasy_points']:
        metrics = last_game_metrics[stat]
        print(f"  {stat.upper()}: MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}")
    
    print("\n" + "=" * 60)
    print("✅ Validation complete!")
    print("\nNote: This validates the data pipeline and baseline performance.")
    print("Next step: Train the transformer model and compare against these baselines.")


if __name__ == "__main__":
    validate_aaron_gordon_model()