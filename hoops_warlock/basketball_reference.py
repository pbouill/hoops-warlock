"""
Basketball Reference integration for hoops-warlock
Provides NBA statistics, schedules, and player data from Basketball-Reference.com
"""

import pandas as pd
from typing import Optional, List, Dict, Any
import logging
import requests
from bs4 import BeautifulSoup
import time
from datetime import datetime

from .models import (
    PlayerStats, TeamStats, TeamRoster, GameSchedule, 
    InjuryReport, BasketballReferenceResponse, Position
)

logger = logging.getLogger(__name__)

class BasketballReferenceClient:
    """Client for fetching NBA data from Basketball-Reference.com"""
    
    def __init__(self):
        self.season = 2024  # Current season
        self.base_url = "https://www.basketball-reference.com"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; HoopsWarlock/1.0)'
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
    
    def _parse_position(self, position_str: str) -> Optional[Position]:
        """Parse position string to Position enum"""
        if not position_str:
            return None
        
        position_map = {
            'PG': Position.PG, 'Point Guard': Position.PG,
            'SG': Position.SG, 'Shooting Guard': Position.SG,
            'SF': Position.SF, 'Small Forward': Position.SF,
            'PF': Position.PF, 'Power Forward': Position.PF,
            'C': Position.C, 'Center': Position.C
        }
        
        return position_map.get(position_str.strip())
    
    def get_team_stats(self, team: str, season: Optional[int] = None) -> BasketballReferenceResponse:
        """Get team statistics for a specific season"""
        season = season or self.season
        url = f"{self.base_url}/teams/{team}/{season}.html"
        
        html = self._fetch_page(url)
        if not html:
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=f"Failed to fetch team stats for {team} {season}"
            )
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            # Find the team stats table
            table = soup.find('table', {'id': 'team_stats'})
            if not table:
                return BasketballReferenceResponse(
                    data=None, 
                    success=False, 
                    error=f"Team stats table not found for {team} {season}"
                )
            
            df = pd.read_html(str(table))[0]
            
            # Convert to TeamStats model
            # This is a simplified conversion - in practice you'd need to map the columns
            team_stats = TeamStats(
                team=team,
                season=season,
                games_played=int(df.iloc[0].get('G', 0)) if 'G' in df.columns else None,
                wins=int(df.iloc[0].get('W', 0)) if 'W' in df.columns else None,
                losses=int(df.iloc[0].get('L', 0)) if 'L' in df.columns else None,
                points_per_game=float(df.iloc[0].get('PTS', 0)) if 'PTS' in df.columns else None
            )
            
            return BasketballReferenceResponse(
                data=team_stats,
                success=True
            )
            
        except Exception as e:
            logger.error(f"Error parsing team stats for {team} {season}: {e}")
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=str(e)
            )
    
    def get_player_stats(self, player_name: str, stat_type: str = 'PER_GAME') -> BasketballReferenceResponse:
        """Get player statistics"""
        # This is a simplified approach - in a real implementation, you'd need to
        # search for the player and then fetch their stats page
        logger.info(f"Player stats for {player_name} would be fetched here")
        
        # Return a mock response for now
        return BasketballReferenceResponse(
            data=None,
            success=False,
            error="Player stats implementation pending"
        )
    
    def get_team_roster(self, team: str, season: Optional[int] = None) -> BasketballReferenceResponse:
        """Get team roster"""
        season = season or self.season
        url = f"{self.base_url}/teams/{team}/{season}.html"
        
        html = self._fetch_page(url)
        if not html:
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=f"Failed to fetch roster for {team} {season}"
            )
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            # Find the roster table
            table = soup.find('table', {'id': 'roster'})
            if not table:
                return BasketballReferenceResponse(
                    data=None, 
                    success=False, 
                    error=f"Roster table not found for {team} {season}"
                )
            
            df = pd.read_html(str(table))[0]
            
            # Convert to PlayerStats models
            players = []
            for _, row in df.iterrows():
                player_name = row.get('Player', '')
                if not player_name:
                    continue
                
                position = self._parse_position(row.get('Pos', ''))
                
                player = PlayerStats(
                    player_name=player_name,
                    team=team,
                    position=position,
                    age=int(row.get('Age', 0)) if row.get('Age') else None
                )
                players.append(player)
            
            roster = TeamRoster(
                team=team,
                season=season,
                players=players
            )
            
            return BasketballReferenceResponse(
                data=roster,
                success=True
            )
            
        except Exception as e:
            logger.error(f"Error parsing roster for {team} {season}: {e}")
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=str(e)
            )
    
    def get_season_schedule(self, season: Optional[int] = None) -> BasketballReferenceResponse:
        """Get season schedule"""
        season = season or self.season
        url = f"{self.base_url}/leagues/NBA_{season}_schedule.html"
        
        html = self._fetch_page(url)
        if not html:
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=f"Failed to fetch schedule for {season}"
            )
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            # Find the schedule table
            table = soup.find('table', {'id': 'schedule'})
            if not table:
                return BasketballReferenceResponse(
                    data=None, 
                    success=False, 
                    error=f"Schedule table not found for {season}"
                )
            
            df = pd.read_html(str(table))[0]
            
            # Convert to GameSchedule models
            games = []
            for _, row in df.iterrows():
                # This is a simplified conversion - in practice you'd need to parse the data properly
                game = GameSchedule(
                    date=datetime.now().date(),  # Placeholder
                    home_team=row.get('Home', ''),
                    away_team=row.get('Visitor', ''),
                    home_score=int(row.get('Home_pts', 0)) if row.get('Home_pts') else None,
                    away_score=int(row.get('Visitor_pts', 0)) if row.get('Visitor_pts') else None,
                    status=row.get('Status', ''),
                    arena=row.get('Arena', ''),
                    attendance=int(row.get('Attendance', 0)) if row.get('Attendance') else None
                )
                games.append(game)
            
            return BasketballReferenceResponse(
                data=games,
                success=True
            )
            
        except Exception as e:
            logger.error(f"Error parsing schedule for {season}: {e}")
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=str(e)
            )
    
    def get_injury_report(self) -> BasketballReferenceResponse:
        """Get current injury report"""
        url = f"{self.base_url}/friv/injuries.fcgi"
        
        html = self._fetch_page(url)
        if not html:
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error="Failed to fetch injury report"
            )
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            # Find the injury table
            table = soup.find('table', {'id': 'injuries'})
            if not table:
                return BasketballReferenceResponse(
                    data=None, 
                    success=False, 
                    error="Injury table not found"
                )
            
            df = pd.read_html(str(table))[0]
            
            # Convert to InjuryReport models
            injuries = []
            for _, row in df.iterrows():
                injury = InjuryReport(
                    player_name=row.get('Player', ''),
                    team=row.get('Team', ''),
                    injury=row.get('Injury', ''),
                    status=row.get('Status', ''),
                    expected_return=None  # Would need to parse date
                )
                injuries.append(injury)
            
            return BasketballReferenceResponse(
                data=injuries,
                success=True
            )
            
        except Exception as e:
            logger.error(f"Error parsing injury report: {e}")
            return BasketballReferenceResponse(
                data=None, 
                success=False, 
                error=str(e)
            )

# Global client instance
bbref_client = BasketballReferenceClient()

def get_nba_data():
    """Get NBA data client"""
    return bbref_client