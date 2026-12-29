#!/usr/bin/env python
"""
Central Player Index with Dual Primary Key System.

This module provides a unified player index that correlates:
- Internal player_slug (our identifier)
- Kaggle person_id (Kaggle dataset identifier)
- Basketball-Reference slug (BBRef identifier)

The players table serves as the central index for all data sources.

Data Loading Strategy:
- Downloads Kaggle data directly into memory using BytesIO
- Loads into pandas DataFrame from memory
- No files written to disk at all
- No cleanup needed
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from io import BytesIO
import requests
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from hoops_warlock.paths import DB_PATH

logger = logging.getLogger(__name__)

# Database and data paths
DB_URL = f'sqlite:///{DB_PATH}'
ROSTER_MAPPING_FILE = Path(__file__).parent / "roster_player_mapping.json"

# Kaggle API endpoints
KAGGLE_API_BASE = "https://www.kaggle.api.com"
KAGGLE_DATASET = "eoinamoore/historical-nba-data-and-player-box-scores"


class CentralPlayerIndex:
    """
    Central player index with dual primary key system.
    
    Maps three identifiers for each player:
    - player_slug: Internal identifier (PRIMARY KEY)
    - kaggle_person_id: Kaggle dataset identifier
    - bbref_slug: Basketball-Reference slug
    
    Tracks data availability across sources.
    
    Data is loaded on-demand from Kaggle directly into memory.
    No files written to disk.
    """
    
    def __init__(self):
        self.engine = create_engine(DB_URL, echo=False, connect_args={'check_same_thread': False})
        self.SessionLocal = sessionmaker(bind=self.engine)
        self.roster_mapping = self._load_roster_mapping()
        self._kaggle_data_cache: Dict[str, pd.DataFrame] = {}
    
    def _load_roster_mapping(self) -> Dict[str, Dict]:
        """Load roster slug to Kaggle person ID mapping from JSON file."""
        if not ROSTER_MAPPING_FILE.exists():
            logger.warning(f"Roster mapping file not found: {ROSTER_MAPPING_FILE}")
            return {}
        
        try:
            with open(ROSTER_MAPPING_FILE, 'r') as f:
                mapping = json.load(f)
            logger.info(f"Loaded roster mapping with {len(mapping)} players")
            return mapping
        except Exception as e:
            logger.error(f"Failed to load roster mapping: {e}")
            return {}
    
    def load_kaggle_data_in_memory(self, filename: str, usecols=None) -> pd.DataFrame:
        """
        Download Kaggle data directly into memory using kagglehub.
        
        This is the central data loading method for the codebase.
        Uses kagglehub to download dataset and load CSV into memory.
        
        Args:
            filename: Name of the CSV file to download (e.g., 'PlayerStatistics.csv')
            
        Returns:
            DataFrame loaded from Kaggle data in memory
            
        Raises:
            Exception: If download fails or file not found
        """
        # Check cache first. A usecols variant gets a distinct string key (hashed
        # column set) so the slim inference slice never collides with the full frame.
        if usecols:
            import hashlib
            _sig = hashlib.md5(",".join(sorted(usecols)).encode()).hexdigest()[:8]
            cache_key = f"{filename}::usecols{_sig}"
        else:
            cache_key = filename
        if cache_key in self._kaggle_data_cache:
            logger.debug(f"Using cached {filename}")
            return self._kaggle_data_cache[cache_key].copy()
        
        # Download from Kaggle using kagglehub
        try:
            logger.info(f"Downloading {filename} from Kaggle using kagglehub")
            
            import kagglehub
            from pathlib import Path
            
            # Download dataset (kagglehub handles auth automatically)
            dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
            logger.info(f"Dataset downloaded to: {dataset_path}")
            
            # Read CSV file from downloaded dataset into memory
            csv_path = Path(dataset_path) / filename
            if not csv_path.exists():
                raise FileNotFoundError(f"{filename} not found in dataset at {dataset_path}")
            
            df = pd.read_csv(csv_path, low_memory=False, usecols=usecols)
            
            # Cache in memory
            self._kaggle_data_cache[cache_key] = df.copy()
            
            logger.info(f"Loaded {len(df)} rows from {filename} into memory")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load {filename} into memory: {e}")
            raise
    
    def create_players_table(self) -> None:
        """
        Create the central players table with dual primary key system.
        
        Schema:
        - player_slug (PRIMARY KEY): Internal identifier
        - kaggle_person_id: Kaggle dataset identifier
        - bbref_slug: Basketball-Reference slug
        - full_name: Player's full name
        - team: Current team
        - data_availability: JSON tracking which sources have data
        - metadata: Additional player information
        """
        with self.engine.begin() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS players (
                    -- Primary identifiers
                    player_slug TEXT PRIMARY KEY,
                    kaggle_person_id TEXT UNIQUE,
                    bbref_slug TEXT UNIQUE,
                    nba_team_id INTEGER REFERENCES nba_teams(id),
                    
                    -- Player information
                    full_name TEXT NOT NULL,
                    first_name TEXT,
                    last_name TEXT,
                    position TEXT,
                    
                    -- Physical attributes
                    height_inches INTEGER,
                    weight_lbs INTEGER,
                    birth_date TEXT,
                    country TEXT,
                    school TEXT,
                    
                    -- Draft information
                    draft_year INTEGER,
                    draft_round INTEGER,
                    draft_number INTEGER,
                    jersey INTEGER,
                    
                    -- Data availability tracking
                    has_kaggle_data BOOLEAN DEFAULT 0,
                    has_bbref_data BOOLEAN DEFAULT 0,
                    has_internal_data BOOLEAN DEFAULT 1,
                    
                    -- Dataset identifier
                    kaggle_dataset TEXT,
                    
                    -- Data ranges
                    kaggle_data_start_date TEXT,
                    kaggle_data_end_date TEXT,
                    kaggle_game_count INTEGER DEFAULT 0,
                    
                    -- File locations
                    kaggle_data_file TEXT,
                    
                    -- Timestamps
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """))
            
            # Create indexes for fast lookups
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_players_kaggle_id 
                ON players(kaggle_person_id)
            """))
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_players_bbref_slug 
                ON players(bbref_slug)
            """))
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_players_full_name 
                ON players(full_name)
            """))
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_players_nba_team_id 
                ON players(nba_team_id)
            """))
        
        logger.info("Created central players table with dual primary key system")
    
    def populate_from_roster_mapping(self, verbose: bool = True) -> int:
        """
        Populate players table from roster mapping.
        
        Returns:
            Number of players inserted/updated
        """
        if not self.roster_mapping:
            logger.warning("No roster mappings loaded")
            return 0
        
        session = self.SessionLocal()
        inserted_count = 0
        
        try:
            # Load team mapping from nba_teams table
            team_map = {}
            for row in session.execute(text("SELECT id, team_code FROM nba_teams")).fetchall():
                team_map[row[1]] = row[0]
            
            for player_slug, mapping_info in self.roster_mapping.items():
                kaggle_id = mapping_info['kaggle_player_id']
                full_name = mapping_info['full_name']
                team_code = mapping_info.get('team', '')
                
                # Get nba_team_id from team code
                nba_team_id = team_map.get(team_code)
                
                # Split full name
                name_parts = full_name.split(' ', 1)
                first_name = name_parts[0] if len(name_parts) > 0 else ''
                last_name = name_parts[1] if len(name_parts) > 1 else ''
                
                # BBRef slug is typically the same as internal slug
                bbref_slug = player_slug
                
                # Check if player exists
                existing = session.execute(
                    text("SELECT player_slug FROM players WHERE player_slug = :slug"),
                    {'slug': player_slug}
                ).fetchone()
                
                player_data = {
                    'player_slug': player_slug,
                    'kaggle_person_id': kaggle_id,
                    'bbref_slug': bbref_slug,
                    'nba_team_id': nba_team_id,
                    'full_name': full_name,
                    'first_name': first_name,
                    'last_name': last_name,
                }
                
                if existing:
                    # Update existing
                    session.execute(text("""
                        UPDATE players 
                        SET kaggle_person_id = :kaggle_person_id,
                            bbref_slug = :bbref_slug,
                            nba_team_id = :nba_team_id,
                            full_name = :full_name,
                            first_name = :first_name,
                            last_name = :last_name,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE player_slug = :player_slug
                    """), player_data)
                else:
                    # Insert new
                    session.execute(text("""
                        INSERT INTO players (
                            player_slug, kaggle_person_id, bbref_slug, nba_team_id,
                            full_name, first_name, last_name
                        ) VALUES (
                            :player_slug, :kaggle_person_id, :bbref_slug, :nba_team_id,
                            :full_name, :first_name, :last_name
                        )
                    """), player_data)
                
                inserted_count += 1
            
            session.commit()
            
            if verbose:
                print(f"✓ Populated {inserted_count} players from roster mapping")
            
            return inserted_count
            
        finally:
            session.close()
    
    def enrich_from_kaggle(self, verbose: bool = True) -> int:
        """
        Enrich players table with data from Kaggle Players.csv.
        
        Updates:
        - Physical attributes (height, weight, birth date)
        - Draft information
        - Data availability and ranges
        
        Returns:
            Number of players enriched
        """
        # Load Kaggle data directly into memory
        try:
            kaggle_players_df = self.load_kaggle_data_in_memory('Players.csv')
            stats_df = self.load_kaggle_data_in_memory('PlayerStatistics.csv')
        except Exception as e:
            logger.warning(f"Failed to load Kaggle data: {e}")
            return 0
        
        session = self.SessionLocal()
        enriched_count = 0
        
        try:
            # Load Kaggle player data from memory
            kaggle_players = {}
            
            for _, row in kaggle_players_df.iterrows():
                person_id = str(row.get('personId', ''))
                if not person_id or person_id == 'nan':
                    continue
                
                kaggle_players[person_id] = {
                    'first_name': str(row.get('firstName', '')) if pd.notna(row.get('firstName')) else None,
                    'last_name': str(row.get('lastName', '')) if pd.notna(row.get('lastName')) else None,
                    'birth_date': str(row.get('birthDate', '')) if pd.notna(row.get('birthDate')) else None,
                    'school': str(row.get('school', '')) if pd.notna(row.get('school')) else None,
                    'country': str(row.get('country', '')) if pd.notna(row.get('country')) else None,
                    'height_inches': self._safe_int(row.get('heightInches')),
                    'weight_lbs': self._safe_int(row.get('bodyWeightLbs')),
                    'jersey': self._safe_int(row.get('jersey')),
                    'draft_year': self._safe_int(row.get('draftYear')),
                    'draft_round': self._safe_int(row.get('draftRound')),
                    'draft_number': self._safe_int(row.get('draftNumber')),
                }
            
            if verbose:
                print(f"Loaded {len(kaggle_players)} players from Kaggle")
            
            # Load statistics ranges from memory
            stats_ranges = {}
            
            for _, row in stats_df.iterrows():
                person_id = str(row.get('personId', ''))
                if not person_id or person_id == 'nan':
                    continue
                
                game_date = str(row.get('gameDate', ''))
                if not game_date or game_date == 'nan':
                    continue
                
                if person_id not in stats_ranges:
                    stats_ranges[person_id] = {
                        'start_date': game_date,
                        'end_date': game_date,
                        'game_count': 0
                    }
                
                stats = stats_ranges[person_id]
                stats['game_count'] += 1
                
                if game_date < stats['start_date']:
                    stats['start_date'] = game_date
                if game_date > stats['end_date']:
                    stats['end_date'] = game_date
            
            if verbose:
                print(f"Loaded statistics ranges for {len(stats_ranges)} players")
            
            # Update players in database
            for player_slug, mapping_info in self.roster_mapping.items():
                kaggle_id = mapping_info['kaggle_player_id']
                
                if kaggle_id not in kaggle_players:
                    if verbose:
                        print(f"  Warning: {player_slug} ({kaggle_id}) not found in Kaggle data")
                    continue
                
                kaggle_data = kaggle_players[kaggle_id]
                stats_data = stats_ranges.get(kaggle_id, {})
                
                # Update player
                session.execute(text("""
                    UPDATE players 
                    SET first_name = :first_name,
                        last_name = :last_name,
                        birth_date = :birth_date,
                        school = :school,
                        country = :country,
                        height_inches = :height_inches,
                        weight_lbs = :weight_lbs,
                        jersey = :jersey,
                        draft_year = :draft_year,
                        draft_round = :draft_round,
                        draft_number = :draft_number,
                        has_kaggle_data = 1,
                        kaggle_dataset = :kaggle_dataset,
                        kaggle_data_start_date = :kaggle_data_start_date,
                        kaggle_data_end_date = :kaggle_data_end_date,
                        kaggle_game_count = :kaggle_game_count,
                        kaggle_data_file = 'PlayerStatistics.csv',
                        updated_at = CURRENT_TIMESTAMP
                    WHERE player_slug = :player_slug
                """), {
                    **kaggle_data,
                    'kaggle_dataset': KAGGLE_DATASET,
                    'kaggle_data_start_date': stats_data.get('start_date'),
                    'kaggle_data_end_date': stats_data.get('end_date'),
                    'kaggle_game_count': stats_data.get('game_count', 0),
                    'player_slug': player_slug
                })
                
                enriched_count += 1
            
            session.commit()
            
            if verbose:
                print(f"✓ Enriched {enriched_count} players from Kaggle data")
            
            return enriched_count
            
        finally:
            session.close()
    
    def _safe_int(self, value) -> Optional[int]:
        """Safely convert value to int, returning None if invalid."""
        if pd.isna(value):
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            return None
    
    # ===== Query Methods =====
    
    def get_player_by_slug(self, player_slug: str) -> Optional[Dict]:
        """Get player by internal slug (PRIMARY KEY)."""
        session = self.SessionLocal()
        try:
            row = session.execute(
                text("SELECT * FROM players WHERE player_slug = :slug"),
                {'slug': player_slug}
            ).fetchone()
            
            if row:
                return dict(row._mapping)
            return None
        finally:
            session.close()
    
    def get_player_by_kaggle_id(self, kaggle_person_id: str) -> Optional[Dict]:
        """Get player by Kaggle person ID."""
        session = self.SessionLocal()
        try:
            row = session.execute(
                text("SELECT * FROM players WHERE kaggle_person_id = :kaggle_id"),
                {'kaggle_id': kaggle_person_id}
            ).fetchone()
            
            if row:
                return dict(row._mapping)
            return None
        finally:
            session.close()
    
    def get_player_by_bbref_slug(self, bbref_slug: str) -> Optional[Dict]:
        """Get player by Basketball-Reference slug."""
        session = self.SessionLocal()
        try:
            row = session.execute(
                text("SELECT * FROM players WHERE bbref_slug = :slug"),
                {'slug': bbref_slug}
            ).fetchone()
            
            if row:
                return dict(row._mapping)
            return None
        finally:
            session.close()
    
    def get_player_by_name(self, full_name: str) -> Optional[Dict]:
        """Get player by full name."""
        session = self.SessionLocal()
        try:
            row = session.execute(
                text("SELECT * FROM players WHERE full_name = :name"),
                {'name': full_name}
            ).fetchone()
            
            if row:
                return dict(row._mapping)
            return None
        finally:
            session.close()
    
    def search_players(self, query: str, limit: int = 20) -> List[Dict]:
        """Search players by name or team code."""
        session = self.SessionLocal()
        try:
            rows = session.execute(
                text("""
                    SELECT p.*, t.team_code 
                    FROM players p
                    LEFT JOIN nba_teams t ON p.nba_team_id = t.id
                    WHERE p.full_name LIKE :query OR t.team_code LIKE :query 
                    LIMIT :limit
                """),
                {'query': f'%{query}%', 'limit': limit}
            ).fetchall()
            
            return [dict(row._mapping) for row in rows]
        finally:
            session.close()
    
    def get_all_players(self) -> List[Dict]:
        """Get all players in the index."""
        session = self.SessionLocal()
        try:
            rows = session.execute(
                text("SELECT * FROM players ORDER BY full_name")
            ).fetchall()
            
            return [dict(row._mapping) for row in rows]
        finally:
            session.close()
    
    def get_players_by_team(self, team_code: str) -> List[Dict]:
        """Get all players from a specific team (by team code)."""
        session = self.SessionLocal()
        try:
            rows = session.execute(
                text("""
                    SELECT p.*, t.team_code 
                    FROM players p
                    JOIN nba_teams t ON p.nba_team_id = t.id
                    WHERE t.team_code = :team_code 
                    ORDER BY p.full_name
                """),
                {'team_code': team_code}
            ).fetchall()
            
            return [dict(row._mapping) for row in rows]
        finally:
            session.close()
    
    def get_data_availability_report(self) -> Dict:
        """Get report on data availability across all sources."""
        session = self.SessionLocal()
        try:
            result = session.execute(text("""
                SELECT 
                    COUNT(*) as total_players,
                    SUM(has_kaggle_data) as with_kaggle_data,
                    SUM(has_bbref_data) as with_bbref_data,
                    SUM(has_internal_data) as with_internal_data,
                    SUM(kaggle_game_count) as total_games
                FROM players
            """)).fetchone()
            
            return {
                'total_players': result[0] if result else 0,
                'with_kaggle_data': result[1] if result else 0,
                'with_bbref_data': result[2] if result else 0,
                'with_internal_data': result[3] if result else 0,
                'total_games': result[4] if result else 0,
            }
        finally:
            session.close()
    
    # ===== Data Loading Methods =====
    
    def load_player_games(
        self,
        player_slug: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load player's game logs from Kaggle data.
        
        Args:
            player_slug: Internal player slug
            start_date: Optional start date filter (YYYY-MM-DD)
            end_date: Optional end date filter (YYYY-MM-DD)
            
        Returns:
            DataFrame with player's game statistics
        """
        # Get Kaggle ID
        player = self.get_player_by_slug(player_slug)
        if not player:
            raise ValueError(f"Player '{player_slug}' not found")
        
        kaggle_id = player['kaggle_person_id']
        if not kaggle_id:
            raise ValueError(f"Player '{player_slug}' has no Kaggle ID")
        
        # Load from Kaggle
        return self._load_games_from_kaggle(kaggle_id, start_date, end_date)
    
    def _load_games_from_kaggle(
        self,
        kaggle_person_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Load game data from Kaggle PlayerStatistics.csv (in memory)."""
        # Load data directly into memory
        stats_df = self.load_kaggle_data_in_memory('PlayerStatistics.csv')
        
        # Filter by player ID (handle both string and float formats)
        # Convert kaggle_person_id to string and remove .0 if present
        person_id_str = str(kaggle_person_id).replace('.0', '')
        
        # Try both string and float formats
        filtered = stats_df[
            (stats_df['personId'].astype(str) == person_id_str) |
            (stats_df['personId'].astype(str) == f"{person_id_str}.0")
        ]
        
        if filtered.empty:
            return pd.DataFrame()
        
        # Apply date filters
        if start_date:
            filtered = filtered[filtered['gameDate'] >= start_date]
        if end_date:
            filtered = filtered[filtered['gameDate'] <= end_date]
        
        return filtered.reset_index(drop=True)
    
    def load_player_games_extended(
        self,
        player_slug: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Load player's extended game logs (advanced stats) from Kaggle."""
        # Get Kaggle ID
        player = self.get_player_by_slug(player_slug)
        if not player:
            raise ValueError(f"Player '{player_slug}' not found")
        
        kaggle_id = player['kaggle_person_id']
        if not kaggle_id:
            raise ValueError(f"Player '{player_slug}' has no Kaggle ID")
        
        # Load from Kaggle
        return self._load_games_extended_from_kaggle(kaggle_id, start_date, end_date)
    
    def _load_games_extended_from_kaggle(
        self,
        kaggle_person_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Load extended game data from Kaggle PlayerStatisticsExtended.csv (in memory)."""
        # Load data directly into memory
        try:
            stats_df = self.load_kaggle_data_in_memory('PlayerStatisticsExtended.csv')
        except Exception:
            # Extended file may not exist
            return pd.DataFrame()
        
        # Filter by player ID
        filtered = stats_df[stats_df['personId'].astype(str) == kaggle_person_id]
        
        if filtered.empty:
            return pd.DataFrame()
        
        # Apply date filters
        if start_date:
            filtered = filtered[filtered['gameDate'] >= start_date]
        if end_date:
            filtered = filtered[filtered['gameDate'] <= end_date]
        
        return filtered.reset_index(drop=True)


# Convenience functions
def initialize_central_index(verbose: bool = True) -> CentralPlayerIndex:
    """Initialize and populate the central player index."""
    index = CentralPlayerIndex()
    index.create_players_table()
    index.populate_from_roster_mapping(verbose=verbose)
    index.enrich_from_kaggle(verbose=verbose)
    return index


def get_central_index() -> CentralPlayerIndex:
    """Get existing central index or initialize if missing."""
    index = CentralPlayerIndex()
    
    # Check if table exists
    with index.engine.connect() as conn:
        result = conn.execute(text("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='players'
        """)).fetchone()
        
        if not result:
            print("Central player index not found. Initializing...")
            return initialize_central_index(verbose=True)
    
    return index


if __name__ == "__main__":
    # Initialize when run as script
    initialize_central_index(verbose=True)