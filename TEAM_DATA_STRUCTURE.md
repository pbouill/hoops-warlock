# Team Data Structure Clarification

## Two Types of Teams in the System

### 1. NBA Teams (Real Basketball Teams)
- **Table**: `nba_teams`
- **Purpose**: Real NBA teams for schedule and game data
- **Fields**: team_code, team_name, city, conference, division
- **Used for**: 
  - Team schedules
  - Game predictions
  - Player context (teammates, opponents)
  - Matchup predictions

### 2. Fantasy Teams (Yahoo Fantasy Teams)
- **Table**: `teams` (existing)
- **Purpose**: Yahoo Fantasy teams in the user's league
- **Fields**: team_key, name, url, team_logos, waiver_priority, etc.
- **Used for**:
  - League management
  - Roster management
  - Trade/waiver decisions
  - League standings

## Current Implementation

### NBA Teams (`nba_teams`)
```python
class NBATeam(Base):
    __tablename__ = 'nba_teams'
    
    id = Column(Integer, primary_key=True, index=True)
    team_code = Column(String(10), unique=True, index=True, nullable=False)
    team_name = Column(String(100), nullable=False)
    city = Column(String(100))
    conference = Column(String(10))
    division = Column(String(50))
```

### NBA Games (`nba_games`)
```python
class NBAGame(Base):
    __tablename__ = 'nba_games'
    
    id = Column(Integer, primary_key=True, index=True)
    season = Column(Integer, nullable=False)
    game_date = Column(String(10), nullable=False, index=True)
    
    # Foreign keys to NBA teams table
    home_team_id = Column(Integer, ForeignKey('nba_teams.id'), nullable=False)
    away_team_id = Column(Integer, ForeignKey('nba_teams.id'), nullable=False)
```

### Fantasy Teams (`teams`)
```python
# Existing table from hoops-warlock app
class Team(Base):
    __tablename__ = 'teams'
    
    team_key = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    url = Column(String, nullable=False)
    team_logos = Column(JSON, nullable=False)
    waiver_priority = Column(Integer, nullable=False)
    # ... other fantasy team fields
```

## Usage Patterns

### For Player Predictions
- Use `nba_teams` and `nba_games` for schedule and context
- Use `team_mapping.json` for player-to-team mapping
- Use `player_game_stats` for player performance data

### For League Management
- Use `teams` table for fantasy team data
- Use `leagues` table for league information
- Use `users` table for user authentication

### For Matchup Predictions
- Use `nba_teams` and `nba_games` for team schedules
- Use `generic_matchup_predictor.py` for predictions
- Use `league_matchup_predictor.py` for league-specific predictions

## Data Flow

1. **Player Game Data** → `player_game_stats` table
2. **Team Schedules** → `nba_teams` and `nba_games` tables
3. **Fantasy League Data** → `teams`, `leagues`, `users` tables
4. **Predictions** → Use NBA team data for context, fantasy team data for league management

## Benefits of Separation

1. **Clear separation of concerns** — NBA teams vs fantasy teams
2. **No conflicts** — Different schemas for different purposes
3. **Flexible usage** — Can use either system independently
4. **Proper relationships** — Foreign keys work correctly within each domain

## Migration Path

1. **NBA Team Data** — Built from player game data
2. **Fantasy Team Data** — From Yahoo API integration
3. **Player-Team Mapping** — `team_mapping.json` for player-to-NBA-team mapping
4. **League Integration** — Connect fantasy teams to NBA team data for predictions