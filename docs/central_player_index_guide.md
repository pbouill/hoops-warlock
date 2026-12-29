# Central Player Index - Dual Primary Key System

## Overview

The **Central Player Index** is a unified system that correlates three identifier systems for NBA players:

1. **player_slug** (PRIMARY KEY) - Internal identifier used by hoops-warlock
2. **kaggle_person_id** - Kaggle dataset identifier
3. **bbref_slug** - Basketball-Reference slug

This system serves as the **central index** for all data sources, enabling:
- Lookup by any identifier
- Data correlation across sources
- On-demand loading from whichever source has the data
- Consistent player identification across the entire system

## Quick Start

```python
from hoops_warlock.central_player_index import CentralPlayerIndex

# Initialize the central index
index = CentralPlayerIndex()

# Look up a player by internal slug
player = index.get_player_by_slug('reavesau01')
print(f"Player: {player['full_name']}")
print(f"Kaggle ID: {player['kaggle_person_id']}")
print(f"BBRef slug: {player['bbref_slug']}")

# Look up by Kaggle person ID
player = index.get_player_by_kaggle_id('1630559')
print(f"Player: {player['full_name']}")

# Load game data on-demand
games_df = index.load_player_games('reavesau01')
print(f"Loaded {len(games_df)} games")
print(f"Average points: {games_df['points'].mean():.1f}")
```

## Database Schema

The `players` table has the following structure:

```sql
CREATE TABLE players (
    -- Primary identifiers
    player_slug TEXT PRIMARY KEY,          -- Internal identifier (e.g., 'reavesau01')
    kaggle_person_id TEXT UNIQUE,           -- Kaggle ID (e.g., '1630559')
    bbref_slug TEXT UNIQUE,                 -- Basketball-Reference slug
    
    -- Player information
    full_name TEXT NOT NULL,
    first_name TEXT,
    last_name TEXT,
    team TEXT,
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
```

## Initialization

### Initialize from Scratch

```python
from hoops_warlock.central_player_index import initialize_central_index

# Create table, populate from roster mapping, and enrich from Kaggle
index = initialize_central_index(verbose=True)
```

This will:
1. Create the `players` table with dual primary key schema
2. Populate 14 roster players from `roster_player_mapping.json`
3. Enrich with metadata from Kaggle `Players.csv`
4. Add data availability tracking from `PlayerStatistics.csv`

### Get Existing Index

```python
from hoops_warlock.central_player_index import get_central_index

# Get existing index or initialize if missing
index = get_central_index()
```

## API Reference

### Lookup Methods

#### `get_player_by_slug(player_slug: str) -> Optional[Dict]`
Look up player by internal slug (PRIMARY KEY).

```python
player = index.get_player_by_slug('tatumj01')
if player:
    print(f"Player: {player['full_name']}")
    print(f"Team: {player['team']}")
    print(f"Kaggle ID: {player['kaggle_person_id']}")
```

#### `get_player_by_kaggle_id(kaggle_person_id: str) -> Optional[Dict]`
Look up player by Kaggle person ID.

```python
player = index.get_player_by_kaggle_id('1628369')
if player:
    print(f"Player: {player['full_name']}")
    print(f"Internal slug: {player['player_slug']}")
```

#### `get_player_by_bbref_slug(bbref_slug: str) -> Optional[Dict]`
Look up player by Basketball-Reference slug.

```python
player = index.get_player_by_bbref_slug('tatumj01')
if player:
    print(f"Player: {player['full_name']}")
```

#### `get_player_by_name(full_name: str) -> Optional[Dict]`
Look up player by full name.

```python
player = index.get_player_by_name('Jayson Tatum')
if player:
    print(f"Player slug: {player['player_slug']}")
```

#### `search_players(query: str, limit: int = 20) -> List[Dict]`
Search players by name or team.

```python
results = index.search_players('Tatum')
for player in results:
    print(f"{player['full_name']} ({player['team']})")
```

#### `get_all_players() -> List[Dict]`
Get all players in the index.

```python
all_players = index.get_all_players()
print(f"Total players: {len(all_players)}")
```

#### `get_players_by_team(team: str) -> List[Dict]`
Get all players from a specific team.

```python
celtics = index.get_players_by_team('BOS')
for player in celtics:
    print(f"{player['full_name']}")
```

### Data Loading Methods

#### `load_player_games(player_slug: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame`
Load player's game logs from Kaggle data.

```python
# Load all games
games_df = index.load_player_games('tatumj01')

# Load games in a date range
games_df = index.load_player_games(
    'tatumj01',
    start_date='2024-01-01',
    end_date='2024-12-31'
)

print(f"Loaded {len(games_df)} games")
print(f"Average points: {games_df['points'].mean():.1f}")
```

#### `load_player_games_extended(player_slug: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame`
Load player's extended game logs (advanced stats) from Kaggle.

```python
# Load advanced statistics
extended_df = index.load_player_games_extended('tatumj01')
print(f"Advanced stats columns: {extended_df.columns.tolist()}")
```

### Reporting Methods

#### `get_data_availability_report() -> Dict`
Get report on data availability across all sources.

```python
report = index.get_data_availability_report()
print(f"Total players: {report['total_players']}")
print(f"With Kaggle data: {report['with_kaggle_data']}")
print(f"With BBRef data: {report['with_bbref_data']}")
print(f"Total games: {report['total_games']}")
```

## Roster Player Mapping

The system uses a JSON mapping file to correlate roster slugs with Kaggle person IDs:

**Location:** `hoops_warlock/roster_player_mapping.json`

```json
{
  "reavesau01": {
    "kaggle_player_id": "1630559",
    "full_name": "Austin Reaves",
    "team": "LAL"
  },
  "brownj01": {
    "kaggle_player_id": "1627759",
    "full_name": "Jaylen Brown",
    "team": "BOS"
  }
}
```

### Current Roster (14 Players)

| Internal Slug | Kaggle ID | Player Name | Team |
|---------------|-----------|-------------|------|
| reavesau01 | 1630559 | Austin Reaves | LAL |
| brownj01 | 1627759 | Jaylen Brown | BOS |
| barrettR01 | 1629628 | RJ Barrett | TOR |
| barnes01 | 1630567 | Scottie Barnes | TOR |
| ingrambr01 | 1627742 | Brandon Ingram | NOP |
| butlerji01 | 202710 | Jimmy Butler III | MIA |
| sabonis01 | 1627734 | Domantas Sabonis | SAC |
| banchero01 | 1631094 | Paolo Banchero | ORL |
| morantja01 | 1629630 | Ja Morant | MEM |
| vanvlefr01 | 1627832 | Fred VanVleet | HOU |
| gordoa01 | 203932 | Aaron Gordon | DEN |
| deroznde01 | 201942 | DeMar DeRozan | SAC |
| wilzi01 | 1629627 | Zion Williamson | NOP |
| tatumj01 | 1628369 | Jayson Tatum | BOS |

## Data Availability

The system tracks data availability across three sources:

- **has_kaggle_data**: Whether Kaggle dataset has data for this player
- **has_bbref_data**: Whether Basketball-Reference has data for this player
- **has_internal_data**: Whether internal system has data for this player

Current status:
- ✅ All 14 roster players have Kaggle data
- ✅ All 14 roster players have internal data
- ⚠️ BBRef data not yet integrated (future enhancement)

## Common Use Cases

### 1. Player Lookup and Correlation

```python
index = CentralPlayerIndex()

# Look up by any identifier - all return the same player
player1 = index.get_player_by_slug('tatumj01')
player2 = index.get_player_by_kaggle_id('1628369')
player3 = index.get_player_by_bbref_slug('tatumj01')

# Verify correlation
assert player1['player_slug'] == player2['player_slug'] == player3['player_slug']
print("All identifiers correlate correctly!")
```

### 2. Load Player Statistics

```python
index = CentralPlayerIndex()

# Load Jayson Tatum's career stats
games_df = index.load_player_games('tatumj01')

print(f"Career games: {len(games_df)}")
print(f"PPG: {games_df['points'].mean():.1f}")
print(f"RPG: {games_df['reboundsTotal'].mean():.1f}")
print(f"APG: {games_df['assists'].mean():.1f}")
```

### 3. Season Analysis

```python
index = CentralPlayerIndex()

# Load specific season
games_df = index.load_player_games(
    'banchero01',
    start_date='2024-10-01',
    end_date='2025-06-30'
)

print(f"2024-25 season: {len(games_df)} games")
print(f"Season PPG: {games_df['points'].mean():.1f}")

# Find best game
best_game = games_df.loc[games_df['points'].idxmax()]
print(f"Best game: {best_game['points']} points on {best_game['gameDate']}")
```

### 4. Player Comparison

```python
index = CentralPlayerIndex()

players = ['tatumj01', 'brownj01', 'morantja01']

for slug in players:
    player = index.get_player_by_slug(slug)
    games_df = index.load_player_games(slug)
    
    print(f"{player['full_name']}:")
    print(f"  Games: {len(games_df)}")
    print(f"  PPG: {games_df['points'].mean():.1f}")
    print(f"  RPG: {games_df['reboundsTotal'].mean():.1f}")
    print(f"  APG: {games_df['assists'].mean():.1f}")
```

### 5. Team Roster Analysis

```python
index = CentralPlayerIndex()

# Get all Celtics players
celtics = index.get_players_by_team('BOS')

print("Boston Celtics Roster:")
for player in celtics:
    print(f"  {player['full_name']} ({player['player_slug']})")
    
    # Load their stats
    games_df = index.load_player_games(player['player_slug'])
    if not games_df.empty:
        print(f"    {len(games_df)} games, {games_df['points'].mean():.1f} PPG")
```

## Performance Characteristics

- **Lookup speed**: O(1) for slug lookups (PRIMARY KEY), O(log n) for other indexed fields
- **Data loading**: 1-3 seconds per player (depends on career length)
- **Memory usage**: Only loads requested player data, not full dataset
- **Database size**: ~10 KB for 14 players (metadata only)

## File Locations

- **Central index module**: `hoops_warlock/central_player_index.py`
- **Roster mapping**: `hoops_warlock/roster_player_mapping.json`
- **Database**: `app.db` (SQLite)
- **Kaggle data**: `data/kaggle/`
  - `Players.csv`: Player metadata (6,820 players)
  - `PlayerStatistics.csv`: Basic game statistics (5,828 players with data)
  - `PlayerStatisticsExtended.csv`: Advanced statistics

## Testing

Run the comprehensive test suite:

```bash
python test_central_player_index.py
```

Tests cover:
1. Table creation with dual primary key schema
2. Population from roster mapping
3. Enrichment from Kaggle data
4. Lookup by all three identifiers
5. Data availability tracking
6. On-demand data loading
7. Full coverage verification (all 14 players)
8. Identifier correlation

## Migration from Old System

If you have code using the old `NBAPlayerIndex`:

**Old:**
```python
from hoops_warlock.nba_player_index import NBAPlayerIndex
index = NBAPlayerIndex()
player = index.get_player_by_slug('reavesau01')
```

**New:**
```python
from hoops_warlock.central_player_index import CentralPlayerIndex
index = CentralPlayerIndex()
player = index.get_player_by_slug('reavesau01')
```

The API is largely compatible, but the new system provides:
- Dual primary key support (lookup by Kaggle ID or BBRef slug)
- Better data availability tracking
- Cleaner separation of concerns
- More comprehensive metadata

## Adding New Players

To add new players to the roster:

1. Edit `hoops_warlock/roster_player_mapping.json`:
```json
{
  "newplayer01": {
    "kaggle_player_id": "1234567",
    "full_name": "New Player",
    "team": "TEAM"
  }
}
```

2. Re-initialize the index:
```python
index = CentralPlayerIndex()
index.populate_from_roster_mapping(verbose=True)
index.enrich_from_kaggle(verbose=True)
```

## Future Enhancements

- [ ] Basketball-Reference data integration
- [ ] Automatic player slug generation from names
- [ ] Conflict resolution for duplicate players
- [ ] Data synchronization from multiple sources
- [ ] Caching layer for frequently accessed players
- [ ] Bulk operations for team-wide analysis

## Troubleshooting

### Player Not Found

```python
player = index.get_player_by_slug('unknown01')
if player is None:
    print("Player not found")
    print(f"Available players: {[p['player_slug'] for p in index.get_all_players()]}")
```

### No Game Data

```python
games_df = index.load_player_games('someplayer01')
if games_df.empty:
    print("No game data found")
    player = index.get_player_by_slug('someplayer01')
    print(f"Has Kaggle data: {player['has_kaggle_data']}")
    print(f"Game count: {player['kaggle_game_count']}")
```

### Database Not Initialized

```python
from hoops_warlock.central_player_index import initialize_central_index

# Initialize from scratch
index = initialize_central_index(verbose=True)
```

## Examples

See `test_central_player_index.py` for practical usage examples.

## Support

For issues or questions:
1. Check the test suite: `test_central_player_index.py`
2. Review the implementation: `hoops_warlock/central_player_index.py`
3. Check the roster mapping: `hoops_warlock/roster_player_mapping.json`