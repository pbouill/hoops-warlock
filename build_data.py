#!/usr/bin/env python3
"""
Build script for hoops-warlock derived data.

Canonical sources:
  - app.db (SQLite): games, injuries, teams, players
  - data/players_parquet/: per-player game logs (parquet format)

Derived outputs:
  - data/players_parquet_clean/: cleaned player data
  - precomputed_aggregates/: training cache (team_aggregates.pkl, player_recent.pkl)

Writes a manifest with content hash for provenance tracking.
"""

import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

# Paths
REPO_ROOT = Path(__file__).parent
APP_DB = REPO_ROOT / "app.db"
PARQUET_DIR = REPO_ROOT / "data" / "players_parquet"
PARQUET_CLEAN_DIR = REPO_ROOT / "data" / "players_parquet_clean"
AGGREGATES_DIR = REPO_ROOT / "precomputed_aggregates"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_directory_hash(dirpath: Path) -> str:
    """Compute a combined hash of all files in a directory."""
    if not dirpath.exists():
        return "missing"
    
    files = sorted(dirpath.glob("*"))
    combined = hashlib.sha256()
    for f in files:
        if f.is_file():
            combined.update(f.name.encode())
            combined.update(compute_file_hash(f).encode())
    return combined.hexdigest()[:16]


def build_clean_parquet() -> Dict:
    """
    Clean player parquet files.
    
    Reads from data/players_parquet/, applies cleaning logic,
    writes to data/players_parquet_clean/.
    """
    print("Building clean parquet dataset...")
    
    PARQUET_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    
    # Read all player files
    player_files = sorted(PARQUET_DIR.glob("*.parquet"))
    print(f"  Found {len(player_files)} player files")
    
    cleaned_count = 0
    for player_file in player_files:
        try:
            df = pd.read_parquet(player_file)
            
            # Cleaning logic: drop rows with missing critical fields
            # Use gameId (lowercase) instead of GAME_ID
            if "gameId" in df.columns:
                df_clean = df.dropna(subset=["gameId"])
            else:
                df_clean = df
            
            if len(df_clean) > 0:
                output_path = PARQUET_CLEAN_DIR / player_file.name
                df_clean.to_parquet(output_path, index=False)
                cleaned_count += 1
                
        except Exception as e:
            print(f"  Warning: failed to process {player_file.name}: {e}")
    
    print(f"  Cleaned {cleaned_count} player files")
    
    return {
        "source": str(PARQUET_DIR),
        "output": str(PARQUET_CLEAN_DIR),
        "file_count": cleaned_count,
        "hash": compute_directory_hash(PARQUET_CLEAN_DIR),
    }


def build_precomputed_aggregates() -> Dict:
    """
    Build precomputed aggregates for training.
    
    Reads from app.db and data/players_parquet_clean/,
    writes to precomputed_aggregates/.
    """
    print("Building precomputed aggregates...")
    
    AGGREGATES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load games from app.db
    import sqlite3
    conn = sqlite3.connect(APP_DB)
    games_df = pd.read_sql_query("SELECT * FROM nba_games", conn)
    conn.close()
    
    print(f"  Loaded {len(games_df)} games from app.db")
    
    # Build team aggregates (placeholder logic)
    team_aggregates = {
        "games": games_df,
        "generated_at": datetime.utcnow().isoformat(),
    }
    
    # Build player recent stats (placeholder logic)
    player_recent = {
        "games": games_df.head(1000),  # Sample for now
        "generated_at": datetime.utcnow().isoformat(),
    }
    
    # Save aggregates
    with open(AGGREGATES_DIR / "team_aggregates.pkl", "wb") as f:
        pickle.dump(team_aggregates, f)
    
    with open(AGGREGATES_DIR / "player_recent.pkl", "wb") as f:
        pickle.dump(player_recent, f)
    
    print(f"  Saved team_aggregates.pkl and player_recent.pkl")
    
    return {
        "source": str(APP_DB),
        "output": str(AGGREGATES_DIR),
        "file_count": 2,
        "hash": compute_directory_hash(AGGREGATES_DIR),
    }


def build_manifest() -> Dict:
    """Build a manifest with content hashes and metadata."""
    print("Building manifest...")
    
    manifest = {
        "build_timestamp": datetime.utcnow().isoformat() + "Z",
        "sources": {
            "app_db": {
                "path": str(APP_DB),
                "hash": compute_file_hash(APP_DB) if APP_DB.exists() else "missing",
            },
            "players_parquet": {
                "path": str(PARQUET_DIR),
                "hash": compute_directory_hash(PARQUET_DIR),
            },
        },
        "derived": {
            "players_parquet_clean": build_clean_parquet(),
            "precomputed_aggregates": build_precomputed_aggregates(),
        },
    }
    
    # Compute overall manifest hash
    manifest["manifest_hash"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()[:16]
    
    return manifest


def main():
    print("=== hoops-warlock data build ===\n")
    
    manifest = build_manifest()
    
    # Write manifest
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\n=== Build complete ===")
    print(f"Manifest written to: {MANIFEST_PATH}")
    print(f"Manifest hash: {manifest['manifest_hash']}")
    print(f"\nDerived data is ready for model training.")


if __name__ == "__main__":
    main()