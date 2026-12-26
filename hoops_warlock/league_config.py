"""League configuration loader.

League-specific settings — the test roster, scoring format, and the weekly
roster-move budget — live in a gitignored local YAML file (`league.local.yaml`)
so the public repo carries only generic code plus a committed schema template
(`league.example.yaml`). Personal roster data never enters version control.

Source of truth
---------------
The scoring *engine* stays authoritative for what the harness supports:
`league_scoring.CATEGORIES` / `LOWER_IS_BETTER` define the category set and the
inverted category, and `roster.py` defines the slot structure. Config *declares*
the league; :func:`load` drift-guards that declaration against the engine so a
mis-typed league fails fast instead of silently diverging from what gets
computed. (The engine's `GameCategories` dataclass bakes in the 10-category
model, so a league with a different category set is not supported by the engine
— the guard surfaces that rather than letting it slip through.)

Resolution order for :func:`load`:
    explicit `path` arg  >  $LEAGUE_CONFIG  >  league.local.yaml  >  league.example.yaml
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hoops_warlock import league_scoring, roster

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL = _REPO_ROOT / "league.local.yaml"
_EXAMPLE = _REPO_ROOT / "league.example.yaml"

# Standard 10-category head-to-head defaults (mirror the engine; see module docstring).
_DEFAULT_CATEGORIES = tuple(league_scoring.CATEGORIES)
_DEFAULT_INVERTED = frozenset(league_scoring.LOWER_IS_BETTER)
_DEFAULT_RATE_CATEGORIES = frozenset({"fg_pct", "ft_pct"})
_DEFAULT_WEEK_POINTS = {"win": 2, "tie": 1, "loss": 0}


@dataclass(frozen=True)
class Player:
    """One rostered player. `group` is starter | bench | il."""

    slug: str
    name: str
    positions: frozenset[str]
    team: str
    group: str


@dataclass(frozen=True)
class ScoringFormat:
    """How the league scores a week."""

    format: str                              # e.g. "head_to_head"
    categories: tuple[str, ...]              # the 10 scored categories
    inverted: frozenset[str]                 # lower-is-better (tov)
    rate_categories: frozenset[str]          # team Σmakes/Σattempts (fg_pct, ft_pct)
    week_points: dict[str, int]              # {win, tie, loss} standings points


@dataclass(frozen=True)
class RosterStructure:
    """Slot layout. Starter slot *names* are declarative; the engine's
    `roster.STARTER_SLOTS` (with position-eligibility sets) is authoritative."""

    starter_slots: tuple[str, ...]
    bench_slots: int
    il_slots: int


@dataclass(frozen=True)
class LeagueConfig:
    scoring: ScoringFormat
    moves_per_week: int
    structure: RosterStructure
    players: tuple[Player, ...]
    source: Path

    @property
    def active_players(self) -> tuple[Player, ...]:
        """Rostered players eligible to start (everyone not on IL)."""
        return tuple(p for p in self.players if p.group != "il")

    @property
    def starters(self) -> tuple[Player, ...]:
        return tuple(p for p in self.players if p.group == "starter")

    @property
    def bench(self) -> tuple[Player, ...]:
        return tuple(p for p in self.players if p.group == "bench")

    @property
    def il(self) -> tuple[Player, ...]:
        return tuple(p for p in self.players if p.group == "il")


def _resolve_path(path: str | os.PathLike | None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get("LEAGUE_CONFIG")
    if env:
        return Path(env)
    return _LOCAL if _LOCAL.exists() else _EXAMPLE


def load(path: str | os.PathLike | None = None, *, validate: bool = True) -> LeagueConfig:
    """Load league config from YAML, drift-guarded against the engine.

    Raises FileNotFoundError if no config exists (copy league.example.yaml to
    league.local.yaml), and ValueError if `validate` and the declared league
    diverges from what the engine supports.
    """
    src = _resolve_path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"league config not found: {src} — copy league.example.yaml to league.local.yaml"
        )
    raw: dict[str, Any] = yaml.safe_load(src.read_text()) or {}

    lg = raw.get("league") or {}
    scoring = ScoringFormat(
        format=lg.get("format", "head_to_head"),
        categories=tuple(lg.get("categories") or _DEFAULT_CATEGORIES),
        inverted=frozenset(lg.get("inverted") or _DEFAULT_INVERTED),
        rate_categories=frozenset(lg.get("rate_categories") or _DEFAULT_RATE_CATEGORIES),
        week_points=dict(lg.get("week_points") or _DEFAULT_WEEK_POINTS),
    )
    moves_per_week = int(lg.get("moves_per_week", 0))

    rs = raw.get("roster") or {}
    structure = RosterStructure(
        starter_slots=tuple(rs.get("starter_slots") or ()),
        bench_slots=int(rs.get("bench_slots", 0)),
        il_slots=int(rs.get("il_slots", 0)),
    )
    players = tuple(
        Player(
            slug=p["slug"],
            name=p.get("name") or p["slug"],
            positions=frozenset(p.get("positions") or ()),
            team=p.get("team", ""),
            group=p.get("group", "bench"),
        )
        for p in (rs.get("players") or [])
    )

    cfg = LeagueConfig(
        scoring=scoring,
        moves_per_week=moves_per_week,
        structure=structure,
        players=players,
        source=src,
    )
    if validate:
        _validate_against_engine(cfg)
    return cfg


def _validate_against_engine(cfg: LeagueConfig) -> None:
    """Fail fast if the declared league diverges from what the engine supports."""
    if set(cfg.scoring.categories) != set(league_scoring.CATEGORIES):
        raise ValueError(
            "config categories "
            f"{sorted(cfg.scoring.categories)} != engine {sorted(league_scoring.CATEGORIES)}; "
            "the engine only supports the standard 10-category model"
        )
    if cfg.scoring.inverted != league_scoring.LOWER_IS_BETTER:
        raise ValueError(
            f"config inverted {sorted(cfg.scoring.inverted)} != engine "
            f"{sorted(league_scoring.LOWER_IS_BETTER)}"
        )
    if len(cfg.structure.starter_slots) != roster.N_STARTERS:
        raise ValueError(
            f"config starter_slots={len(cfg.structure.starter_slots)} != roster.N_STARTERS="
            f"{roster.N_STARTERS}"
        )
    if cfg.structure.bench_slots != roster.N_BENCH:
        raise ValueError(
            f"config bench_slots={cfg.structure.bench_slots} != roster.N_BENCH={roster.N_BENCH}"
        )
    if cfg.structure.il_slots != len(roster.IL_SLOTS):
        raise ValueError(
            f"config il_slots={cfg.structure.il_slots} != engine IL slots={len(roster.IL_SLOTS)}"
        )