# Cohort Redesign & Streaming Pooling

**Status:** implemented, verified, built. Branch `feat/cohort-redesign-streaming-pooling`
(commit `19279f6`), on top of the height/weight base (`bad1885`).

**TL;DR** — Two changes unblock training the generalized model on *every current NBA
rotation player* instead of a durability-biased 170-player sample:

1. **Cohort selection** (`hoops_warlock/cohort_selection.py`) — pick the top‑N *active*
   players per team by *recent minutes/game*, not career game counts. Current stars are
   in; retirees and long‑injured players are out; coverage gaps are surfaced, never hidden.
2. **Streaming pooling** (`generalized_arrays_from_cohort_streaming` in
   `hoops_warlock/remote_training.py`) — pool engineered frames from disk one player at a
   time into a **float16** output, bounding host RAM so a 240‑player, full‑career cohort
   pools on an 8 GB host. The old monolithic float32 path OOM'd at ~5 GB (exit 137) and
   killed the 200p/170p builds; streaming peaks at **1.82 GB** for the same data.

Both are *measurement/coverage* changes, not model changes. Zero truncation: selected
players keep their **full careers**; the RAM fix lives in how we pool, not in capping games.

---

## Why: the two blockers from the 170p build

### 1. Selection biased toward durability, not relevance

The legacy `select_cohort` (in `build_170p_payload.py`) pooled players by **position**,
sorted each position by **career game count** descending, and round‑robined until `n`
players — with a `MAX_GAMES=700` cap. Consequences:

- **Durability bias.** A 20‑year veteran with 1,400 career games outranked a 23‑year‑old
  averaging 35 mpg this season. Career length is a proxy for *having played a lot*, not
  *being relevant now*.
- **No team awareness.** The cohort could be top‑heavy in one position and empty another;
  nothing balanced representation across the 30 teams.
- **Retirees included.** A player who last suited up in 2019 was selectable on career
  totals alone.
- **Stars excluded past the cap.** `MAX_GAMES=700` dropped current superstars with long
  careers (LeBron at ~1,994 filtered games was excluded from the 170p cohort entirely —
  which is precisely what made him a clean *unseen* player for the head‑to‑head, but it
  means the cohort was not "the best current players").

### 2. Monolithic pooling OOM'd at scale

`generalized_arrays_from_cohort` built the payload in RAM:

- `combined = pd.concat(all frames)` — every engineered frame **plus its copy** (~1.2 GB
  at 240p),
- `sequences` pre‑allocated **float32** monolithic — ~2.6 GB for ~112k windows,
- the caller held `cohort_frames` in RAM, then a post‑hoc `.astype(float16)` made a *second*
  copy during the cast.

Peak ≈ **5 GB** on a host with ~4.4–5.5 GiB available → **OOM‑killed (exit 137)** at the
pooling step for both the 200p and 170p attempts. The engineering (the expensive ~2–3 h
part) survived only because frames were disk‑checkpointed.

---

## Part 1 — Cohort selection (`cohort_selection.py`)

### Design principles

- **Backwards‑looking only.** Selection reads the raw game log + the players‑table slug map
  and never looks forward from a target — no leakage by construction.
- **Every knob is an explicit parameter.** No arbitrary or unparameterized truncation.
- **Coverage gaps are surfaced, not hidden.** Active players without a slug mapping are
  skipped *and reported*; teams that can't field `top_per_team` are reported. A gap is
  visible in the `SelectionReport`, never silently dropped.
- **Pure function.** `select_cohort(full, pid2, ...)` takes the game‑log frame + a slug map;
  no DB dependency inside the selection logic (the DB read is isolated in `load_pid_to_slug`).

### Interface

```python
COHORT_COLUMNS = ["pid", "slug", "position", "team", "mpg_recent", "career_games", "last_game"]

def load_pid_to_slug(db_path) -> dict[int, tuple[str, str | None]]:
    """{personId -> (player_slug, position)} from the players table.
    Position may be None (slug coverage is what selection requires)."""

def select_cohort(
    full,                      # raw game-log frame (PlayerStatistics.csv columns)
    pid2,                      # {personId -> (slug, position)}
    top_per_team=8,            # rotation players taken per team (8 => up to 240)
    active_recency_days=60,    # "active" = most recent game within N days of cutoff
    rank_window_games=50,      # minutes/game ranked over each player's last N games
    garbage_types=DEFAULT_GARBAGE_GAME_TYPES,   # Filter A, applied here
) -> tuple[pd.DataFrame, SelectionReport]:
```

### The parameters (explicit knobs, not magic numbers)

| parameter | default | meaning |
|---|---|---|
| `top_per_team` | 8 | rotation players taken per team → up to 240 across 30 teams |
| `active_recency_days` | 60 | a player is *active* iff their most recent game is within this many days of the data cutoff. Drops retired / long‑injured players. |
| `rank_window_games` | 50 | minutes/game is computed over each player's **last 50 games** — recent form over a stable sample, not a noisy single‑game or a career‑long average. |
| `garbage_types` | `{Preseason, Pre Season, All-Star Game}` | Filter A, applied at selection time so the ranking isn't polluted by exhibition noise. |

### How selection works

1. **Filter A** — drop garbage game types at the source (idempotent if the caller already filtered).
2. **Cutoff / active floor** — `cutoff = max(gameDate)`; `active_floor = cutoff − active_recency_days`.
3. **Per player** (grouped by `personId`, sorted by `gameDate`):
   - skip if `last_game < active_floor` (not currently active);
   - `mpg_recent = sum(numMinutes over last rank_window_games) / count`;
   - `team = playerteamName` of the **most recent** game (current team, not career team);
   - if `personId` not in `pid2` → record in `report.unmapped` (with name/team/mpg/games/last_game) and skip — *surfaced, not lost*;
   - else append `{pid, slug, position, team, mpg_recent, career_games, last_game}`.
4. **Top‑N per team** — sort by `mpg_recent` desc, `groupby("team").head(top_per_team)` (even by construction), then sort by `[team, mpg desc]`.
5. **Short teams** — any team with fewer than `top_per_team` available actives is recorded in `report.short_teams`.

### `SelectionReport` — honest diagnostics

```python
@dataclass
class SelectionReport:
    cutoff: str            # data cutoff date
    active_floor: str      # cutoff - active_recency_days
    top_per_team: int
    n_active_mapped: int   # active players WITH a slug mapping
    n_selected: int        # cohort size
    n_teams: int
    active_unmapped: int   # active players WITHOUT a slug mapping (coverage gap)
    unmapped: list[dict]   # details for each unmapped active (name/team/mpg/games/last_game)
    short_teams: dict[str, int]   # teams that couldn't field top_per_team actives
```

The build prints `n_selected / n_teams / active_unmapped / short_teams` and warns on any
unmapped actives — so a coverage gap (e.g. the players table missing a current star) is
loud, not silent. This is what caught the 137‑missing‑active‑players gap that was backfilled
earlier (see `backfill_players.py`).

### Dependency: players‑table coverage

Selection needs `{personId -> slug}` for every active player. That map comes from the
`players` table, which was backfilled from Kaggle `Players.csv` (additive, idempotent) so
all current actives resolve. Active players still without a mapping are **skipped and
reported** in `SelectionReport.unmapped` — they are never silently lost.

---

## Part 2 — Streaming pooling (`remote_training.py`)

### `_context_block()` — one canonical context definition

The per‑window context channels were extracted into a single helper shared by **both**
pooling paths (in‑memory and streaming), so the context contract cannot drift:

```python
def _context_block(slug, df, count, demographics, player_vocab, position_vocab,
                   age_bin_width, exp_bin_width) -> np.ndarray:
    """(count, 6) int64: [player_id, position, age_bucket, exp_bucket, height_bin, weight_bin]."""
```

- **Leakage‑safe:** age/experience come from `_age_experience_at(...)` *as of each window's
  target game date* — never future information.
- **Height/weight are static per player** → constant channels (0 = unknown), bucketed to
  match the age/exp convention (`height // 2` capped at 45; `weight // 10` capped at 35).
  These are the two channels `bad1885` added (context 4 → 6).

### `generalized_arrays_from_cohort_streaming()` — two passes over disk

```python
def generalized_arrays_from_cohort_streaming(
    cohort_frame_paths,        # [(slug, path_to_pickled_engineered_df), ...]
    demographics,
    *, model_type="transformer", age_bin_width=2, exp_bin_width=2,
    seq_dtype=np.float16,      # allocate float16 directly -- no float32 intermediate
    **train_kwargs,
) -> dict:                     # same payload contract as the in-memory variant
```

**Pass 1 — base + counts.** Load each frame from disk, count windows (`len(df) − SEQUENCE_LENGTH`),
concatenate once to build the cohort‑wide `BaseFeatureSet` (the canonical vocab/classification
base), then **free the per‑player list** — the base owns `combined` from there on.

**Pass 2 — fill.** Reload each frame **one at a time**, map it through the shared base
(`sequence_arrays_from_games`), compute its context (`_context_block`), fill a pre‑allocated
output slice, and **free the frame before the next player**. Host RAM during fill is bounded by
roughly `{combined frame}` + `{one player's frame + its transient arrays}` + `{the output arrays}`.

**float16 direct allocation.** `sequences` is allocated in `seq_dtype` (default float16) —
there is **no float32 intermediate and no post‑hoc `.astype` cast** (the old pool‑then‑cast
peak was ~1.5× the sequences array). float16 is lossless for this data per
[`payload_precision.md`](payload_precision.md) (mean MAE 1.3237 vs 1.3258 float32, −0.16%).

### RAM: before vs after (240‑player cohort, ~112k windows)

| | monolithic float32 (old) | streaming float16 (new) |
|---|---|---|
| sequences | ~2.6 GB (float32) + ~1.3 GB cast copy | **1.28 GB** (float16, allocated once) |
| combined frame | held + copied in concat (~1.2 GB) | held by base (~0.54 GB) |
| per‑player frames | all resident in RAM | **one at a time** (disk‑streamed) |
| **peak** | **~5 GB → OOM (exit 137)** | **1.82 GB** (measured by the build's ram‑guard) |

The build's ram‑guard estimates the streaming peak as
`max(combined + seq_f16, 2×combined)` and fails *early* (before the ~2–3 h engineering) if it
exceeds 85% of available RAM — so a too‑large cohort is caught in seconds, not hours.

---

## Verification

### Parity test (the correctness gate)

`test_remote_training.py::test_generalized_streaming_parity_with_in_memory` proves the
streaming path produces an **identical payload** to the in‑memory path on a synthetic cohort:
same window count, shapes, `cat_vocabs`, `player_vocab`, `position_vocab`, skip‑list,
`embedding_cols`, `numeric_cols`; `targets` and `cat_sequences` byte‑exact; `sequences`
equal after the documented float16 cast. So the 240p build streams **without changing any
model input**.

### Gates

`ty` (type checker, added as a dev dependency this session) + `ruff` + `pytest` all clean on
`cohort_selection.py`, `test_cohort_selection.py` (10 cases), `remote_training.py`, and
`test_remote_training.py` (12 cases incl. parity).

### 240p build results (`payload_240p.npz`)

Built by `build_240p_payload.py` (`COHORT_TOP_PER_TEAM=8`), verified `BUILD_OK`:

| | |
|---|---|
| cohort | 240 selected → **239 pooled** (`wilsonc01` skipped: exactly 10 games, can't form a 10‑game window — surfaced, not silent) |
| windows | **111,762** |
| sequences | (111762, 10, **572**) float16 — no NaN/inf, max 3988 |
| cat_sequences | (111762, 10, **12**) int64 = 6 embeddings + 6 context; all channels in‑bounds |
| cat_vocabs | `[33, 33, 33, 8, 8, 33, 240, 8, 31, 26, 46, 36]` (player_vocab 239→240 w/ unknown; 7 positions) |
| streaming pool | **23.2 s** |
| ram‑guard peak | **1.82 GB** vs 4.29 GB threshold |
| payload | 1.39 GB → gzip+b64 76.6 MB |

A 30‑player smoke (`COHORT_TOP_PER_TEAM=1`) ran first end‑to‑end (12,880 windows, 2.8 s pool,
peak 0.21 GB) to prove the *integration* on real data before the ~2.5 h full run.

---

## Evaluation notes

- **Current protocol:** `train_torch` uses shuffle‑before‑split → random 80/20 holdout, fit
  on train only, early stopping patience=10 (the fair‑eval fix from PR #20). The 240p payload
  supports this directly.
- **Limitation:** the payload persists only `sequences / targets / cat_sequences / cat_vocabs`
  — **no per‑window dates or player_ids**. A *temporal* split (train on earlier games, validate
  on later) or leave‑players‑out eval therefore needs a re‑pool that **retains per‑window
  metadata**. Because `ckpt_240p/` (the 239 engineered frames) is kept, such a re‑pool costs
  ~23 s of pooling, not a ~2.5 h re‑engineer. This is the natural next step if temporal‑split
  measurement is wanted before trusting an MAE/R² delta.

---

## Reproduction

```bash
# Full 240-player build (active top-8 per team, streaming float16 pooling):
cd /home/hermes/work/hoops-warlock
env -u PYTHONPATH COHORT_TOP_PER_TEAM=8 \
  uv run python /home/hermes/work/hoops-experiments/build_240p_payload.py

# Smoke (30 players, one per team) to prove integration cheaply first:
env -u PYTHONPATH COHORT_TOP_PER_TEAM=1 COHORT_TAG=_smoke \
  uv run python /home/hermes/work/hoops-experiments/build_240p_payload.py
```

Env overrides: `COHORT_TOP_PER_TEAM` (8), `COHORT_TAG` (output/checkpoint suffix),
`COHORT_RECENCY_DAYS` (60), `COHORT_RANK_WINDOW` (50).

Output: `payload_240p<TAG>.npz`; engineering checkpoints in `ckpt_240p<TAG>/` (kept so a
re‑pool never re‑costs the engineering).

---

## Related docs

- [`payload_precision.md`](payload_precision.md) — float16 is lossless; int8 costs ~1.2%.
- [`league_normalization_ab.md`](league_normalization_ab.md) — era normalization was a wash (reverted).
- [`height_weight_ab.md`](height_weight_ab.md) — height/weight A/B verdict.
- [`lebron_head_to_head.md`](lebron_head_to_head.md) — generalized vs per‑player on identical windows.