# League Rules — hoops-warlock

Canonical reference for the fantasy league format. The scoring-category table is
mirrored in `ML_MODEL_README.md` §League Scoring; this doc adds roster, lineup,
waiver, and IL rules confirmed from the league's Yahoo lineup screen + manager.

## Format

- **10-category head-to-head**, weekly, team-vs-team (manager level).
- Each category is won by the side with the better weekly total; **the side winning
  more categories takes the week**.
- **Category tie** (equal totals in a stat): **no win for either side**.
- **Weekly tie** (both win the same number of categories): both managers split the
  week — **win = 2 pts, tie = 1 pt each, loss = 0**. *(Manager said "0.5 of the
  weekly points, 2 for a win" → read as splitting the 2-pt pot = 1 each; confirm.)*

## Scoring categories (10)

| Category | Aggregation | Wins by |
|---|---|---|
| `pts` | sum | higher | = 2·FGM + 3PM + FTM |
| `reb` | sum | higher | = OREB + DREB |
| `ast` | sum | higher | |
| `stl` | sum | higher | |
| `blk` | sum | higher | |
| `3pm` | sum | higher | |
| `td` | sum | higher | triple-doubles — derived (≥10 in three of pts/reb/ast/stl/blk), not a model target |
| `tov` | sum | **lower** | the one inverted category |
| `fg_pct` | **ΣFGM / ΣFGA** | higher | rate — makes/attempts across the lineup, *not* mean of per-game % |
| `ft_pct` | **ΣFTM / ΣFTA** | higher | rate — same |

## Roster structure (16 players)

| Section | Slots | Counts toward stats? |
|---|---|---|
| **Starters** | `PG, SG, G, SF, PF, F, C, UTIL, UTIL, UTIL` (10) | **Yes** |
| **Bench** | `BN ×4` | No |
| **IL** | `IL ×2` | No |

- Only the **10 starting slots** accumulate stats toward the weekly matchup.
  *(Yahoo-standard lineup format — bench/IL are rostered but inert. Confirm.)*

## Lineups

- Set **daily**; managers may **shift players between slots as much as they want**
  within the week. The optimizer therefore re-selects 10 starters *each day* from
  the players actually playing that day.
- **Position eligibility** per starter slot (Yahoo standard):

  | Slot | Accepts |
  |---|---|
  | `PG` | PG |
  | `SG` | SG |
  | `G` | PG or SG |
  | `SF` | SF |
  | `PF` | PF |
  | `F` | SF or PF |
  | `C` | C |
  | `UTIL` | any position |

## Waivers & streamers

- **4 add/drop moves per week.**
- **Streamer concept** *(noted per manager)*: pick up a free agent for a single
  game-day — typically a favorable schedule or a usage spike — then drop them after.
  The weekly waiver budget caps how many streamers can be run, so streaming is a
  roster-construction lever, not free. *(Open: whether an add and its drop count as
  one move or two — confirm.)*

## IL mechanics

- IL slots hold **injured (IL-eligible)** players only.
- If a **non-injured** player (no longer IL-eligible) occupies an IL slot, **waiver
  and transaction moves are blocked** until that player is activated or moved out.
  This is a transaction-legality constraint on roster management.

## Data notes & open items

- **Position eligibility**: Yahoo derives it from actual positional minutes; our
  data carries Kaggle-style labels (`Guard`, `Guard-Forward`, `Center-Forward`,
  `SG/SF`, …). `hoops_warlock/roster.py::base_positions()` approximates the mapping
  to Yahoo's five base positions — fine for a *fair* model-vs-naive comparison (same
  constraints both sides), refine if exact eligibility matters.
- **Historical rosters**: Yahoo API is 403-gated (approval pending), so the backtest
  uses fixed/simulated rosters rather than reconstructed historical ones.
- **Hard projection targets**: `td` (joint threshold event) and the rate categories
  (ratio of predicted counts) are the least predictable — see roadmap.