"""Single code path for player projections.

Every consumer -- weekly projection, matchup optimization, opponent modeling --
projects players through THIS module, so cohort members and never-seen-before
players are handled by one mechanism and a projected number means the same thing
everywhere.

The projection mechanism is *identical* to the training/pooling path (see
:func:`remote_training.generalized_arrays_from_cohort`), which is what makes it
trustworthy::

    engineered frame (sorted by date)
      -> sequence_arrays_from_games(frame, base=cohort_base)   # shared vocab ids
      -> _context_block(...)                                    # 6 context channels
      -> latest window -> TransformerModel -> exp (Poisson) -> project_categories

``cohort_base`` is a :class:`BaseFeatureSet` built over the concatenated cohort
checkpoint frames -- the same base the payload was pooled with -- so categorical
tokens map to the trained id space. ``player_vocab`` reproduces the pooler's pid
assignment EXACTLY (cohort-manifest order filtered to players that have a
checkpoint frame), because the player_id embedding is order-sensitive: a player
projected under the wrong pid gets the wrong embedding. An unseen player has no
entry in ``player_vocab`` and rides the model's ``pid=0`` unknown-identity path
(the generalized model's whole point: it predicts players it never trained on).

Frame acquisition is a thin adapter, NOT a second projection path:
  * cohort member  -> read its engineered checkpoint frame (training-consistent);
  * never-seen     -> engineer a frame from the Kaggle game log on the fly.
Both then flow through the single mechanism above.
"""
from __future__ import annotations

import csv
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch

from .feature_registry import BaseFeatureSet
from .league_scoring import GameCategories, project_categories
from .player_demographics import load_demographics_bulk
from .remote_training import (
    SEQUENCE_LENGTH,
    TransformerModel,
    _context_block,
    sequence_arrays_from_games,
)

# Canonical data-treatment constants. These define the frame treatment the cohort
# base was built with; they previously lived only inside experiment drivers, which
# is exactly the scatter this module removes.
GARBAGE_GAME_TYPES = frozenset({"Preseason", "Pre Season", "All-Star Game"})
B2_DROP = ("gameLabel", "gameSubLabel", "seriesGameNumber")

# Columns the inference pipeline actually consumes from PlayerStatistics.csv.
# Read ONLY these via usecols: the full ~40-column frame is 1.5-2.5 GB and OOMs
# alongside cohort_base on a small host. The nine omitted columns (firstName,
# lastName, gameDateTimeEst, playerteamCity, opponentteamCity, gameLabel,
# gameSubLabel, seriesGameNumber, comment) are metadata the feature pipeline never
# reads as inputs -- they appear only in the reference-only _legacy_feature_columns
# exclusion list and in B2_DROP (which removes them from the output anyway). Listed
# in CSV-header order; engineer_features accesses by name, so order is not
# load-bearing. verify_extraction.py proves the engineered frame is byte-identical.
INFERENCE_COLS = (
    "personId", "gameId", "playerteamName", "opponentteamName", "gameType",
    "win", "home", "numMinutes", "points", "assists", "blocks", "steals",
    "fieldGoalsAttempted", "fieldGoalsMade", "fieldGoalsPercentage",
    "threePointersAttempted", "threePointersMade", "threePointersPercentage",
    "freeThrowsAttempted", "freeThrowsMade", "freeThrowsPercentage",
    "reboundsDefensive", "reboundsOffensive", "reboundsTotal", "foulsPersonal",
    "turnovers", "plusMinusPoints", "playerteamId", "opponentteamId",
    "startingPosition", "gameDate",
)

# Context-channel vocab sizes fixed by the pooling contract (remote_training):
# age capped at 30 (vocab 31), experience at 25 (vocab 26), height 2-inch bins
# (vocab 46), weight 10-lb bins (vocab 36); id 0 = unknown.
_AGE_VOCAB, _EXP_VOCAB, _HEIGHT_VOCAB, _WEIGHT_VOCAB = 31, 26, 46, 36

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(REPO_ROOT, "app.db")


@contextmanager
def _repo_cwd():
    """Run a block with cwd=REPO_ROOT.

    ``load_demographics_bulk`` resolves ``app.db`` relative to cwd; this keeps the
    module correct regardless of where a driver is invoked from.
    """
    old = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(old)


def _read_frame_df(path: str) -> pd.DataFrame:
    """Read a pickled engineered frame, asserting it is a DataFrame (not a Series)."""
    obj = pd.read_pickle(path)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"{path}: expected an engineered DataFrame, got {type(obj).__name__}")
    return obj


def cohort_pid_order(cohort_manifest: str, cohort_frame_dir: str) -> list[str]:
    """Canonical cohort slug order == the pooler's ``player_vocab`` order.

    Replicates the validated inference mapping (``build_pid_map``): cohort-manifest
    row order, filtered to slugs that actually have a checkpoint frame. pid = index+1.
    The manifest's own ``pid`` column is NOT authoritative (it can be stale); the
    order is. Returns the ordered slug list.
    """
    with open(cohort_manifest, newline="") as f:
        manifest_slugs = [r["slug"] for r in csv.DictReader(f)]
    ckpt = {f[:-4] for f in os.listdir(cohort_frame_dir) if f.endswith(".pkl")}
    return [s for s in manifest_slugs if s in ckpt]


@dataclass
class ProjectedPlayer:
    """One player's per-game projection + the provenance needed to trust it."""

    slug: str
    categories: GameCategories
    pid: int                 # cohort pid, or 0 for never-seen (unknown-identity)
    window_date: str         # target date of the latest window used (form-as-of)
    source: str              # "cohort-frame" | "engineered"
    n_games: int             # games in the engineered frame


class ProjectionContext:
    """Model + shared cohort vocab base + demographics, built once, reused.

    Args:
        model_path: generalized transformer ``.pt`` (holds ``state_dict``).
        cohort_frame_dir: directory of per-player engineered frames (``*.pkl``) --
            the same checkpoint frames the payload was pooled from.
        cohort_manifest: CSV with a ``slug`` column in pooler order; defines the
            pid assignment (see :func:`cohort_pid_order`).
        payload_path: optional ``payload_*.npz``; when given, the reconstructed
            ``cat_vocabs`` are asserted equal to the trained ones -- a cheap guard
            that the vocab base + pid order match what the model saw.
        input_dim / d_model / nhead / num_layers: architecture, must match training.
    """

    def __init__(
        self,
        model_path: str,
        cohort_frame_dir: str,
        cohort_manifest: str,
        *,
        payload_path: Optional[str] = None,
        input_dim: int = 572,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        age_bin_width: int = 2,
        exp_bin_width: int = 2,
    ) -> None:
        self.age_bin_width = age_bin_width
        self.exp_bin_width = exp_bin_width
        self.cohort_frame_dir = cohort_frame_dir

        # --- canonical cohort order (pid = index+1), matching the pooler ---
        self.order = cohort_pid_order(cohort_manifest, cohort_frame_dir)
        self.player_vocab = {s: i + 1 for i, s in enumerate(self.order)}
        self.cohort_slugs = set(self.order)

        # --- shared cohort vocab base over the SAME frames the pooler used ---
        combined = pd.concat(
            [_read_frame_df(os.path.join(cohort_frame_dir, f"{s}.pkl")) for s in self.order],
            ignore_index=True,
        )
        self.cohort_base = BaseFeatureSet(combined)
        del combined
        self.numeric_cols, self.embedding_cols = self.cohort_base.for_torch()
        # for_torch/vocabs are cached on the base now; release the ~1 GB combined
        # frame it pinned via _df so it doesn't stack with the Kaggle log during
        # never-seen projection (the OOM that motivated INFERENCE_COLS).
        self.cohort_base.discard_frame()

        # --- demographics + position vocab (cohort) ---
        with _repo_cwd():
            self.demographics = load_demographics_bulk(self.order)
        pos_set = {(self.demographics.get(s) or {}).get("position") for s in self.order}
        pos_values = sorted(p for p in pos_set if isinstance(p, str) and p)
        self.position_vocab = {p: i + 1 for i, p in enumerate(pos_values)}

        # --- cat_vocabs: base channels + the six context channels ---
        base_sizes = [len(self.cohort_base.vocabs.get(c, {})) + 1 for c in self.embedding_cols]
        self.cat_vocabs = base_sizes + [
            len(self.player_vocab) + 1, len(self.position_vocab) + 1,
            _AGE_VOCAB, _EXP_VOCAB, _HEIGHT_VOCAB, _WEIGHT_VOCAB,
        ]
        if payload_path is not None:
            z = np.load(payload_path, allow_pickle=True)
            trained = [int(x) for x in z["cat_vocabs"]]
            if trained != self.cat_vocabs:
                raise ValueError(
                    f"vocab mismatch vs trained payload:\n  reconstructed={self.cat_vocabs}"
                    f"\n  trained        ={trained}"
                )

        # --- model ---
        d = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model = TransformerModel(
            input_dim=input_dim, cat_vocabs=self.cat_vocabs,
            d_model=d_model, nhead=nhead, num_layers=num_layers,
        )
        self.model.load_state_dict(d["state_dict"])
        self.model.eval()

        self._full: Optional[pd.DataFrame] = None  # lazy Kaggle frame (unseen path)

    # ------------------------------------------------------------------ frames
    def _kaggle_full(self) -> pd.DataFrame:
        """Garbage-filtered Kaggle game log, slimmed to ``INFERENCE_COLS``.

        Reads ONLY the columns the feature pipeline consumes (via ``usecols``)
        instead of all ~40 -- the full frame is 1.5-2.5 GB and OOMs alongside
        ``cohort_base`` on a small host. The nine omitted columns are metadata the
        pipeline never reads as inputs (see ``INFERENCE_COLS``), so the engineered
        frame is byte-identical to the full-column path; ``verify_extraction.py``
        proves it against both paths for a real player.
        """
        if self._full is None:
            from .central_player_index import CentralPlayerIndex

            ci = CentralPlayerIndex()
            full = ci.load_kaggle_data_in_memory(
                "PlayerStatistics.csv", usecols=list(INFERENCE_COLS)
            )
            if "gameType" in full.columns:
                full = full[~full["gameType"].isin(GARBAGE_GAME_TYPES)].copy()
            self._full = full
        return self._full

    def _person_id(self, slug: str) -> Optional[str]:
        con = sqlite3.connect(DB_PATH)
        try:
            row = con.execute(
                "SELECT kaggle_person_id FROM players WHERE player_slug = ?", (slug,)
            ).fetchone()
        finally:
            con.close()
        return row[0] if row else None

    def _engineer_frame(self, slug: str) -> pd.DataFrame:
        """Engineer a never-seen player's frame from the Kaggle log (cohort-matching)."""
        from .feature_engineering import engineer_features

        full = self._kaggle_full()
        pid = self._person_id(slug)
        if pid is None:
            raise KeyError(f"{slug}: no kaggle_person_id in players table")
        pid_str = str(pid).replace(".0", "")
        lb = full[
            full["personId"].astype(str).str.replace(".0", "", regex=False) == pid_str
        ].copy()
        if lb.empty:
            raise KeyError(f"{slug}: personId {pid_str} has no games in the Kaggle log")
        eng = engineer_features(lb, full_dataset=full, enable_topn=True)
        return eng.drop(columns=[c for c in B2_DROP if c in eng.columns])

    def _demographics_for(self, slug: str) -> dict:
        demo = self.demographics.get(slug)
        if demo is None:
            with _repo_cwd():
                loaded = load_demographics_bulk([slug])
            demo = loaded.get(slug, {})
            self.demographics[slug] = demo
        return demo

    # ------------------------------------------------------------- projection
    def project(self, slug: str) -> ProjectedPlayer:
        """Project one player's latest window -> per-game :class:`GameCategories`."""
        # frame acquisition (thin adapter; the mechanism below is single-path)
        ckpt_path = os.path.join(self.cohort_frame_dir, f"{slug}.pkl")
        if slug in self.cohort_slugs and os.path.exists(ckpt_path):
            frame = _read_frame_df(ckpt_path)
            source, pid = "cohort-frame", self.player_vocab[slug]
        else:
            frame = self._engineer_frame(slug)
            source, pid = "engineered", 0  # unseen -> unknown-identity path

        frame = frame.sort_values("date").reset_index(drop=True)
        if len(frame) <= SEQUENCE_LENGTH:
            raise ValueError(
                f"{slug}: only {len(frame)} games (need > {SEQUENCE_LENGTH} to window)"
            )

        # Ensure demographics are present so _context_block can condition on
        # position/age/height/weight. For never-seen players this loads + caches
        # their demographics; the pid channel still stays 0 (unknown identity).
        self._demographics_for(slug)

        # --- the single projection mechanism (identical to pooling) ---
        arrays = sequence_arrays_from_games(frame, base=self.cohort_base)
        seqs, cat_base = arrays["sequences"], arrays["cat_sequences"]
        count = len(seqs)
        ctx = _context_block(
            slug, frame, count, self.demographics, self.player_vocab,
            self.position_vocab, self.age_bin_width, self.exp_bin_width,
        )
        ctx_bcast = np.repeat(ctx[:, None, :], SEQUENCE_LENGTH, axis=1)
        cat_sequences = np.concatenate([cat_base, ctx_bcast], axis=-1).astype(np.int64)

        # latest window = most recent form; its target date is the form-as-of date
        j = count - 1
        s = torch.tensor(np.asarray(seqs[j], dtype=np.float32)[None])
        c = torch.tensor(np.asarray(cat_sequences[j], dtype=np.int64)[None])
        with torch.no_grad():
            raw = self.model(s, c).numpy().ravel()
        categories = project_categories(np.exp(raw))  # Poisson log-link -> count scale

        wd = str(pd.to_datetime(frame["date"].iloc[SEQUENCE_LENGTH + j]).date())
        return ProjectedPlayer(
            slug=slug, categories=categories, pid=pid,
            window_date=wd, source=source, n_games=len(frame),
        )

    def project_many(self, slugs) -> dict[str, ProjectedPlayer]:
        """Project a list of slugs; raises on the first player that cannot be windowed."""
        return {s: self.project(s) for s in slugs}
