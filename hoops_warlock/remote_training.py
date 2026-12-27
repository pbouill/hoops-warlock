"""
PyTorch RPC remote training dispatch.

Architecture
------------
Two roles, both driven by the same package so the worker only needs the
hoops-warlock dependencies installed (torch / scikit-learn / numpy) — no
database, no Yahoo credentials, no repo checkout beyond the installed package.

  * Worker (RPC server): exposes :func:`train_job`. It receives already-
    prepared numpy arrays, trains on whatever hardware it has (CUDA if
    available, else CPU), and returns metrics plus a serialized model.

  * Dispatcher (RPC client): loads + engineers features locally, converts them
    to numpy arrays, ships them to the worker with :func:`dispatch_job`, and
    writes the returned artifact to disk.

Why arrays over RPC instead of a DataFrame?
  * The worker stays dependency-light (no pandas/pyarrow/sqlalchemy needed to
    train) and hardware-agnostic.
  * numpy arrays pickle cleanly across the wire; we never send CUDA tensors —
    the worker builds device tensors inside ``train_job`` and returns CPU
    bytes. This matches the constraint that TensorPipe's CUDA transport is
    unvalidated on some targets.

Both ends must be able to import ``hoops_warlock.remote_training`` so the RPC
function resolves by reference. Torch versions should match between dispatcher
and worker for the rendezvous to be reliable.

Usage
-----
Worker (on the GPU/CPU machine)::

    python -m hoops_warlock.remote_training serve --bind 0.0.0.0:29500

Dispatcher (locally)::

    train_player.py --player gordoa01 --model rf --out ./out \\
        --remote 10.0.0.5:29500
"""

from __future__ import annotations

import argparse
import io
import logging
import pickle
import socket
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
from torch import nn, optim
from torch.distributed import rpc
from torch.distributed.rpc import TensorPipeRpcBackendOptions

logger = logging.getLogger(__name__)

# Target stat names. Mirrors hoops_warlock.feature_engineering.TARGETS; kept
# local (and asserted equal in tests) so this module imports with only
# torch + numpy — the training worker has no pandas/sklearn installed.
TARGETS = ["STL", "BLK", "TOV", "FGM", "FGA", "3PM", "3PA", "FTM", "FTA", "OREB", "DREB", "AST"]

SEQUENCE_LENGTH = 10
TRAIN_SPLIT = 0.8
DEFAULT_BIND = "0.0.0.0:29500"
WORKER_NAME = "trainer"
DISPATCHER_NAME = "dispatcher"


# ---------------------------------------------------------------------------
# Model definitions (shared by dispatcher-side extraction and worker training)
# ---------------------------------------------------------------------------


class TransformerModel(nn.Module):
    """Transformer for sequential game prediction.

    Categorical channels arrive as integer token ids in ``cat`` of shape
    ``(batch, seq_len, n_cat_channels)`` — one channel per column in
    ``for_torch()``'s ``embedding_cols``. Each is embedded (``cat_vocabs`` gives
    the per-channel vocab size), the embeddings are concatenated, projected to
    ``d_model`` and ADDED to the projected numeric features before the encoder.
    When ``cat_vocabs`` is empty the model is numeric-only (no embedding layers).
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        output_dim: int = len(TARGETS),
        seq_len: int = SEQUENCE_LENGTH,
        cat_vocabs: list[int] | None = None,
        emb_dim: int = 8,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(seq_len, d_model))
        # One vocab size per categorical embedding channel; order matches the
        # cat_sequences channel axis. Empty/None -> numeric-only mode.
        self.cat_vocabs = list(cat_vocabs) if cat_vocabs else []
        self._build_cat_embeddings(emb_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(d_model, output_dim)

    def _build_cat_embeddings(self, emb_dim: int, out_dim: int) -> None:
        """One nn.Embedding per categorical channel (cat_vocabs order) + fusion."""
        self.cat_embeddings = nn.ModuleList(
            nn.Embedding(v, emb_dim) for v in self.cat_vocabs
        )
        n_emb = len(self.cat_vocabs) * emb_dim
        self.cat_projection = nn.Linear(n_emb, out_dim) if n_emb > 0 else None

    def _fuse_cats(self, x, cat):
        """Embed each categorical channel and add the fused result to x."""
        if cat is None or self.cat_projection is None:
            return x
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.cat_embeddings)]
        return x + self.cat_projection(torch.cat(parts, dim=-1))

    def forward(self, x, cat=None):
        _, seq_len, _ = x.shape
        x = self.input_projection(x)
        x = self._fuse_cats(x, cat)
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        x = self.transformer(x)
        x = x[:, -1, :]  # last timestep
        return self.output_head(x)


class LSTMModel(nn.Module):
    """LSTM for sequential game prediction.

    Categorical channels are handled exactly as in :class:`TransformerModel`:
    one embedding per channel (``cat_vocabs`` gives per-channel vocab sizes),
    concatenated, projected to ``hidden_dim`` and added to the input features
    before the LSTM. Empty ``cat_vocabs`` -> numeric-only (no embeddings).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = len(TARGETS),
        cat_vocabs: list[int] | None = None,
        emb_dim: int = 8,
    ):
        super().__init__()
        # Numeric input projection: gives the fused categorical embeddings a
        # hidden_dim-wide tensor to add into before the LSTM.
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
        )
        self.output_head = nn.Linear(hidden_dim, output_dim)
        self.cat_vocabs = list(cat_vocabs) if cat_vocabs else []
        self._build_cat_embeddings(emb_dim, hidden_dim)

    def _build_cat_embeddings(self, emb_dim: int, out_dim: int) -> None:
        self.cat_embeddings = nn.ModuleList(
            nn.Embedding(v, emb_dim) for v in self.cat_vocabs
        )
        n_emb = len(self.cat_vocabs) * emb_dim
        self.cat_projection = nn.Linear(n_emb, out_dim) if n_emb > 0 else None

    def _fuse_cats(self, x, cat):
        if cat is None or self.cat_projection is None:
            return x
        parts = [emb(cat[..., i]) for i, emb in enumerate(self.cat_embeddings)]
        return x + self.cat_projection(torch.cat(parts, dim=-1))

    def forward(self, x, cat=None):
        x = self.input_projection(x)
        x = self._fuse_cats(x, cat)
        lstm_out, _ = self.lstm(x)
        return self.output_head(lstm_out[:, -1, :])


# ---------------------------------------------------------------------------
# Dispatcher-side: turn an engineered DataFrame into numpy arrays
# ---------------------------------------------------------------------------

def rf_arrays_from_games(games_df) -> dict[str, Any]:
    """Extract RandomForest inputs (X, y, feature_cols) from engineered games."""
    # Dispatcher-only path; feature_engineering pulls pandas, so import lazily.
    from .feature_engineering import get_feature_columns

    feature_cols = get_feature_columns(games_df)
    X = games_df[feature_cols].to_numpy(dtype=np.float32)
    y = games_df[TARGETS].to_numpy(dtype=np.float32)
    return {"X": X, "y": y, "feature_cols": feature_cols}


def sequence_arrays_from_games(games_df, base=None) -> dict[str, Any]:
    """Extract sliding-window (sequences, targets) arrays for torch models.

    Mirrors the local GameSequenceDataset windowing: ``sequences[i]`` is the
    feature block for games ``[i, i+seq_len)`` and ``targets[i]`` is the target
    row for game ``i + seq_len``.

    Feature columns come from the typed base projection
    (:meth:`BaseFeatureSet.for_torch`): ``numeric_cols`` become the dense input
    channels; every categorical (LOW_CARD_CAT / HIGH_CARD_ID) becomes one
    integer-token embedding channel mapped through the base-owned vocab (id 0 =
    unknown). Emits ``cat_sequences`` ``(count, seq_len, n_cat)``, the per-channel
    ``cat_vocabs`` sizes, the ``embedding_cols``/``numeric_cols`` names, and the
    ``vocabs`` maps so a caller can persist them for predict-time mapping.

    Args:
        games_df: one player's engineered games (sorted by ``date`` internally).
        base: optional pre-built :class:`BaseFeatureSet`. The generalized
            cross-player path (:func:`generalized_arrays_from_cohort`) passes a
            cohort-wide base so categorical token ids stay consistent across
            pooled players; ``None`` builds one from ``games_df`` (per-player
            path — behavior unchanged).
    """
    from .feature_registry import BaseFeatureSet

    df = games_df.sort_values("date").reset_index(drop=True)
    if base is None:
        base = BaseFeatureSet(df)
    numeric_cols, embedding_cols = base.for_torch()

    for col in numeric_cols:
        df[col] = pd_to_numeric(df[col])
    df[numeric_cols] = df[numeric_cols].fillna(0.0)
    df[TARGETS] = df[TARGETS].fillna(0.0)

    seq_feat = df[numeric_cols].to_numpy(dtype=np.float32)
    tgt = df[TARGETS].to_numpy(dtype=np.float32)

    # One integer-token channel per categorical column, mapped via the base vocab
    # (id 0 reserved for unknown/missing; observed values are 1..len(vocab)).
    cat_vocabs: list[int] = []
    cat_channels: list[np.ndarray] = []
    vocabs_out: dict[str, dict] = {}
    for col in embedding_cols:
        vocab = base.vocabs.get(col, {})
        vocabs_out[col] = vocab
        ids = df[col].map(vocab).fillna(0).astype("int64").to_numpy()
        cat_channels.append(ids)
        cat_vocabs.append(len(vocab) + 1)
    if cat_channels:
        cat_feat = np.stack(cat_channels, axis=-1).astype(np.int64)
    else:
        cat_feat = np.zeros((len(df), 0), dtype=np.int64)

    n = len(df)
    if n <= SEQUENCE_LENGTH:
        raise ValueError(
            f"Not enough games for sequence modeling: {n} <= {SEQUENCE_LENGTH}"
        )

    count = n - SEQUENCE_LENGTH
    # Sliding windows over the game axis. sliding_window_view yields
    # (count, feat, seq_len); transpose to (count, seq_len, feat) and
    # materialize contiguous for the wire.
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(seq_feat, window_shape=(SEQUENCE_LENGTH,), axis=0)
    # Keep only windows that have a following target game (matches the local
    # GameSequenceDataset: len(dataset) == n - SEQUENCE_LENGTH).
    sequences = np.ascontiguousarray(np.transpose(windows, (0, 2, 1))[:count])
    if cat_feat.shape[1] > 0:
        cat_windows = sliding_window_view(cat_feat, window_shape=(SEQUENCE_LENGTH,), axis=0)
        cat_sequences = np.ascontiguousarray(np.transpose(cat_windows, (0, 2, 1))[:count])
    else:
        cat_sequences = np.zeros((count, SEQUENCE_LENGTH, 0), dtype=np.int64)
    targets = tgt[SEQUENCE_LENGTH : SEQUENCE_LENGTH + count]

    return {
        "sequences": sequences,
        "targets": targets,
        "cat_sequences": cat_sequences,
        "cat_vocabs": cat_vocabs,
        "embedding_cols": embedding_cols,
        "numeric_cols": numeric_cols,
        "vocabs": vocabs_out,
    }


def _context_block(
    slug: str,
    df,
    count: int,
    demographics: dict[str, dict],
    player_vocab: dict[str, int],
    position_vocab: dict[str, int],
    age_bin_width: int,
    exp_bin_width: int,
) -> np.ndarray:
    """Per-window context channels for one player's ``count`` windows.

    Returns an ``(count, 6)`` int64 block -- ``[player_id, position, age_bucket,
    exp_bucket, height_bin, weight_bin]`` -- anchored at each window's TARGET game
    date. Leakage-safe: age/experience come from :func:`_age_experience_at` as of
    the target date (never future information); height/weight are static per player
    so they broadcast to constant channels (0 = unknown), bucketed to match the
    age/exp convention. Shared by the in-memory and streaming pooling paths so the
    context contract has ONE canonical definition.
    """
    import pandas as pd  # lazy: dispatcher-side only

    from .player_demographics import _age_experience_at

    demo = demographics.get(slug) or {}
    target_dates = pd.to_datetime(
        df["date"].iloc[SEQUENCE_LENGTH:SEQUENCE_LENGTH + count]
    )
    age_exp = [
        _age_experience_at(
            demo.get("birth_date"), demo.get("draft_year"),
            demo.get("kaggle_data_start_date"), dt,
        )
        for dt in target_dates
    ]
    pid = player_vocab.get(slug, 0)
    pos_id = position_vocab.get(demo.get("position"), 0)
    age_ids = np.array(
        [0 if a <= 0 else min(int(a // age_bin_width), 30) for a, _ in age_exp],
        dtype=np.int64,
    )
    exp_ids = np.array(
        [0 if e < 0 else min(int(e // exp_bin_width), 25) for _, e in age_exp],
        dtype=np.int64,
    )
    h_in = demo.get("height_inches")
    w_lbs = demo.get("weight_lbs")
    height_id = 0 if h_in is None else min(int(h_in) // 2, 45)
    weight_id = 0 if w_lbs is None else min(int(w_lbs) // 10, 35)
    return np.stack([
        np.full(count, pid, dtype=np.int64),
        np.full(count, pos_id, dtype=np.int64),
        age_ids,
        exp_ids,
        np.full(count, height_id, dtype=np.int64),
        np.full(count, weight_id, dtype=np.int64),
    ], axis=-1)  # (count, 6)


def generalized_arrays_from_cohort(
    cohort_frames: list[tuple[str, Any]],
    demographics: dict[str, dict],
    *,
    model_type: str = "transformer",
    age_bin_width: int = 2,
    exp_bin_width: int = 2,
    **train_kwargs: Any,
) -> dict[str, Any]:
    """Assemble a pooled cross-player payload for the generalized model (P4).

    The generalized model is the per-player :class:`TransformerModel` /
    :class:`LSTMModel` trained on a cohort pooled together — no new model class
    or training path is needed. Three things make pooling work:

    * **Numeric channels** are player-agnostic engineered stats, so windows
      concatenate cleanly across players.
    * **Categorical channels** are mapped through ONE cohort-wide vocab base
      (:class:`BaseFeatureSet` built over the concatenated frames). Per-player
      vocabs would hand conflicting ids to the same team/day and corrupt pooled
      tokens, so the cohort shares a single base.
    * **Four per-window context channels** — ``player_id``, ``position``,
      ``age_bucket``, ``exp_bucket`` — are broadcast across the sequence so the
      model can condition on WHO is playing. Age/experience are computed as of
      each window's TARGET game date via :func:`_age_experience_at` (leakage-safe:
      never future information); position comes from the cohort demographics.

    Windowing/target alignment matches :func:`sequence_arrays_from_games`
    (window ``i`` -> target row ``i + SEQUENCE_LENGTH``).

    Args:
        cohort_frames: ``[(player_slug, engineered_df), ...]``; each df needs a
            ``date`` column (sorted internally) plus the base feature columns.
        demographics: ``{player_slug: {'position', 'birth_date', 'draft_year',
            'kaggle_data_start_date'}}`` from ``load_demographics_bulk``.
        model_type: ``'transformer'`` or ``'lstm'`` (written into the payload).
        age_bin_width / exp_bin_width: years per demographic bucket.
        **train_kwargs: training-payload overrides (epochs, batch_size, d_model,
            ...).

    Returns:
        A :func:`train_job`-compatible payload dict.
    """
    import pandas as pd  # lazy: dispatcher-side only; the worker stays torch+numpy

    from .feature_registry import BaseFeatureSet

    if not cohort_frames:
        raise ValueError("generalized cohort is empty")

    # One cohort-wide base so every categorical channel shares a single vocab.
    combined = pd.concat([df for _, df in cohort_frames], ignore_index=True)
    base = BaseFeatureSet(combined)
    numeric_cols, embedding_cols = base.for_torch()

    # Context vocabs: player identity (cohort order) + observed positions.
    player_vocab = {slug: i + 1 for i, (slug, _) in enumerate(cohort_frames)}
    pos_set: set[str] = set()
    for slug, _ in cohort_frames:
        p = (demographics.get(slug) or {}).get("position")
        if isinstance(p, str) and p:
            pos_set.add(p)
    pos_values = sorted(pos_set)
    position_vocab = {p: i + 1 for i, p in enumerate(pos_values)}

    # Pre-pass: total windows + skipped players (counts need no sorting). Pooling
    # pre-allocates the output arrays and fills per-player slices -- the old
    # np.concatenate(all_*) held the per-player list AND its result at once (2x
    # sequences resident), which OOM-killed the 170p pooling at 704 features.
    skipped: list[str] = []
    n_windows = 0
    for slug, df in cohort_frames:
        if len(df) <= SEQUENCE_LENGTH:
            skipped.append(slug)
        else:
            n_windows += len(df) - SEQUENCE_LENGTH
    if n_windows == 0:
        raise ValueError(
            f"no cohort player had enough games to window (need > {SEQUENCE_LENGTH}); "
            f"skipped={skipped}"
        )

    sequences = np.empty((n_windows, SEQUENCE_LENGTH, len(numeric_cols)), dtype=np.float32)
    cat_base = np.empty((n_windows, SEQUENCE_LENGTH, len(embedding_cols)), dtype=np.int64)
    targets = np.empty((n_windows, len(TARGETS)), dtype=np.float32)
    ctx = np.empty((n_windows, 6), dtype=np.int64)

    offset = 0
    for slug, df in cohort_frames:
        df = df.sort_values("date").reset_index(drop=True)
        if len(df) <= SEQUENCE_LENGTH:
            continue
        arrays = sequence_arrays_from_games(df, base=base)
        count = len(arrays["sequences"])

        # Per-window context anchored at each window's TARGET game date.
        ctx_i = _context_block(slug, df, count, demographics, player_vocab,
                               position_vocab, age_bin_width, exp_bin_width)

        sequences[offset:offset + count] = arrays["sequences"]
        cat_base[offset:offset + count] = arrays["cat_sequences"]
        targets[offset:offset + count] = arrays["targets"]
        ctx[offset:offset + count] = ctx_i
        offset += count

    # Broadcast the per-window context across the sequence, then append it to the
    # base categorical channels -> (N, seq_len, n_base_cat + 6).
    ctx_bcast = np.repeat(ctx[:, None, :], SEQUENCE_LENGTH, axis=1)
    cat_sequences = np.concatenate([cat_base, ctx_bcast], axis=-1).astype(np.int64)

    # cat_vocabs: base channels (cohort vocab) + the 6 context channels. Age ids
    # are capped at 30 (vocab 31), experience at 25 (vocab 26), height at 45
    # (vocab 46, 2-inch bins), weight at 35 (vocab 36, 10-lb bins); id 0 = unknown.
    cat_vocabs = [len(base.vocabs.get(col, {})) + 1 for col in embedding_cols]
    cat_vocabs += [len(player_vocab) + 1, len(position_vocab) + 1, 31, 26, 46, 36]

    payload: dict[str, Any] = {
        "sequences": sequences,
        "targets": targets,
        "cat_sequences": cat_sequences,
        "cat_vocabs": cat_vocabs,
        "model_type": model_type,
        "player": f"cohort[{len(cohort_frames) - len(skipped)}]",
        "embedding_cols": embedding_cols,
        "numeric_cols": numeric_cols,
        "context_cols": ["player_id", "position", "age_bucket", "exp_bucket",
                         "height_bin", "weight_bin"],
        "vocabs": dict(base.vocabs),
        "player_vocab": player_vocab,
        "position_vocab": position_vocab,
        "skipped_players": skipped,
    }
    payload.update(train_kwargs)
    return payload


def generalized_arrays_from_cohort_streaming(
    cohort_frame_paths: list[tuple[str, str]],
    demographics: dict[str, dict],
    *,
    model_type: str = "transformer",
    age_bin_width: int = 2,
    exp_bin_width: int = 2,
    seq_dtype=np.float16,
    **train_kwargs: Any,
) -> dict[str, Any]:
    """Memory-bounded streaming variant of :func:`generalized_arrays_from_cohort`.

    Identical payload contract (windowing/target alignment, the cohort-wide
    :class:`BaseFeatureSet` vocab base, and the six context channels), but the
    engineered frames are read from DISK one player at a time instead of being held
    in RAM as a list. Host memory during pooling is therefore bounded by roughly
    ``{combined frame the base owns} + {one player's frame + its transient arrays}
    + {the output arrays}``, so a 240+ player cohort -- full careers, ZERO
    truncation -- pools on an 8 GB host without the OOM that killed the monolithic
    float32 path.

    Two passes over the checkpoint files:
      1. Load each frame, count windows, concatenate once to build the shared base;
         the per-player list is freed immediately after (the base owns `combined`).
      2. Reload each frame individually, map it through the shared base, fill a
         pre-allocated output slice, and free the frame before the next player.

    Sequences are allocated directly in `seq_dtype` (default float16 -- lossless per
    docs/payload_precision.md), so there is no float32 intermediate and no post-hoc
    `.astype` cast (the old pool-then-cast peak was ~1.5x the sequences array).

    Args:
        cohort_frame_paths: ``[(player_slug, path_to_pickled_engineered_df), ...]``;
            each pickle holds the engineered frame with a ``date`` column.
        demographics: same mapping as :func:`generalized_arrays_from_cohort`.
        model_type / age_bin_width / exp_bin_width: as for the in-memory variant.
        seq_dtype: dtype for the sequences output (float16 default).
        **train_kwargs: training-payload overrides.

    Returns:
        A :func:`train_job`-compatible payload dict -- same keys/shape as the
        in-memory variant, with ``sequences`` carrying `seq_dtype`, PLUS
        ``window_dates`` / ``window_player_ids``: per-window metadata (the target
        game's date as an int64 ns ordinal + the player's cohort index) that the
        #4 temporal split consumes. The legacy in-memory path does not emit these.
    """
    import pandas as pd  # lazy: dispatcher-side only

    from .feature_registry import BaseFeatureSet

    if not cohort_frame_paths:
        raise ValueError("generalized cohort is empty")

    # ---- Pass 1: count windows + build the cohort-wide base from disk --------
    loaded: list[tuple[str, Any]] = []
    skipped: list[str] = []
    n_windows = 0
    for slug, path in cohort_frame_paths:
        df = pd.read_pickle(path)
        if len(df) <= SEQUENCE_LENGTH:
            skipped.append(slug)
        else:
            n_windows += len(df) - SEQUENCE_LENGTH
            loaded.append((slug, df))
    if n_windows == 0:
        raise ValueError(
            f"no cohort player had enough games to window (need > {SEQUENCE_LENGTH}); "
            f"skipped={skipped}"
        )
    combined = pd.concat([df for _, df in loaded], ignore_index=True)
    base = BaseFeatureSet(combined)
    numeric_cols, embedding_cols = base.for_torch()
    del loaded  # free per-player frames; the base owns `combined` from here

    # Context vocabs: player identity (cohort order) + observed positions.
    player_vocab = {slug: i + 1 for i, (slug, _) in enumerate(cohort_frame_paths)}
    pos_set: set[str] = set()
    for slug, _ in cohort_frame_paths:
        p = (demographics.get(slug) or {}).get("position")
        if isinstance(p, str) and p:
            pos_set.add(p)
    position_vocab = {p: i + 1 for i, p in enumerate(sorted(pos_set))}

    # ---- Allocate outputs directly in seq_dtype (no float32 intermediate) ----
    sequences = np.empty((n_windows, SEQUENCE_LENGTH, len(numeric_cols)), dtype=seq_dtype)
    cat_base = np.empty((n_windows, SEQUENCE_LENGTH, len(embedding_cols)), dtype=np.int64)
    targets = np.empty((n_windows, len(TARGETS)), dtype=np.float32)
    ctx = np.empty((n_windows, 6), dtype=np.int64)
    # Per-window metadata for the #4 temporal split: each window's target-game
    # date (int64 ns ordinal -- globally sortable across players) + the player's
    # cohort index. Window i of a date-sorted frame predicts game i+SEQ_LEN, so
    # dates slice from SEQUENCE_LENGTH onward (see sequence_arrays_from_games).
    window_dates = np.empty(n_windows, dtype=np.int64)
    window_player_ids = np.empty(n_windows, dtype=np.int64)

    # ---- Pass 2: reload each frame, fill its slice, free it -----------------
    offset = 0
    for slug, path in cohort_frame_paths:
        # read_pickle types as DataFrame|Series; we pickle DataFrames. Bind to Any
        # so .sort_values resolves -- matches the in-memory path's Any-typed frames.
        frame: Any = pd.read_pickle(path)
        frame = frame.sort_values("date").reset_index(drop=True)
        if len(frame) <= SEQUENCE_LENGTH:
            continue
        arrays = sequence_arrays_from_games(frame, base=base)
        count = len(arrays["sequences"])
        ctx_i = _context_block(slug, frame, count, demographics, player_vocab,
                               position_vocab, age_bin_width, exp_bin_width)
        sequences[offset:offset + count] = arrays["sequences"]
        cat_base[offset:offset + count] = arrays["cat_sequences"]
        targets[offset:offset + count] = arrays["targets"]
        ctx[offset:offset + count] = ctx_i
        # Temporal-split metadata (#4): frame is date-sorted (above); window i's
        # target game is row i+SEQUENCE_LENGTH, so its date is dates_ns[i+SEQ_LEN].
        dates_ns = (pd.to_datetime(frame["date"]).to_numpy(dtype="datetime64[ns]")
                    .view("int64"))
        window_dates[offset:offset + count] = dates_ns[SEQUENCE_LENGTH:SEQUENCE_LENGTH + count]
        window_player_ids[offset:offset + count] = player_vocab[slug]
        offset += count
        del frame, arrays, ctx_i  # RAM bounded by one player + the outputs

    # ---- Finalize (mirrors generalized_arrays_from_cohort's tail exactly) ----
    ctx_bcast = np.repeat(ctx[:, None, :], SEQUENCE_LENGTH, axis=1)
    cat_sequences = np.concatenate([cat_base, ctx_bcast], axis=-1).astype(np.int64)
    cat_vocabs = [len(base.vocabs.get(col, {})) + 1 for col in embedding_cols]
    cat_vocabs += [len(player_vocab) + 1, len(position_vocab) + 1, 31, 26, 46, 36]

    payload: dict[str, Any] = {
        "sequences": sequences,
        "targets": targets,
        "cat_sequences": cat_sequences,
        "cat_vocabs": cat_vocabs,
        "model_type": model_type,
        "player": f"cohort[{len(cohort_frame_paths) - len(skipped)}]",
        "window_dates": window_dates,
        "window_player_ids": window_player_ids,
        "embedding_cols": embedding_cols,
        "numeric_cols": numeric_cols,
        "context_cols": ["player_id", "position", "age_bucket", "exp_bucket",
                         "height_bin", "weight_bin"],
        "vocabs": dict(base.vocabs),
        "player_vocab": player_vocab,
        "position_vocab": position_vocab,
        "skipped_players": skipped,
    }
    payload.update(train_kwargs)
    return payload


def pd_to_numeric(series):
    import pandas as pd

    return pd.to_numeric(series, errors="coerce")


# ---------------------------------------------------------------------------
# Worker-side: train from arrays
# ---------------------------------------------------------------------------

def _resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    """Per-target MAE and R^2 via numpy, so the worker needs no sklearn."""
    metrics: dict[str, dict[str, float]] = {}
    for i, target in enumerate(TARGETS):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        metrics[target] = {
            "mae": float(np.mean(np.abs(yt - yp))),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0,
        }
    return metrics


def train_rf(payload: dict[str, Any]) -> dict[str, Any]:
    """Train a RandomForest on dispatched arrays. Returns model + metrics."""
    # sklearn is dispatcher/RF-only; import lazily so torch-only workers can
    # import this module without sklearn installed.
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(payload["X"], dtype=np.float32)
    y = np.asarray(payload["y"], dtype=np.float32)
    feature_cols = payload["feature_cols"]

    split_idx = int(len(X) * TRAIN_SPLIT)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model = RandomForestRegressor(
        n_estimators=payload.get("n_estimators", 100),
        max_depth=payload.get("max_depth", 15),
        min_samples_split=payload.get("min_samples_split", 5),
        random_state=payload.get("seed", 42),
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_val_scaled)
    metrics = _metrics_from_predictions(y_val, y_pred)

    buf = io.BytesIO()
    pickle.dump(
        {"model": model, "scaler": scaler, "feature_cols": feature_cols},
        buf,
    )
    return {
        "artifact": buf.getvalue(),
        "artifact_ext": ".pkl",
        "metrics": metrics,
        "train_games": len(X_train),
        "val_games": len(X_val),
    }


# ---------------------------------------------------------------------------
# Count-aware loss (forecast roadmap #1)
# ---------------------------------------------------------------------------
# All 12 targets are non-negative counts. MSE assumes Gaussian, constant-variance
# error -- a poor fit for the low-count stats where R^2 is weakest (STL/BLK/OREB),
# whose variance tracks their mean. A Poisson log-link likelihood (the model emits
# log(rate); predictions are exp(output)) is the correct objective for counts and
# handles y=0 with no special-casing. loss_type travels INSIDE the artifact so
# every inference/eval path maps outputs back to count scale -- scoring a log-rate
# as a count is silently wrong, so the link must be self-describing, not assumed.

LOSS_TYPES = ("mse", "poisson")


def _build_criterion(loss_type: str) -> nn.Module:
    """Return the loss for a configured parameterization.

    Poisson uses the log link (``log_input=True``): the model emits log(rate) and
    PyTorch computes ``exp(log_input) - target*log_input`` in a numerically stable
    way (the ``log(target!)`` term is dropped -- constant w.r.t. the parameters).
    """
    if loss_type == "mse":
        return nn.MSELoss()
    if loss_type == "poisson":
        return nn.PoissonNLLLoss(log_input=True)
    raise ValueError(f"Unknown loss_type {loss_type!r}; expected one of {LOSS_TYPES}")


def _artifact_unpack(obj: Any) -> tuple[dict[str, torch.Tensor], str]:
    """Split a loaded artifact into ``(state_dict, loss_type)``.

    Backward-compatible: artifacts saved before count-aware loss are bare
    state_dicts and unpack to ``(obj, "mse")``. Newer artifacts are dicts carrying
    ``{"state_dict", "loss_type"}`` so the output link is self-describing.
    """
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"], str(obj.get("loss_type", "mse"))
    return obj, "mse"


def _apply_link(preds: np.ndarray, loss_type: str) -> np.ndarray:
    """Map raw model output to the count scale before scoring.

    Poisson outputs are log-rates -> ``exp``; mse outputs are already counts ->
    identity. Every eval/inference path must run predictions through this so a
    log-rate is never compared against a count.
    """
    if loss_type == "poisson":
        return np.exp(preds)
    return preds


def train_torch(payload: dict[str, Any], kind: str) -> dict[str, Any]:
    """Train a Transformer or LSTM on dispatched sequence arrays.

    Optional categorical token channels arrive as ``cat_sequences`` (int64,
    shape ``(n, seq_len, n_cat_channels)`` — one channel per embedding column
    from ``for_torch()``) with per-channel vocab sizes in ``cat_vocabs``. When
    absent, the models train in numeric-only mode.

    Evaluation protocol: ``split_mode`` orders windows before the 80/20 split.
    "random" (default) shuffles (seeded) -> random holdout. "temporal" (#4) sorts
    by each window's target-game date -> train on the past, validate on the future
    (honest forecast eval; no near-duplicate leakage across the boundary). Training
    uses the train slice only; validation runs on the held-out slice. Early stopping
    halts when val loss fails to improve for ``patience`` epochs (default 10); the
    best-val-loss weights are kept for the final artifact.
    """
    sequences = np.asarray(payload["sequences"], dtype=np.float32)
    targets = np.asarray(payload["targets"], dtype=np.float32)
    cat = payload.get("cat_sequences")
    cat_sequences = np.asarray(cat, dtype=np.int64) if cat is not None else None
    cat_vocabs = [int(v) for v in payload.get("cat_vocabs", [])]

    epochs = int(payload.get("epochs", 50))
    batch_size = int(payload.get("batch_size", 32))
    seed = int(payload.get("seed", 42))
    patience = int(payload.get("patience", 10))
    # Count-aware loss (roadmap #1): "mse" (default, backward-compatible) or
    # "poisson" (log-link for count targets). Validated here so a bad config fails
    # before burning GPU; carried into the artifact so eval applies the right link.
    loss_type = str(payload.get("loss_type", "mse"))
    if loss_type not in LOSS_TYPES:
        raise ValueError(f"Unknown loss_type {loss_type!r}; expected one of {LOSS_TYPES}")
    # Split mode (#4): "random" (default) = seeded-shuffle holdout; "temporal" =
    # sort by target-game date, train past / validate future. Validated here so a
    # bad config fails before burning GPU. Same 80/20 boundary as random, so the
    # delta isolates split METHOD, not ratio.
    split_mode = str(payload.get("split_mode", "random"))
    if split_mode not in ("random", "temporal"):
        raise ValueError(f"Unknown split_mode {split_mode!r}; expected 'random' or 'temporal'")
    torch.manual_seed(seed)

    # Order windows for the split. "random": seeded shuffle -> random holdout.
    # "temporal" (#4): stable argsort by target-game date -> first 80% is the past,
    # last 20% the future (honest forecast eval, no boundary leakage).
    n = len(sequences)
    rng = np.random.default_rng(seed)
    if split_mode == "temporal":
        window_dates = payload.get("window_dates")
        if window_dates is None:
            raise ValueError(
                "split_mode='temporal' requires payload['window_dates'] (per-window "
                "target-game date ordinals); re-pool with the streaming path to emit it"
            )
        window_dates = np.asarray(window_dates)
        if len(window_dates) != n:
            raise ValueError(f"window_dates length {len(window_dates)} != n windows {n}")
        perm = np.argsort(window_dates, kind="stable")
    else:
        perm = rng.permutation(n)
    sequences = sequences[perm]
    targets = targets[perm]
    if cat_sequences is not None:
        cat_sequences = cat_sequences[perm]

    device = _resolve_device()
    # Keep tensors on CPU -- the DataLoader moves per-batch to device, bounding
    # GPU memory to ~batch_size * seq_len * n_features instead of the full dataset.
    # On an 8 GB Jetson (unified memory), a 240p payload's float32 sequences alone
    # are ~2.6 GiB; monolithic .to(device) OOMs. Batched transfer fits easily.
    seq_tensor = torch.from_numpy(sequences)
    tgt_tensor = torch.from_numpy(targets)
    cat_tensor = (
        torch.from_numpy(cat_sequences) if cat_sequences is not None else None
    )

    input_dim = sequences.shape[-1]
    if kind == "transformer":
        model = TransformerModel(
            input_dim=input_dim,
            d_model=int(payload.get("d_model", 64)),
            nhead=int(payload.get("nhead", 4)),
            num_layers=int(payload.get("num_layers", 2)),
            cat_vocabs=cat_vocabs,
        ).to(device)
    elif kind == "lstm":
        model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=int(payload.get("hidden_dim", 64)),
            num_layers=int(payload.get("num_layers", 2)),
            cat_vocabs=cat_vocabs,
        ).to(device)
    else:
        raise ValueError(f"Unknown torch model kind: {kind}")

    # Held-out split: train on first 80%, validate on last 20% (post-ordering:
    # seeded shuffle for "random", date-sort for "temporal" -> past/future).
    eval_size = max(1, n // 5)
    eval_start = n - eval_size
    train_slice = slice(0, eval_start)
    val_slice = slice(eval_start, n)

    # Self-certify the split: for temporal, record + log the ACTUAL train/val date
    # boundary so the run proves past-vs-future (the whole point of #4). Never trust
    # the flag without the echo. split_boundary rides back in the result for tests.
    split_boundary: dict[str, int] | None = None
    if split_mode == "temporal":
        wd_sorted = window_dates[perm]  # date-ordered (perm = argsort of window_dates)
        train_date_max = int(wd_sorted[eval_start - 1])
        val_date_min = int(wd_sorted[eval_start])
        split_boundary = {"train_date_max": train_date_max, "val_date_min": val_date_min}
        logger.info(
            "split_mode=temporal: train %d [%s .. %s] | val %d [%s .. %s]",
            eval_start, np.datetime64(int(wd_sorted[0]), "ns"),
            np.datetime64(train_date_max, "ns"), eval_size,
            np.datetime64(val_date_min, "ns"), np.datetime64(int(wd_sorted[-1]), "ns"),
        )
    else:
        logger.info("split_mode=random: train %d / val %d (seeded shuffle holdout)",
                    eval_start, eval_size)

    if cat_tensor is not None:
        train_ds = torch.utils.data.TensorDataset(
            seq_tensor[train_slice], cat_tensor[train_slice], tgt_tensor[train_slice]
        )
        val_seq, val_cat, val_tgt = (
            seq_tensor[val_slice],
            cat_tensor[val_slice],
            tgt_tensor[val_slice],
        )
    else:
        train_ds = torch.utils.data.TensorDataset(seq_tensor[train_slice], tgt_tensor[train_slice])
        val_seq, val_cat, val_tgt = seq_tensor[val_slice], None, tgt_tensor[val_slice]

    dataloader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = _build_criterion(loss_type)

    # Early-stopping state: track best val loss + save best weights.
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    epochs_run = epochs

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            if cat_tensor is not None:
                seq, cat_b, tgt = batch
            else:
                seq, tgt = batch
                cat_b = None
            # Tensors live on CPU; move just this batch to the device so GPU memory
            # stays ~batch_size-sized instead of holding the full dataset (240p fix).
            seq = seq.to(device)
            tgt = tgt.to(device)
            if cat_b is not None:
                cat_b = cat_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(seq, cat_b), tgt)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / max(1, len(dataloader))

        # Per-epoch val loss (batched) for early stopping.
        model.eval()
        with torch.no_grad():
            val_loss_sum = 0.0
            val_batches = 0
            for i in range(0, len(val_seq), batch_size):
                vs = val_seq[i : i + batch_size].to(device)
                vt = val_tgt[i : i + batch_size].to(device)
                vc = val_cat[i : i + batch_size].to(device) if val_cat is not None else None
                vl = criterion(model(vs, vc), vt)
                val_loss_sum += vl.item()
                val_batches += 1
        val_loss = val_loss_sum / max(1, val_batches)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(
                "Epoch %d/%d, train_loss=%.4f val_loss=%.4f",
                epoch + 1, epochs, train_loss, val_loss,
            )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            epochs_run = epoch + 1
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info(
                    "Early stop at epoch %d (patience %d, best val_loss %.4f)",
                    epoch + 1, patience, best_val_loss,
                )
                break

    # Restore best weights before final eval + artifact serialization.
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final metrics on the held-out val slice (per-sample, as before).
    model.eval()
    with torch.no_grad():
        preds = []
        trues = []
        for i in range(len(val_seq)):
            cat_i = val_cat[i].unsqueeze(0).to(device) if val_cat is not None else None
            p = model(val_seq[i].unsqueeze(0).to(device), cat_i)
            preds.append(p.squeeze(0).cpu().numpy())
            trues.append(val_tgt[i].cpu().numpy())
    # Map outputs to count scale before scoring: poisson emits log-rates (exp),
    # mse already emits counts (identity). Scoring a log-rate as a count is wrong.
    all_preds = _apply_link(np.vstack(preds), loss_type)
    all_trues = np.vstack(trues)
    metrics = _metrics_from_predictions(all_trues, all_preds)

    # Serialize CPU state_dict (never ship CUDA tensors over RPC), wrapped with
    # loss_type so the artifact is self-describing: every loader knows whether the
    # outputs are counts (mse) or log-rates (poisson) and applies the right link.
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    buf = io.BytesIO()
    torch.save({"state_dict": cpu_state, "loss_type": loss_type}, buf)
    return {
        "artifact": buf.getvalue(),
        "artifact_ext": ".pt",
        "metrics": metrics,
        "train_games": eval_start,
        "val_games": eval_size,
        "device": str(device),
        "epochs_run": epochs_run,
        "best_val_loss": best_val_loss,
        "loss_type": loss_type,
        "split_mode": split_mode,
        "split_boundary": split_boundary,
    }


def train_job(payload: dict[str, Any]) -> dict[str, Any]:
    """RPC entry point executed on the worker.

    Accepts a prepared payload (see :func:`rf_arrays_from_games` /
    :func:`sequence_arrays_from_games`) and returns metrics plus a serialized
    model. Runs on CUDA when available, otherwise CPU.
    """
    model_type = payload["model_type"]
    logger.info(
        "train_job: player=%s model=%s device=%s torch=%s",
        payload.get("player"),
        model_type,
        _resolve_device(),
        torch.__version__,
    )

    if model_type == "rf":
        result = train_rf(payload)
    elif model_type in ("transformer", "lstm"):
        result = train_torch(payload, model_type)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    result.update(
        {
            "player": payload.get("player"),
            "model_type": model_type,
            "torch_version": torch.__version__,
            "device": result.get("device", str(_resolve_device())),
            "timestamp": datetime.now(UTC).isoformat(),
        }
    )
    return result


def predict_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate predictions from a serialized model + input sequences.

    Worker-side inference entry point, used to benchmark "generation" time on
    the worker's hardware. ``payload`` carries the model artifact (state_dict
    bytes produced by :func:`train_job`) plus the input ``sequences``.
    """
    kind = payload["model_type"]
    artifact = payload["artifact"]
    sequences = np.asarray(payload["sequences"], dtype=np.float32)
    cat = payload.get("cat_sequences")
    cat_sequences = np.asarray(cat, dtype=np.int64) if cat is not None else None

    input_dim = sequences.shape[-1]
    device = _resolve_device()
    if kind == "transformer":
        model = TransformerModel(
            input_dim=input_dim,
            d_model=int(payload.get("d_model", 64)),
            nhead=int(payload.get("nhead", 4)),
            num_layers=int(payload.get("num_layers", 2)),
            cat_vocabs=[int(v) for v in payload.get("cat_vocabs", [])],
        )
    elif kind == "lstm":
        model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=int(payload.get("hidden_dim", 64)),
            num_layers=int(payload.get("num_layers", 2)),
            cat_vocabs=[int(v) for v in payload.get("cat_vocabs", [])],
        )
    else:
        raise ValueError(f"Unknown model_type: {kind}")

    state, loss_type = _artifact_unpack(
        torch.load(io.BytesIO(artifact), map_location=device, weights_only=True)
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    with torch.no_grad():
        seq_tensor = torch.from_numpy(sequences).to(device)
        if cat_sequences is not None:
            cat_tensor = torch.from_numpy(cat_sequences).to(device)
            preds = model(seq_tensor, cat_tensor).cpu().numpy()
        else:
            preds = model(seq_tensor).cpu().numpy()
    preds = _apply_link(preds, loss_type)  # count scale (exp for poisson log-link)

    return {
        "predictions": preds,
        "device": str(device),
        "n": int(preds.shape[0]),
        "torch_version": torch.__version__,
    }


# ---------------------------------------------------------------------------
# RPC plumbing
# ---------------------------------------------------------------------------

def _backend_options(init_method: str) -> TensorPipeRpcBackendOptions:
    # Restrict TensorPipe to the libuv (TCP) transport. Left to itself it also
    # probes InfiniBand (ibv) and CUDA-IPC channels, which hard-fails on hosts
    # without IB hardware (e.g. CI runners) with "makeIbvAddress ... Invalid
    # argument". We only ever move CPU numpy arrays / bytes over the wire, so uv
    # is sufficient and the probe is pure downside.
    return TensorPipeRpcBackendOptions(
        init_method=init_method,
        num_worker_threads=8,
        rpc_timeout=3600.0,  # long training runs
        _transports=["uv"],
    )


@contextmanager
def _rpc_session(name: str, rank: int, init_method: str):
    """Own the full RPC lifecycle so shutdown always runs.

    ``init_rpc`` blocks until the peer joins; ``shutdown`` blocks until every
    rank leaves. Pairing them in a context manager guarantees the agent is torn
    down even if the body raises, so a failed dispatch cannot leave a worker
    orphaned mid-rendezvous.
    """
    rpc.init_rpc(
        name=name,
        rank=rank,
        world_size=2,
        rpc_backend_options=_backend_options(init_method),
    )
    try:
        yield
    finally:
        rpc.shutdown()


def run_server(bind: str = DEFAULT_BIND, name: str = WORKER_NAME) -> None:
    """Start the RPC training server (rank 0). Blocks until the client leaves."""
    host, port = bind.rsplit(":", 1)
    init_method = f"tcp://{host}:{port}" if host not in ("0.0.0.0", "") else f"tcp://127.0.0.1:{port}"
    # The worker advertises a reachable address; 0.0.0.0 bind still needs a
    # concrete init_method for the rendezvous store.
    if host in ("0.0.0.0", ""):
        init_method = f"tcp://{_local_address()}:{port}"

    logger.info(
        "Starting RPC server name=%s init=%s (blocks until a dispatcher connects)",
        name,
        init_method,
    )
    with _rpc_session(name, rank=0, init_method=init_method):
        logger.info("Dispatcher connected; serving training jobs")
    logger.info("RPC server shut down")


def dispatch_job(worker_addr: str, payload: dict[str, Any], name: str = DISPATCHER_NAME) -> dict[str, Any]:
    """Dispatch a training job to a remote worker and return its result.

    ``worker_addr`` is ``host:port`` of the running :func:`run_server`.
    """
    host, port = worker_addr.rsplit(":", 1)
    init_method = f"tcp://{host}:{port}"

    with _rpc_session(name, rank=1, init_method=init_method):
        return rpc.rpc_sync(WORKER_NAME, train_job, args=(payload,))


def _local_address() -> str:
    """Best-effort primary IPv4 of this host (for the rendezvous store)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remote training RPC server")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the RPC training server")
    serve.add_argument("--bind", default=DEFAULT_BIND, help="host:port to bind (default: %(default)s)")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.command == "serve":
        run_server(bind=args.bind)
    return 0


if __name__ == "__main__":
    sys.exit(main())