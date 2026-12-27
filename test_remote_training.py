"""Tests for remote training dispatch (issue #13).

Covers:
  * ``train_job`` training directly from prepared arrays (RF and torch).
  * The full PyTorch RPC round-trip: spawn a worker subprocess, dispatch a
    job, assert the artifact and metrics come back.

The RPC test binds a loopback port and uses ``sys.executable`` so it runs the
same interpreter (and torch build) as the test suite.
"""

import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from hoops_warlock import remote_training as rt


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _rf_payload(seed: int = 0, n: int = 60, d: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "model_type": "rf",
        "player": "test_player",
        "X": rng.random((n, d)).astype(np.float32),
        "y": rng.random((n, len(rt.TARGETS))).astype(np.float32),
        "feature_cols": [f"f{i}" for i in range(d)],
        "n_estimators": 5,
    }


def test_targets_mirror_feature_engineering():
    """The worker-local TARGETS must stay in lockstep with feature_engineering.

    remote_training keeps its own TARGETS copy so it imports with only torch +
    numpy (the worker has no pandas). If feature_engineering.TARGETS ever drifts,
    the worker would silently mislabel prediction columns, so pin them equal here.
    """
    from hoops_warlock.feature_engineering import TARGETS as FE_TARGETS

    assert rt.TARGETS == list(FE_TARGETS)


def test_train_job_rf_direct():
    """train_job trains RF from arrays and returns metrics + a pickle artifact."""
    result = rt.train_job(_rf_payload())

    assert result["model_type"] == "rf"
    assert result["artifact_ext"] == ".pkl"
    assert isinstance(result["artifact"], bytes) and len(result["artifact"]) > 0
    assert set(result["metrics"].keys()) == set(rt.TARGETS)
    assert result["train_games"] > 0 and result["val_games"] > 0
    assert result["device"] in ("cpu",) or result["device"].startswith("cuda")


def test_train_job_transformer_direct():
    """train_job trains a transformer from sequence arrays (tiny, 2 epochs)."""
    rng = np.random.default_rng(1)
    n, seq_len, feat = 30, rt.SEQUENCE_LENGTH, 13
    payload = {
        "model_type": "transformer",
        "player": "test_player",
        "sequences": rng.random((n, seq_len, feat)).astype(np.float32),
        "targets": rng.random((n, len(rt.TARGETS))).astype(np.float32),
        "epochs": 2,
        "batch_size": 8,
    }
    result = rt.train_job(payload)

    assert result["model_type"] == "transformer"
    assert result["artifact_ext"] == ".pt"
    assert isinstance(result["artifact"], bytes) and len(result["artifact"]) > 0
    assert set(result["metrics"].keys()) == set(rt.TARGETS)


def _games_df(n: int = 25):
    """Small synthetic engineered-games frame for sequence-array tests."""
    import pandas as pd

    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            # 4 distinct teams; one row deliberately missing an opponent.
            "opponentteamName": [None if i == 5 else f"Team {i % 4}" for i in range(n)],
            # day_of_week 0-6 -> a LOW_CARD_CAT embedding channel.
            "day_of_week": [i % 7 for i in range(n)],
        }
    )
    for col in [
        "points", "reboundsTotal", "assists", "steals", "blocks", "turnovers", "MP",
        "days_rest", "is_home", "back_to_back",
        "team_pts_avg", "team_reb_avg", "team_ast_avg",
    ]:
        df[col] = rng.random(n) * 10
    for target in rt.TARGETS:
        df[target] = rng.random(n) * 5
    return df


def test_sequence_arrays_categorical_channels():
    """sequence_arrays_from_games projects the base into dense + embedding channels.

    for_torch() routes CONTINUOUS/BINARY to numeric channels and every categorical
    (LOW_CARD_CAT / HIGH_CARD_ID) to an embedding channel mapped through the base
    vocab (id 0 = unknown). Raw current-game stats are leakage-excluded, so the
    synthetic frame's dense width is the engineered context columns, not the box score.
    """
    arrays = rt.sequence_arrays_from_games(_games_df())

    count = 25 - rt.SEQUENCE_LENGTH
    n_numeric = len(arrays["numeric_cols"])
    n_cat = len(arrays["embedding_cols"])
    assert arrays["sequences"].shape == (count, rt.SEQUENCE_LENGTH, n_numeric)
    cats = arrays["cat_sequences"]
    assert cats.shape == (count, rt.SEQUENCE_LENGTH, n_cat)
    assert cats.dtype == np.int64

    # Embedding channels are exactly the categoricals; one vocab size each.
    assert set(arrays["embedding_cols"]) == {"opponentteamName", "day_of_week"}
    assert len(arrays["cat_vocabs"]) == n_cat
    assert all(v > 0 for v in arrays["cat_vocabs"])

    # opponentteamName: 4 named teams -> ids 1..4; the missing row -> reserved 0.
    opp_idx = arrays["embedding_cols"].index("opponentteamName")
    team_ids = cats[..., opp_idx]
    assert arrays["cat_vocabs"][opp_idx] == 5
    assert team_ids.min() == 0 and team_ids.max() == 4

    # No prediction target may leak into the dense channels.
    assert not (set(arrays["numeric_cols"]) & set(rt.TARGETS))


def _torch_payload_with_cats(kind: str) -> dict:
    arrays = rt.sequence_arrays_from_games(_games_df())
    return {
        "model_type": kind,
        "player": "test_player",
        **arrays,
        "epochs": 2,
        "batch_size": 8,
    }


def test_train_job_transformer_with_categoricals():
    """Transformer trains end-to-end with the categorical embedding channels."""
    result = rt.train_job(_torch_payload_with_cats("transformer"))

    assert result["model_type"] == "transformer"
    assert isinstance(result["artifact"], bytes) and len(result["artifact"]) > 0
    assert set(result["metrics"].keys()) == set(rt.TARGETS)

    # The artifact must carry one embedding table per categorical channel, sized
    # by cat_vocabs (observed values + 1 for the reserved unknown id).
    import io

    import torch

    arrays = rt.sequence_arrays_from_games(_games_df())
    state, loss_type = rt._artifact_unpack(
        torch.load(io.BytesIO(result["artifact"]), weights_only=True))
    assert loss_type == "mse"  # default; this test trains without loss_type
    assert len(arrays["cat_vocabs"]) == len(arrays["embedding_cols"])
    for i, vocab_size in enumerate(arrays["cat_vocabs"]):
        assert state[f"cat_embeddings.{i}.weight"].shape[0] == vocab_size


def test_train_job_lstm_with_categoricals():
    """LSTM trains end-to-end with the categorical channels (tiny, 2 epochs)."""
    result = rt.train_job(_torch_payload_with_cats("lstm"))

    assert result["model_type"] == "lstm"
    assert isinstance(result["artifact"], bytes) and len(result["artifact"]) > 0
    assert set(result["metrics"].keys()) == set(rt.TARGETS)


def test_build_criterion_selects_loss():
    """loss_type selects the criterion; poisson uses the log link; unknown raises."""
    import pytest
    from torch import nn

    assert isinstance(rt._build_criterion("mse"), nn.MSELoss)
    pois = rt._build_criterion("poisson")
    assert isinstance(pois, nn.PoissonNLLLoss) and pois.log_input is True
    with pytest.raises(ValueError):
        rt._build_criterion("nonsense")


def test_artifact_unpack_backward_compatible():
    """Bare state_dict -> (obj, 'mse'); wrapped dict -> (state_dict, loss_type)."""
    import torch

    sd = {"w": torch.zeros(2)}
    assert rt._artifact_unpack(sd) == (sd, "mse")
    assert rt._artifact_unpack({"state_dict": sd, "loss_type": "poisson"}) == (sd, "poisson")
    # A wrapped dict missing loss_type defaults to mse (older artifacts).
    assert rt._artifact_unpack({"state_dict": sd})[1] == "mse"


def test_apply_link_maps_to_count_scale():
    """poisson outputs are log-rates -> exp; mse outputs are counts -> identity."""
    x = np.array([0.0, 1.0, -2.0], dtype=np.float32)
    np.testing.assert_array_equal(rt._apply_link(x, "mse"), x)
    np.testing.assert_allclose(rt._apply_link(x, "poisson"), np.exp(x))


def test_train_job_poisson_end_to_end():
    """Poisson log-link trains end-to-end; the artifact is self-describing.

    Targets are non-negative counts (Poisson requires y >= 0). The artifact must
    unpack to loss_type='poisson' so eval applies exp() -- the point of carrying
    the link inside the artifact rather than assuming it at scoring time.
    """
    import io

    import torch

    rng = np.random.default_rng(7)
    n, seq_len, feat = 40, rt.SEQUENCE_LENGTH, 13
    payload = {
        "model_type": "transformer",
        "player": "test_player",
        "sequences": rng.random((n, seq_len, feat)).astype(np.float32),
        "targets": rng.integers(0, 8, size=(n, len(rt.TARGETS))).astype(np.float32),
        "epochs": 2,
        "batch_size": 8,
        "loss_type": "poisson",
    }
    result = rt.train_job(payload)

    assert result["loss_type"] == "poisson"
    assert set(result["metrics"].keys()) == set(rt.TARGETS)
    assert all(np.isfinite(m["mae"]) for m in result["metrics"].values())

    state, loss_type = rt._artifact_unpack(
        torch.load(io.BytesIO(result["artifact"]), weights_only=True))
    assert loss_type == "poisson"
    assert isinstance(state, dict) and len(state) > 0


def test_train_torch_temporal_split_no_leakage():
    """#4: split_mode='temporal' orders windows by target-game date -> train on the
    past, validate on the future, with zero date overlap across the boundary.

    window_dates are deliberately shuffled relative to pool order, so a correct
    temporal split MUST sort by date (val_date_min > train_date_max) instead of
    slicing the pool tail -- proving the honest forecast eval leaks no near-dupes.
    """
    rng = np.random.default_rng(7)
    n, seq_len, feat = 40, rt.SEQUENCE_LENGTH, 13
    # Day-ordinals (seconds), shuffled so pool order != date order on purpose.
    window_dates = (rng.permutation(n) * 86_400).astype(np.int64)
    payload = {
        "sequences": rng.random((n, seq_len, feat)).astype(np.float32),
        "targets": rng.random((n, len(rt.TARGETS))).astype(np.float32),
        "window_dates": window_dates,
        "split_mode": "temporal",
        "epochs": 1,
        "batch_size": 8,
    }
    result = rt.train_torch(payload, "transformer")

    assert result["split_mode"] == "temporal"
    boundary = result["split_boundary"]
    assert boundary is not None
    # No leakage: the newest train date is strictly older than the oldest val date.
    assert boundary["val_date_min"] > boundary["train_date_max"]


def test_train_torch_temporal_requires_window_dates():
    """#4: temporal split without window_dates fails fast (before burning GPU)."""
    rng = np.random.default_rng(7)
    n, seq_len, feat = 40, rt.SEQUENCE_LENGTH, 13
    payload = {
        "sequences": rng.random((n, seq_len, feat)).astype(np.float32),
        "targets": rng.random((n, len(rt.TARGETS))).astype(np.float32),
        "split_mode": "temporal",  # window_dates deliberately absent
        "epochs": 1,
        "batch_size": 8,
    }
    with pytest.raises(ValueError, match="window_dates"):
        rt.train_torch(payload, "transformer")


def test_train_torch_invalid_split_mode():
    """#4: an unknown split_mode fails fast with a clear error."""
    rng = np.random.default_rng(7)
    n, seq_len, feat = 40, rt.SEQUENCE_LENGTH, 13
    payload = {
        "sequences": rng.random((n, seq_len, feat)).astype(np.float32),
        "targets": rng.random((n, len(rt.TARGETS))).astype(np.float32),
        "split_mode": "bogus",
        "epochs": 1,
        "batch_size": 8,
    }
    with pytest.raises(ValueError, match="split_mode"):
        rt.train_torch(payload, "transformer")


def test_train_torch_random_split_backward_compat():
    """Default (no split_mode key) stays a random holdout; no boundary recorded."""
    rng = np.random.default_rng(7)
    n, seq_len, feat = 40, rt.SEQUENCE_LENGTH, 13
    payload = {
        "sequences": rng.random((n, seq_len, feat)).astype(np.float32),
        "targets": rng.random((n, len(rt.TARGETS))).astype(np.float32),
        "epochs": 1,
        "batch_size": 8,
    }
    result = rt.train_torch(payload, "transformer")
    assert result["split_mode"] == "random"
    assert result["split_boundary"] is None


def _cohort_frames(n_per_player: int = 25):
    """Three synthetic players (identical frames; player_id tells them apart)."""
    return [
        ("player_a", _games_df(n_per_player)),
        ("player_b", _games_df(n_per_player)),
        ("player_c", _games_df(n_per_player)),
    ]


# player_c deliberately has NO demographics -> exercises the unknown (id 0) path.
_COHORT_DEMOGRAPHICS = {
    "player_a": {"position": "Guard", "birth_date": "1990-01-01",
                 "draft_year": 2012, "kaggle_data_start_date": "2012-10-01",
                 "height_inches": 75, "weight_lbs": 200},
    "player_b": {"position": "Center", "birth_date": "1985-05-05",
                 "draft_year": 2007, "kaggle_data_start_date": "2007-10-01",
                 "height_inches": 84, "weight_lbs": 250},
    "player_c": {"position": None, "birth_date": None,
                 "draft_year": None, "kaggle_data_start_date": None,
                 "height_inches": None, "weight_lbs": None},
}


def test_generalized_arrays_from_cohort_pools_players():
    """Cross-player pooling: windows concatenate; 6 context channels ride along."""
    payload = rt.generalized_arrays_from_cohort(_cohort_frames(25), _COHORT_DEMOGRAPHICS)

    per_player = 25 - rt.SEQUENCE_LENGTH  # 15 windows each
    n = 3 * per_player
    assert payload["sequences"].shape == (n, rt.SEQUENCE_LENGTH, len(payload["numeric_cols"]))
    assert payload["targets"].shape == (n, len(rt.TARGETS))

    # cat channels = base embedding_cols + 6 context (player_id, position, age,
    # exp, height, weight)
    n_base = len(payload["embedding_cols"])
    assert payload["cat_sequences"].shape == (n, rt.SEQUENCE_LENGTH, n_base + 6)
    assert payload["cat_sequences"].dtype == np.int64
    assert len(payload["cat_vocabs"]) == n_base + 6
    assert payload["context_cols"] == ["player_id", "position", "age_bucket",
                                       "exp_bucket", "height_bin", "weight_bin"]


def test_generalized_streaming_parity_with_in_memory(tmp_path):
    """Streaming pooling == in-memory pooling (same payload; float16 sequences).

    generalized_arrays_from_cohort_streaming reads frames from disk one player at a
    time and allocates float16 directly. This proves it yields the SAME windows,
    targets, categorical ids, vocabs and skip-list as the in-memory path, so the
    240p build can stream without changing any model input.
    """
    frames = _cohort_frames(25)
    mem = rt.generalized_arrays_from_cohort(frames, _COHORT_DEMOGRAPHICS)

    # Checkpoint each engineered frame to disk, then stream from the paths.
    paths = []
    for slug, df in frames:
        p = tmp_path / f"{slug}.pkl"
        df.to_pickle(p)
        paths.append((slug, str(p)))
    stream = rt.generalized_arrays_from_cohort_streaming(paths, _COHORT_DEMOGRAPHICS)

    per_player = 25 - rt.SEQUENCE_LENGTH
    n = 3 * per_player

    # Identical shapes + metadata.
    assert stream["sequences"].shape == mem["sequences"].shape
    assert stream["sequences"].shape == (n, rt.SEQUENCE_LENGTH, len(mem["numeric_cols"]))
    assert stream["targets"].shape == mem["targets"].shape
    assert stream["cat_sequences"].shape == mem["cat_sequences"].shape
    assert stream["cat_vocabs"] == mem["cat_vocabs"]
    assert stream["player_vocab"] == mem["player_vocab"]
    assert stream["position_vocab"] == mem["position_vocab"]
    assert stream["skipped_players"] == mem["skipped_players"]
    assert stream["embedding_cols"] == mem["embedding_cols"]
    assert stream["numeric_cols"] == mem["numeric_cols"]

    # sequences: streaming is float16 (lossless per docs/payload_precision.md);
    # in-memory is float32. The float16 cast of the in-memory arrays must match.
    assert stream["sequences"].dtype == np.float16
    assert mem["sequences"].dtype == np.float32
    np.testing.assert_array_equal(stream["sequences"], mem["sequences"].astype(np.float16))

    # targets + categorical ids: exact (same computation, same dtypes).
    np.testing.assert_array_equal(stream["targets"], mem["targets"])
    np.testing.assert_array_equal(stream["cat_sequences"], mem["cat_sequences"])


def test_generalized_context_channels():
    """player_id is constant per player block; context broadcasts across timesteps."""
    payload = rt.generalized_arrays_from_cohort(_cohort_frames(25), _COHORT_DEMOGRAPHICS)
    ctx = payload["cat_sequences"][..., -6:]  # (N, seq_len, 6)
    per_player = 25 - rt.SEQUENCE_LENGTH

    pid = ctx[..., 0]
    assert (pid[:per_player] == 1).all()               # player_a -> 1
    assert (pid[per_player:2 * per_player] == 2).all()  # player_b -> 2
    assert (pid[2 * per_player:] == 3).all()            # player_c -> 3

    # Context is per-WINDOW: identical across all 10 timesteps.
    assert (ctx[:, 0, :] == ctx[:, -1, :]).all()

    # cat_vocabs tail = [player+1, position+1, age(31), exp(26), height(46), weight(36)]
    # player vocab = 3 cohort + unknown; position vocab = {Center, Guard} + unknown
    # (player_c's None position is excluded from the vocab -> id 0).
    assert payload["cat_vocabs"][-6] == 4
    assert payload["cat_vocabs"][-5] == 3
    assert payload["cat_vocabs"][-2:] == [46, 36]

    # player_c has no demographics -> age/exp/height/weight buckets fall to 0.
    assert (ctx[2 * per_player:, :, 2] == 0).all()  # age_bucket channel
    assert (ctx[2 * per_player:, :, 3] == 0).all()  # exp_bucket channel
    assert (ctx[2 * per_player:, :, 4] == 0).all()  # height_bin channel
    assert (ctx[2 * per_player:, :, 5] == 0).all()  # weight_bin channel

    # height/weight are bucketed static channels: player_a (75", 200lbs) ->
    # height 75//2=37, weight 200//10=20; player_b (84", 250lbs) -> 42, 25.
    assert (ctx[:per_player, :, 4] == 37).all()
    assert (ctx[:per_player, :, 5] == 20).all()
    assert (ctx[per_player:2 * per_player, :, 4] == 42).all()
    assert (ctx[per_player:2 * per_player, :, 5] == 25).all()


def test_generalized_global_vocab_not_per_player():
    """Pooled categorical ids come from ONE cohort vocab, not colliding per-player ones."""
    def _frame(teams, n=20):
        df = _games_df(n)
        df["opponentteamName"] = [teams[i % len(teams)] for i in range(n)]
        return df

    payload = rt.generalized_arrays_from_cohort(
        [("pa", _frame(["A0", "A1"])), ("pb", _frame(["B0", "B1"]))], {},
    )
    opp_idx = payload["embedding_cols"].index("opponentteamName")
    # Disjoint team sets {A0,A1} + {B0,B1} -> one 4-team cohort vocab (+unknown = 5).
    # Per-player vocabs would each be 2+unknown=3 and collide; pooling needs the 5.
    assert payload["cat_vocabs"][opp_idx] == 5


def test_generalized_payload_trains_with_existing_model():
    """The pooled payload trains through the UNCHANGED train_job path (transformer)."""
    payload = rt.generalized_arrays_from_cohort(
        _cohort_frames(25), _COHORT_DEMOGRAPHICS,
        model_type="transformer", epochs=1, batch_size=8,
    )
    result = rt.train_job(payload)
    assert result["model_type"] == "transformer"
    assert isinstance(result["artifact"], bytes) and len(result["artifact"]) > 0
    assert set(result["metrics"].keys()) == set(rt.TARGETS)


def _wait_for_server(proc: subprocess.Popen, port: int, timeout: float = 120.0) -> None:
    """Block until the worker's RPC store port accepts connections.

    ``init_rpc(rank=0, world_size=2)`` opens the TCPStore port and then blocks
    until a dispatcher joins, so an open port — not a log line — is the signal
    that the worker is ready to accept a connection.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"worker exited early (rc={proc.returncode})")
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.25)
    raise TimeoutError(f"worker port {port} not open within {timeout}s")


def test_rpc_dispatch_rf_roundtrip():
    """End-to-end: worker subprocess trains a dispatched RF job, returns artifact."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "hoops_warlock.remote_training",
            "serve",
            "--bind",
            f"127.0.0.1:{port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_for_server(proc, port)
        result = rt.dispatch_job(f"127.0.0.1:{port}", _rf_payload(seed=2))

        assert result["model_type"] == "rf"
        assert result["artifact_ext"] == ".pkl"
        assert len(result["artifact"]) > 0
        assert set(result["metrics"].keys()) == set(rt.TARGETS)
        assert result["torch_version"]

        # Artifact must be a loadable pickle of {model, scaler, feature_cols}.
        import pickle

        payload = pickle.loads(result["artifact"])
        assert {"model", "scaler", "feature_cols"} <= set(payload.keys())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()