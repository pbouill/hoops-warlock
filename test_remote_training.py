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
    state = torch.load(io.BytesIO(result["artifact"]), weights_only=True)
    assert len(arrays["cat_vocabs"]) == len(arrays["embedding_cols"])
    for i, vocab_size in enumerate(arrays["cat_vocabs"]):
        assert state[f"cat_embeddings.{i}.weight"].shape[0] == vocab_size


def test_train_job_lstm_with_categoricals():
    """LSTM trains end-to-end with the categorical channels (tiny, 2 epochs)."""
    result = rt.train_job(_torch_payload_with_cats("lstm"))

    assert result["model_type"] == "lstm"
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