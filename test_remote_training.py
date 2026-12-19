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