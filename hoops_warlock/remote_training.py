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
    """Transformer for sequential game prediction."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        output_dim: int = len(TARGETS),
        seq_len: int = SEQUENCE_LENGTH,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(seq_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(d_model, output_dim)

    def forward(self, x):
        _, seq_len, _ = x.shape
        x = self.input_projection(x)
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        x = self.transformer(x)
        x = x[:, -1, :]  # last timestep
        return self.output_head(x)


class LSTMModel(nn.Module):
    """LSTM for sequential game prediction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = len(TARGETS),
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
        )
        self.output_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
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


def sequence_arrays_from_games(games_df) -> dict[str, Any]:
    """Extract sliding-window (sequences, targets) arrays for torch models.

    Mirrors the local GameSequenceDataset windowing: ``sequences[i]`` is the
    feature block for games ``[i, i+seq_len)`` and ``targets[i]`` is the target
    row for game ``i + seq_len``.
    """
    df = games_df.sort_values("date").reset_index(drop=True)
    seq_cols = [
        "points", "reboundsTotal", "assists", "steals", "blocks", "turnovers", "MP",
        "days_rest", "is_home", "back_to_back",
        "team_pts_avg", "team_reb_avg", "team_ast_avg",
    ]
    for col in seq_cols:
        df[col] = pd_to_numeric(df[col])
    df[seq_cols] = df[seq_cols].fillna(0.0)
    df[TARGETS] = df[TARGETS].fillna(0.0)

    seq_feat = df[seq_cols].to_numpy(dtype=np.float32)
    tgt = df[TARGETS].to_numpy(dtype=np.float32)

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
    targets = tgt[SEQUENCE_LENGTH : SEQUENCE_LENGTH + count]
    return {"sequences": sequences, "targets": targets}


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


def train_torch(payload: dict[str, Any], kind: str) -> dict[str, Any]:
    """Train a Transformer or LSTM on dispatched sequence arrays."""
    sequences = np.asarray(payload["sequences"], dtype=np.float32)
    targets = np.asarray(payload["targets"], dtype=np.float32)

    epochs = int(payload.get("epochs", 50))
    batch_size = int(payload.get("batch_size", 32))
    seed = int(payload.get("seed", 42))
    torch.manual_seed(seed)

    device = _resolve_device()
    seq_tensor = torch.from_numpy(sequences).to(device)
    tgt_tensor = torch.from_numpy(targets).to(device)

    input_dim = sequences.shape[-1]
    if kind == "transformer":
        model = TransformerModel(
            input_dim=input_dim,
            d_model=int(payload.get("d_model", 64)),
            nhead=int(payload.get("nhead", 4)),
            num_layers=int(payload.get("num_layers", 2)),
        ).to(device)
    elif kind == "lstm":
        model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=int(payload.get("hidden_dim", 64)),
            num_layers=int(payload.get("num_layers", 2)),
        ).to(device)
    else:
        raise ValueError(f"Unknown torch model kind: {kind}")

    dataset = torch.utils.data.TensorDataset(seq_tensor, tgt_tensor)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for seq, tgt in dataloader:
            optimizer.zero_grad()
            loss = criterion(model(seq), tgt)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            logger.info("Epoch %d/%d, Loss: %.4f", epoch + 1, epochs, total_loss / len(dataloader))

    # Evaluate on the last 20% of sequences.
    eval_size = max(1, len(dataset) // 5)
    eval_start = len(dataset) - eval_size
    model.eval()
    with torch.no_grad():
        preds = []
        trues = []
        for i in range(eval_start, len(dataset)):
            p = model(seq_tensor[i].unsqueeze(0))
            preds.append(p.squeeze(0).cpu().numpy())
            trues.append(tgt_tensor[i].cpu().numpy())
    all_preds = np.vstack(preds)
    all_trues = np.vstack(trues)
    metrics = _metrics_from_predictions(all_trues, all_preds)

    # Serialize CPU state_dict (never ship CUDA tensors over RPC).
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    buf = io.BytesIO()
    torch.save(cpu_state, buf)
    return {
        "artifact": buf.getvalue(),
        "artifact_ext": ".pt",
        "metrics": metrics,
        "train_games": eval_start,
        "val_games": eval_size,
        "device": str(device),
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

    input_dim = sequences.shape[-1]
    device = _resolve_device()
    if kind == "transformer":
        model = TransformerModel(
            input_dim=input_dim,
            d_model=int(payload.get("d_model", 64)),
            nhead=int(payload.get("nhead", 4)),
            num_layers=int(payload.get("num_layers", 2)),
        )
    elif kind == "lstm":
        model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=int(payload.get("hidden_dim", 64)),
            num_layers=int(payload.get("num_layers", 2)),
        )
    else:
        raise ValueError(f"Unknown model_type: {kind}")

    state = torch.load(io.BytesIO(artifact), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    with torch.no_grad():
        seq_tensor = torch.from_numpy(sequences).to(device)
        preds = model(seq_tensor).cpu().numpy()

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