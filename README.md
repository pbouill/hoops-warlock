# hoops-warlock

Yahoo fantasy hoops optimization wizardry.

## Installation

### Core dependencies (CPU-only)

For training on machines without GPUs:

```bash
pip install -e .
```

This installs the core dependencies including CPU-only PyTorch.

### With GPU support (CUDA)

For training on machines with NVIDIA GPUs:

```bash
pip install -e ".[cuda]"
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### With development tools

```bash
pip install -e ".[dev]"
```

### Other architectures (ARM64, etc.)

For hardware other than x86_64 with CUDA GPUs, use the appropriate wheel index for your platform:

```bash
# Example for ARM64
pip install torch --index-url <hardware-specific-index>
```

The dependency split makes installation possible on various hardware. Remote
training dispatch is implemented via PyTorch RPC — see
[Remote training](#remote-training-pytorch-rpc) below.

## Data Architecture

- **`app.db`** (SQLite): players, injuries, teams, and schedule metadata
  (`nba_games` / `nba_teams`, owned by `hoops_warlock.nba_schedule`)
- **Kaggle datasets**: player game logs are fetched on demand through
  `hoops_warlock.central_player_index` — see `docs/central_player_index_guide.md`.
  No local parquet copies or precomputed caches are tracked in the repo.

## Training

### Single player, single model

```bash
python train_player.py --player gordoa01 --model rf --out ./output/gordoa01_rf
python train_player.py --player gordoa01 --model transformer --out ./output/gordoa01_transformer
python train_player.py --player gordoa01 --model lstm --out ./output/gordoa01_lstm
```

## Remote training (PyTorch RPC)

Training can be dispatched to a remote worker over PyTorch RPC. The dispatcher
loads and engineers features locally, ships prepared arrays to the worker, and
writes the returned model + metrics to disk. The worker needs only the core
dependencies installed (torch / scikit-learn / numpy) — no database, no Yahoo
credentials — and trains on whatever hardware it has (CUDA if available, else
CPU).

### Start a worker

On the machine with the GPU (or CPU) you want to train on:

```bash
python -m hoops_warlock.remote_training serve --bind 0.0.0.0:29500
```

The server blocks until a dispatcher connects. Both ends must be able to import
`hoops_warlock` and should run the same torch version for a reliable rendezvous.

### Dispatch a job

From the machine with the data:

```bash
python train_player.py --player gordoa01 --model rf \
    --out ./output/gordoa01_rf --remote <worker-host>:29500
```

`--remote` accepts `transformer` and `lstm` as well. The result lands in the
same `--out` directory as a local run (`model.pkl` / `model.pt` + `metrics.json`,
with `device` and `torch_version` recorded).

### Notes

- Data never leaves the dispatcher as tensors: only numpy arrays go over the
  wire, and the worker returns a serialized CPU model. CUDA tensors are never
  sent over RPC.
- `torch.distributed.rpc` is deprecated as of torch 2.16 but remains the
  supported path for this dispatch; revisit if it is removed upstream.

## Testing

```bash
pytest test_*.py
```

## CI

GitHub Actions runs tests on every PR and push to `main`. See `.github/workflows/test.yml`.