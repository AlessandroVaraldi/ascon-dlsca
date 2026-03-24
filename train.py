"""
Training script for profiled side-channel attack on ASCON-128.

Tailored to the Zenodo HW dataset structure:
    /fixed_keys/traces    (N, 6000) int8
    /fixed_keys/labels    (N, 64)   int64    — pre-computed for subkeys 0–63
    /fixed_keys/metadata  structured array with fields: key(16), nonce(16), ...
    /random_keys/...      same structure

Supports POI windowing: --poi_start and --poi_end to crop traces.

Usage:
    python train.py --data_path /path/to/ascon_hw_unprotected.h5 --subkey 0
    python train.py --data_path dataset.h5 --subkey 0 --poi_start 2000 --poi_end 2600
"""

import argparse
import os
import sys
import time
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models import AsconCNN

try:
    from ascon_helper import intermediate_value, select_subkey
    HAS_ASCON_HELPER = True
except ImportError:
    HAS_ASCON_HELPER = False
    print("[WARNING] ascon_helper.py not found — only pre-computed labels (subkeys 0–63) available.")


# ===========================================================================
# Data loading for the Zenodo ASCON HW dataset
# ===========================================================================
def load_h5_group(h5_path, group="fixed_keys", max_traces=None):
    """
    Load a group from the ASCON HW HDF5 file.

    Returns dict with: traces (float32), labels (int64), keys (uint8), nonces (uint8).
    """
    with h5py.File(h5_path, "r") as f:
        grp = f[group]
        n = grp["traces"].shape[0]
        if max_traces:
            n = min(n, max_traces)

        traces = grp["traces"][:n].astype(np.float32)
        labels = grp["labels"][:n]  # (N, 64)

        meta = grp["metadata"][:n]
        keys = np.array([meta[i]["key"] for i in range(n)], dtype=np.uint8)
        nonces = np.array([meta[i]["nonce"] for i in range(n)], dtype=np.uint8)

    return {
        "traces": traces,
        "labels": labels,
        "keys": keys,
        "nonces": nonces,
    }


# ===========================================================================
# Dataset
# ===========================================================================
class AsconSCADataset(Dataset):
    """
    PyTorch Dataset for ASCON SCA.

    Args:
        data_path:  Path to .h5 file.
        subkey:     Subkey index (0–127). 0–63 use pre-computed labels; 64–127
                    require ascon_helper.py for on-the-fly computation.
        group:      HDF5 group ('fixed_keys' or 'random_keys').
        poi_start:  Start index of trace window (None = use full trace).
        poi_end:    End index of trace window.
        normalize:  Z-score normalize traces.
        max_traces: Limit number of traces loaded.
    """

    def __init__(self, data_path, subkey=0, group="fixed_keys",
                 poi_start=None, poi_end=None, normalize=True, max_traces=None):
        print(f"Loading {data_path} group='{group}' ...")
        data = load_h5_group(data_path, group=group, max_traces=max_traces)

        # --- POI windowing -----------------------------------------------
        traces = data["traces"]
        n_traces, full_len = traces.shape

        if poi_start is not None and poi_end is not None:
            traces = traces[:, poi_start:poi_end]
            print(f"  POI window: [{poi_start}, {poi_end}) → {traces.shape[1]} samples "
                  f"(was {full_len})")
        else:
            print(f"  Full trace: {full_len} samples (no POI window)")

        self.trace_len = traces.shape[1]
        self.traces = traces

        # --- Normalize ---------------------------------------------------
        if normalize:
            self.norm_mean = self.traces.mean(axis=0)
            self.norm_std = self.traces.std(axis=0) + 1e-8
            self.traces = (self.traces - self.norm_mean) / self.norm_std

        # --- Labels ------------------------------------------------------
        self.subkey = subkey
        n_precomputed = data["labels"].shape[1]  # typically 64

        if subkey < n_precomputed:
            self.labels = data["labels"][:, subkey].astype(np.int64)
            print(f"  Subkey {subkey}: using pre-computed labels.")
        elif HAS_ASCON_HELPER:
            print(f"  Subkey {subkey}: computing labels on-the-fly (>= {n_precomputed})...")
            self.labels = self._compute_labels(
                data["keys"], data["nonces"], subkey
            )
        else:
            raise RuntimeError(
                f"Subkey {subkey} >= {n_precomputed} pre-computed labels. "
                f"Need ascon_helper.py for on-the-fly computation."
            )

        # Stats
        unique, counts = np.unique(self.labels, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(unique, counts)}
        print(f"  {n_traces} traces, label distribution: {dist}")

    @staticmethod
    def _compute_labels(keys, nonces, subkey):
        n = len(keys)
        labels = np.zeros(n, dtype=np.int64)
        for i in range(n):
            key_i = bytes(keys[i][:16])
            kg = select_subkey(subkey, key_i)
            tp = {
                "subkey": subkey,
                "nonce0": bytes(nonces[i, :8]),
                "nonce1": bytes(nonces[i, 8:16]),
            }
            labels[i] = intermediate_value(kg, tp)
        return labels

    def __len__(self):
        return len(self.traces)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.traces[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


# ===========================================================================
# Training
# ===========================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for traces, labels in loader:
        traces, labels = traces.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(traces)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * traces.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += traces.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for traces, labels in loader:
        traces, labels = traces.to(device), labels.to(device)
        logits = model(traces)
        loss = criterion(logits, labels)
        total_loss += loss.item() * traces.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += traces.size(0)
    return total_loss / total, correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # --- Load POI window from file if provided ---------------------------
    poi_start, poi_end = args.poi_start, args.poi_end
    if args.poi_file and os.path.exists(args.poi_file):
        with open(args.poi_file) as f:
            parts = f.read().strip().split()
            poi_start, poi_end = int(parts[0]), int(parts[1])
        print(f"Loaded POI window from {args.poi_file}: [{poi_start}, {poi_end})")

    # --- Dataset ---------------------------------------------------------
    dataset = AsconSCADataset(
        args.data_path,
        subkey=args.subkey,
        group=args.group,
        poi_start=poi_start,
        poi_end=poi_end,
        normalize=True,
        max_traces=args.max_traces,
    )

    n = len(dataset)
    n_val = max(1, int(n * args.val_split))
    n_train = n - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"Train: {n_train}, Val: {n_val}\n")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    # --- Model -----------------------------------------------------------
    model = AsconCNN(
        trace_len=dataset.trace_len,
        variant=args.variant,
        num_classes=2,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: AsconCNN({args.variant}), trace_len={dataset.trace_len}, "
          f"params={n_params:,}\n")

    # --- Optimizer -------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Output paths ----------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, f"ascon_cnn_subkey{args.subkey}.pt")
    norm_path = os.path.join(args.output_dir, f"norm_stats_subkey{args.subkey}.npz")

    if hasattr(dataset, "norm_mean"):
        np.savez(norm_path, mean=dataset.norm_mean, std=dataset.norm_std)

    # --- Train -----------------------------------------------------------
    best_val_acc = 0.0
    patience_counter = 0

    print(f"{'Ep':>4} | {'TrLoss':>8} | {'TrAcc':>6} | "
          f"{'VaLoss':>8} | {'VaAcc':>6} | {'LR':>8}")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        print(f"{epoch:4d} | {tr_loss:8.4f} | {tr_acc:5.3f}  | "
              f"{va_loss:8.4f} | {va_acc:5.3f}  | {lr:8.6f}  ({dt:.1f}s)")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": va_acc,
                "subkey": args.subkey,
                "variant": args.variant,
                "trace_len": dataset.trace_len,
                "poi_start": poi_start,
                "poi_end": poi_end,
            }, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint: {ckpt_path}")


# ===========================================================================
# CLI
# ===========================================================================
def main():
    p = argparse.ArgumentParser(description="Train CNN for profiled SCA on ASCON-128.")
    p.add_argument("--data_path", required=True, help="Path to .h5 dataset.")
    p.add_argument("--subkey", type=int, default=0, help="Subkey index (0–127).")
    p.add_argument("--group", default="random_keys",
                   help="HDF5 group: 'random_keys' (recommended for training) "
                        "or 'fixed_keys'.")
    p.add_argument("--variant", default="unprotected",
                   choices=["unprotected", "protected"])
    p.add_argument("--poi_start", type=int, default=None,
                   help="Start of POI window (sample index).")
    p.add_argument("--poi_end", type=int, default=None,
                   help="End of POI window (sample index).")
    p.add_argument("--poi_file", type=str, default=None,
                   help="Path to poi_window.txt (overrides --poi_start/end).")
    p.add_argument("--output_dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--val_split", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--max_traces", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()