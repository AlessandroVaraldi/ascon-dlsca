"""
SNR (Signal-to-Noise Ratio) analysis for ASCON side-channel traces.

Computes the SNR across all time samples to identify Points of Interest (POI),
then outputs the optimal trace window for the CNN attack.

Usage:
    python snr_analysis.py --data_path /path/to/ascon_hw_unprotected.h5 \
                           --output_dir snr_results \
                           --subkeys 0 1 32 33

    # Use defaults (analyzes a few representative subkeys, outputs window):
    python snr_analysis.py --data_path /path/to/ascon_hw_unprotected.h5
"""

import argparse
import os
import sys
import numpy as np
import h5py

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    from ascon_helper import intermediate_value, select_subkey
    HAS_ASCON_HELPER = True
except ImportError:
    HAS_ASCON_HELPER = False


# ===========================================================================
# Data loading (tailored to the Zenodo HW dataset structure)
# ===========================================================================
def load_h5_group(h5_path, group_name="fixed_keys", max_traces=None):
    """
    Load traces, labels, and metadata from a specific HDF5 group.

    Returns:
        traces:   (N, T) float32
        labels:   (N, 64) int64  — pre-computed labels for subkeys 0–63
        keys:     (N, 16) uint8
        nonces:   (N, 16) uint8
    """
    with h5py.File(h5_path, "r") as f:
        grp = f[group_name]
        n = grp["traces"].shape[0]
        if max_traces:
            n = min(n, max_traces)

        traces = grp["traces"][:n].astype(np.float32)
        labels = grp["labels"][:n]

        meta = grp["metadata"][:n]
        keys = np.array([meta[i]["key"] for i in range(n)], dtype=np.uint8)
        nonces = np.array([meta[i]["nonce"] for i in range(n)], dtype=np.uint8)

    return traces, labels, keys, nonces


# ===========================================================================
# SNR computation
# ===========================================================================
def compute_snr_binary(traces, labels):
    """
    Compute SNR for a binary label (0 or 1) at each time sample.

    SNR(t) = Var_y[E[X(t)|Y=y]] / E_y[Var[X(t)|Y=y]]

    Args:
        traces: (N, T) float32
        labels: (N,) with values in {0, 1}

    Returns:
        snr: (T,) float64
    """
    classes = np.unique(labels)
    n_classes = len(classes)
    T = traces.shape[1]

    # Conditional means and variances
    cond_means = np.zeros((n_classes, T), dtype=np.float64)
    cond_vars = np.zeros((n_classes, T), dtype=np.float64)
    class_counts = np.zeros(n_classes)

    for i, c in enumerate(classes):
        mask = labels == c
        class_counts[i] = mask.sum()
        cond_means[i] = traces[mask].mean(axis=0)
        cond_vars[i] = traces[mask].var(axis=0)

    # Weights for E_y[...] (proportional to class frequency)
    weights = class_counts / class_counts.sum()

    # Signal: variance of conditional means
    grand_mean = (weights[:, None] * cond_means).sum(axis=0)
    signal = (weights[:, None] * (cond_means - grand_mean) ** 2).sum(axis=0)

    # Noise: weighted average of conditional variances
    noise = (weights[:, None] * cond_vars).sum(axis=0)

    snr = np.where(noise > 1e-12, signal / noise, 0.0)
    return snr


def compute_snr_for_subkey(traces, labels_matrix, keys, nonces, subkey):
    """
    Compute SNR for a given subkey.
    Uses pre-computed labels if subkey < 64, otherwise computes on-the-fly.
    """
    if subkey < 64 and labels_matrix is not None and labels_matrix.shape[1] > subkey:
        lab = labels_matrix[:, subkey].astype(np.int64)
    elif HAS_ASCON_HELPER:
        n = len(traces)
        lab = np.zeros(n, dtype=np.int64)
        for i in range(n):
            key_i = bytes(keys[i])
            kg = select_subkey(subkey, key_i)
            tp = {
                "subkey": subkey,
                "nonce0": bytes(nonces[i, :8]),
                "nonce1": bytes(nonces[i, 8:16]),
            }
            lab[i] = intermediate_value(kg, tp)
    else:
        raise RuntimeError(f"Cannot compute labels for subkey {subkey}: "
                           f"no pre-computed labels and ascon_helper not available.")
    return compute_snr_binary(traces, lab)


# ===========================================================================
# POI selection
# ===========================================================================
def select_poi_window(snr_combined, margin=50, min_window=200, max_window=1000,
                      threshold_ratio=0.1):
    """
    Select a contiguous trace window around the POI region.

    Strategy:
        1. Find all samples above threshold_ratio * max(SNR).
        2. Take the contiguous region covering those samples.
        3. Add margin on each side.
        4. Clamp to [min_window, max_window].

    Args:
        snr_combined: (T,) combined SNR across subkeys
        margin:       Extra samples on each side of the POI region.
        min_window:   Minimum window size.
        max_window:   Maximum window size.
        threshold_ratio: Fraction of peak SNR to use as threshold.

    Returns:
        (start, end): Inclusive sample indices for the window.
    """
    T = len(snr_combined)
    peak = snr_combined.max()
    threshold = peak * threshold_ratio

    above = np.where(snr_combined > threshold)[0]
    if len(above) == 0:
        # No clear signal — use full trace
        print("  WARNING: No clear SNR peak found. Using full trace.")
        return 0, T

    region_start = max(0, above[0] - margin)
    region_end = min(T, above[-1] + margin + 1)
    window_size = region_end - region_start

    # Enforce min/max
    if window_size < min_window:
        center = (region_start + region_end) // 2
        region_start = max(0, center - min_window // 2)
        region_end = min(T, region_start + min_window)
        region_start = max(0, region_end - min_window)
    elif window_size > max_window:
        # Keep region around the highest peak
        peak_idx = np.argmax(snr_combined)
        region_start = max(0, peak_idx - max_window // 2)
        region_end = min(T, region_start + max_window)
        region_start = max(0, region_end - max_window)

    return int(region_start), int(region_end)


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="SNR analysis for ASCON SCA.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to HDF5 dataset.")
    parser.add_argument("--group", type=str, default="fixed_keys", help="HDF5 group to use (default: fixed_keys).")
    parser.add_argument("--max_traces", type=int, default=50000, help="Max traces for SNR computation (default: 50000).")
    parser.add_argument("--subkeys", type=int, nargs="+", default=None, help="Subkey indices to analyze (default: 0,1,16,32,48,63).")
    parser.add_argument("--margin", type=int, default=50, help="Margin around POI region (samples).")
    parser.add_argument("--min_window", type=int, default=200, help="Minimum window size (samples).")
    parser.add_argument("--max_window", type=int, default=1500, help="Maximum window size (samples).")
    parser.add_argument("--threshold", type=float, default=0.1, help="SNR threshold as fraction of peak (default: 0.1).")
    parser.add_argument("--output_dir", type=str, default="snr_results", help="Directory for SNR output.")
    parser.add_argument("--save_plot", action="store_true", help="Save SNR plot (requires matplotlib).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.subkeys is None:
        args.subkeys = [0, 1, 16, 32, 48, 63]

    print(f"Loading data from {args.data_path} (group={args.group})...")
    traces, labels, keys, nonces = load_h5_group(
        args.data_path, args.group, max_traces=args.max_traces
    )
    print(f"  Traces: {traces.shape}, Labels: {labels.shape}\n")

    # --- Compute SNR per subkey ------------------------------------------
    all_snr = {}
    for sk in args.subkeys:
        print(f"Computing SNR for subkey {sk}...")
        snr = compute_snr_for_subkey(traces, labels, keys, nonces, sk)
        all_snr[sk] = snr
        peak_val = snr.max()
        peak_pos = np.argmax(snr)
        print(f"  Peak SNR = {peak_val:.6f} at sample {peak_pos}")

    # --- Combined SNR (max across subkeys) -------------------------------
    snr_matrix = np.stack(list(all_snr.values()), axis=0)
    snr_combined = snr_matrix.max(axis=0)
    snr_mean = snr_matrix.mean(axis=0)

    print(f"\nCombined SNR: peak = {snr_combined.max():.6f} "
          f"at sample {np.argmax(snr_combined)}")

    # --- Select POI window -----------------------------------------------
    poi_start, poi_end = select_poi_window(
        snr_combined,
        margin=args.margin,
        min_window=args.min_window,
        max_window=args.max_window,
        threshold_ratio=args.threshold,
    )
    window_size = poi_end - poi_start
    print(f"\nSelected POI window: [{poi_start}, {poi_end}) "
          f"({window_size} samples)")

    # --- Save results ----------------------------------------------------
    results_path = os.path.join(args.output_dir, "snr_results.npz")
    np.savez(
        results_path,
        snr_per_subkey=snr_matrix,
        subkeys=np.array(args.subkeys),
        snr_combined=snr_combined,
        snr_mean=snr_mean,
        poi_start=poi_start,
        poi_end=poi_end,
    )
    print(f"SNR results saved to {results_path}")

    # Also save a simple text config for the training pipeline
    poi_config_path = os.path.join(args.output_dir, "poi_window.txt")
    with open(poi_config_path, "w") as f:
        f.write(f"{poi_start} {poi_end}\n")
    print(f"POI window config saved to {poi_config_path}")

    # --- Optional plot ---------------------------------------------------
    if args.save_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

            # Per-subkey SNR
            ax = axes[0]
            for sk in args.subkeys:
                ax.plot(all_snr[sk], label=f"Subkey {sk}", alpha=0.7, linewidth=0.8)
            ax.axvline(poi_start, color="red", linestyle="--", alpha=0.8, label="POI window")
            ax.axvline(poi_end, color="red", linestyle="--", alpha=0.8)
            ax.set_ylabel("SNR")
            ax.set_title("SNR per subkey")
            ax.legend(fontsize=8, ncol=3)
            ax.grid(True, alpha=0.3)

            # Combined SNR
            ax = axes[1]
            ax.plot(snr_combined, color="black", linewidth=1, label="Max across subkeys")
            ax.plot(snr_mean, color="gray", linewidth=0.8, alpha=0.7, label="Mean across subkeys")
            ax.axvline(poi_start, color="red", linestyle="--", alpha=0.8)
            ax.axvline(poi_end, color="red", linestyle="--", alpha=0.8)
            ax.axhspan(0, snr_combined.max() * args.threshold,
                       color="red", alpha=0.05, label=f"Below threshold ({args.threshold})")
            ax.set_xlabel("Sample index")
            ax.set_ylabel("SNR")
            ax.set_title("Combined SNR")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plot_path = os.path.join(args.output_dir, "snr_plot.png")
            plt.savefig(plot_path, dpi=150)
            print(f"SNR plot saved to {plot_path}")
            plt.close()
        except ImportError:
            print("  matplotlib not available — skipping plot.")

    # --- Summary ---------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Trace length:     {traces.shape[1]} samples")
    print(f"  POI window:       [{poi_start}, {poi_end})")
    print(f"  Window size:      {window_size} samples")
    print(f"  Reduction:        {traces.shape[1]} → {window_size} "
          f"({100*window_size/traces.shape[1]:.1f}% of original)")
    print(f"\nNext steps:")
    print(f"  python train.py --data_path {args.data_path} "
          f"--poi_start {poi_start} --poi_end {poi_end} --subkey 0")


if __name__ == "__main__":
    main()