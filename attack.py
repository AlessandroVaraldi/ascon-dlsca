"""
Key recovery attack on ASCON-128 using trained CNN models.

Loads attack traces from the HDF5 dataset, runs inference for each subkey,
and accumulates log-likelihoods to determine the correct 3-bit keyguess.
Reconstructs the full 128-bit key from partial recoveries.

Usage:
    # Single subkey:
    python attack.py --data_path dataset.h5 --ckpt_dir checkpoints --subkey 0

    # Full key recovery:
    python attack.py --data_path dataset.h5 --ckpt_dir checkpoints --full_key

    # With known key for Guessing Entropy evaluation:
    python attack.py --data_path dataset.h5 --ckpt_dir checkpoints --full_key --evaluate
"""

import argparse
import os
import sys
import numpy as np
import h5py
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models import AsconCNN
from ascon_helper import intermediate_value, select_subkey, reg_size, dr, reg_num_0, reg_num_1

NUM_KEYGUESSES = 8


# ===========================================================================
# Data loading
# ===========================================================================
def load_attack_traces(h5_path, group="random_keys", max_traces=None):
    """Load attack traces + metadata from HDF5."""
    with h5py.File(h5_path, "r") as f:
        grp = f[group]
        n = grp["traces"].shape[0]
        if max_traces:
            n = min(n, max_traces)

        traces = grp["traces"][:n].astype(np.float32)
        meta = grp["metadata"][:n]
        keys = np.array([meta[i]["key"] for i in range(n)], dtype=np.uint8)
        nonces = np.array([meta[i]["nonce"] for i in range(n)], dtype=np.uint8)

    return traces, keys, nonces


# ===========================================================================
# Attack core
# ===========================================================================
def compute_hypothetical_labels(nonces, subkey):
    """Pre-compute intermediate values for all traces × all 8 keyguesses."""
    n = len(nonces)
    hyp = np.zeros((n, NUM_KEYGUESSES), dtype=np.int64)
    for i in range(n):
        tp = {
            "subkey": subkey,
            "nonce0": bytes(nonces[i, :8]),
            "nonce1": bytes(nonces[i, 8:16]),
        }
        for kg in range(NUM_KEYGUESSES):
            hyp[i, kg] = intermediate_value(kg, tp)
    return hyp


def attack_subkey(model, traces, nonces, subkey, device, batch_size=256,
                  max_traces=None, known_key=None):
    """
    Attack one subkey via log-likelihood accumulation.

    Returns:
        cum_scores: (N, 8) cumulative log-likelihoods
        correct_kg: int or None
        ranking:    (8,) final rank per keyguess
    """
    model.eval()
    n = len(traces) if max_traces is None else min(max_traces, len(traces))

    print(f"  Computing hypothetical labels...")
    hyp = compute_hypothetical_labels(nonces[:n], subkey)

    print(f"  CNN inference on {n} traces...")
    probs_list = []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            batch = torch.tensor(traces[s:e], dtype=torch.float32).to(device)
            logits = model(batch)
            probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
    all_probs = np.clip(np.concatenate(probs_list), 1e-7, 1 - 1e-7)
    log_probs = np.log(all_probs)  # (N, 2)

    # Accumulate
    cum_scores = np.zeros((n, NUM_KEYGUESSES))
    for kg in range(NUM_KEYGUESSES):
        per_trace = log_probs[np.arange(n), hyp[:, kg]]
        cum_scores[:, kg] = np.cumsum(per_trace)

    final = cum_scores[-1]
    ranking = NUM_KEYGUESSES - np.argsort(np.argsort(final))

    correct_kg = None
    if known_key is not None:
        correct_kg = select_subkey(subkey, known_key)
        print(f"  Correct kg: {correct_kg} ({correct_kg:03b}), "
              f"rank: {ranking[correct_kg]}/{NUM_KEYGUESSES}")

    best = np.argmax(final)
    print(f"  Best kg:    {best} ({best:03b}), score: {final[best]:.2f}")
    return cum_scores, correct_kg, ranking


def compute_guessing_entropy(cum_scores, correct_kg):
    """GE at each trace count: rank of correct keyguess."""
    n = cum_scores.shape[0]
    ge = np.zeros(n)
    for i in range(n):
        ge[i] = np.sum(cum_scores[i] >= cum_scores[i, correct_kg])
    return ge


# ===========================================================================
# Key reconstruction — soft marginalization
# ===========================================================================
def scores_to_probs(scores_8):
    """Convert raw log-likelihood scores (8,) to probabilities via softmax."""
    s = scores_8 - scores_8.max()  # numerical stability
    e = np.exp(s)
    return e / e.sum()


def marginalize_bit(probs_8, bit_position):
    """
    Marginalize P(bit_j = 1) from a distribution over 8 keyguess values.

    bit_position: 2 = MSB, 1 = middle, 0 = LSB of the 3-bit keyguess.

    P(bit_j = 1) = sum of probs for all kg where that bit is 1.
    """
    mask = np.array([(kg >> bit_position) & 1 for kg in range(NUM_KEYGUESSES)])
    return probs_8[mask == 1].sum()


def reconstruct_key_soft(subkey_scores):
    """
    Reconstruct 128-bit key using soft probability combination.

    Instead of majority voting (hard argmax per subkey), we:
    1. Convert each subkey's 8-way scores to probabilities (softmax)
    2. Marginalize to get P(key_bit = 1) for each of the 3 bit positions
    3. Combine independent estimates by summing log-probabilities
    4. Threshold at 0.5

    This is strictly better than majority voting because:
    - A confident subkey (sharp distribution) dominates over a noisy one
    - The full shape of the distribution is used, not just the peak

    Args:
        subkey_scores: dict mapping subkey_index -> np.array of shape (8,)
                       containing final cumulative log-likelihood scores.

    Returns:
        key_bytes:     16-byte recovered key
        bit_probs_h1:  (64,) P(bit=1) for each bit of key[0:8]
        bit_probs_h2:  (64,) P(bit=1) for each bit of key[8:16]
    """
    # Accumulators: log P(bit_p = 1) and log P(bit_p = 0) for each key bit
    log_p1_h1 = np.zeros(64)   # log P(key_h1[p] = 1)
    log_p0_h1 = np.zeros(64)   # log P(key_h1[p] = 0)
    log_p1_xor = np.zeros(64)  # log P(key_h1[p] XOR key_h2[p] = 1)
    log_p0_xor = np.zeros(64)  # log P(key_h1[p] XOR key_h2[p] = 0)
    has_votes_h1 = np.zeros(64, dtype=bool)
    has_votes_xor = np.zeros(64, dtype=bool)

    for sk, scores in subkey_scores.items():
        probs = scores_to_probs(scores)

        if sk < reg_size:
            # Subkey sk contributes to 3 positions of key_h1
            # bit 2 (MSB) -> key_h1[sk]
            # bit 1       -> key_h1[(sk + dr[4][0]) % 64]
            # bit 0 (LSB) -> key_h1[(sk + dr[4][1]) % 64]
            bit_positions = [
                (sk % 64,                        2),
                ((sk + dr[reg_num_0][0]) % 64,   1),
                ((sk + dr[reg_num_0][1]) % 64,   0),
            ]
            for pos, bit_idx in bit_positions:
                p1 = np.clip(marginalize_bit(probs, bit_idx), 1e-12, 1 - 1e-12)
                log_p1_h1[pos] += np.log(p1)
                log_p0_h1[pos] += np.log(1 - p1)
                has_votes_h1[pos] = True
        else:
            # Subkey sk contributes to 3 positions of key_h1 XOR key_h2
            bit_positions = [
                (sk % 64,                        2),
                ((sk + dr[reg_num_1][0]) % 64,   1),
                ((sk + dr[reg_num_1][1]) % 64,   0),
            ]
            for pos, bit_idx in bit_positions:
                p1 = np.clip(marginalize_bit(probs, bit_idx), 1e-12, 1 - 1e-12)
                log_p1_xor[pos] += np.log(p1)
                log_p0_xor[pos] += np.log(1 - p1)
                has_votes_xor[pos] = True

    # --- Determine key_h1 bits ---
    # P(bit=1) = softmax(log_p1, log_p0)[1]
    bit_probs_h1 = np.zeros(64)
    key_h1_bits = np.zeros(64, dtype=np.uint8)
    for i in range(64):
        if has_votes_h1[i]:
            # log P(1) vs log P(0) -> P(1) = sigmoid(log_p1 - log_p0)
            logit = log_p1_h1[i] - log_p0_h1[i]
            bit_probs_h1[i] = 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))
        else:
            bit_probs_h1[i] = 0.5  # no information
        key_h1_bits[i] = 1 if bit_probs_h1[i] > 0.5 else 0

    # --- Determine key_h2 bits ---
    bit_probs_xor = np.zeros(64)
    bit_probs_h2 = np.zeros(64)
    key_h2_bits = np.zeros(64, dtype=np.uint8)
    for i in range(64):
        if has_votes_xor[i]:
            logit = log_p1_xor[i] - log_p0_xor[i]
            bit_probs_xor[i] = 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))
        else:
            bit_probs_xor[i] = 0.5
        # xor_bit most likely value
        xor_bit = 1 if bit_probs_xor[i] > 0.5 else 0
        key_h2_bits[i] = xor_bit ^ key_h1_bits[i]
        # Propagated confidence for h2
        bit_probs_h2[i] = bit_probs_xor[i] if xor_bit == 1 else (1 - bit_probs_xor[i])

    def bits_to_bytes(bits):
        result = bytearray(8)
        for i in range(64):
            result[i // 8] |= int(bits[i]) << (7 - i % 8)
        return bytes(result)

    full_key = bits_to_bytes(key_h1_bits) + bits_to_bytes(key_h2_bits)
    return full_key, bit_probs_h1, bit_probs_h2


# ===========================================================================
# Main
# ===========================================================================
def run_attack(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # --- Load attack traces ----------------------------------------------
    print(f"Loading attack traces from group '{args.group}'...")
    raw_traces, keys, nonces = load_attack_traces(
        args.data_path, group=args.group, max_traces=args.max_traces
    )
    print(f"  Raw traces: {raw_traces.shape}\n")

    # Known key: in fixed_keys group, all traces share the same key.
    # Extract it directly from the dataset for evaluation.
    known_key = bytes(keys[0])
    # Verify all keys are identical (sanity check)
    if not all(np.array_equal(keys[0], keys[i]) for i in range(min(100, len(keys)))):
        print("WARNING: keys are not all identical — are you using random_keys?")
        print("         Attack requires fixed_keys for log-likelihood accumulation.")
    print(f"Target key (from dataset): {known_key.hex()}\n")

    # Subkey range
    subkey_range = range(128) if args.full_key else [args.subkey]

    subkey_scores = {}    # sk -> final scores array (8,) for soft reconstruction
    subkey_results = {}   # sk -> best keyguess (int) for display
    ge_results = {}

    for sk in subkey_range:
        print(f"\n{'='*50}")
        print(f"Subkey {sk}")
        print(f"{'='*50}")

        ckpt_path = os.path.join(args.ckpt_dir, f"ascon_cnn_subkey{sk}.pt")
        if not os.path.exists(ckpt_path):
            print(f"  [SKIP] No checkpoint: {ckpt_path}")
            continue

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        poi_start = ckpt.get("poi_start")
        poi_end = ckpt.get("poi_end")
        trace_len = ckpt.get("trace_len", raw_traces.shape[1])

        # Apply POI window
        if poi_start is not None and poi_end is not None:
            traces_windowed = raw_traces[:, poi_start:poi_end]
        else:
            traces_windowed = raw_traces

        # Normalize using saved stats
        norm_path = os.path.join(args.ckpt_dir, f"norm_stats_subkey{sk}.npz")
        if os.path.exists(norm_path):
            stats = np.load(norm_path)
            traces_norm = (traces_windowed - stats["mean"]) / (stats["std"] + 1e-8)
        else:
            m = traces_windowed.mean(axis=0)
            s = traces_windowed.std(axis=0) + 1e-8
            traces_norm = (traces_windowed - m) / s

        # Load model
        model = AsconCNN(
            trace_len=traces_norm.shape[1],
            variant=ckpt.get("variant", args.variant),
            num_classes=2,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded model (epoch {ckpt['epoch']}, val_acc {ckpt['val_acc']:.4f}, "
              f"trace_len={traces_norm.shape[1]})")

        cum_scores, correct_kg, ranking = attack_subkey(
            model, traces_norm, nonces, sk, device,
            batch_size=args.batch_size,
            max_traces=args.max_traces,
            known_key=known_key,
        )

        final_scores = cum_scores[-1]  # (8,)
        subkey_scores[sk] = final_scores
        subkey_results[sk] = int(np.argmax(final_scores))

        if correct_kg is not None:
            ge_results[sk] = compute_guessing_entropy(cum_scores, correct_kg)

    # --- Full key reconstruction -----------------------------------------
    if args.full_key and len(subkey_scores) >= 64:
        print(f"\n{'='*60}")
        print("KEY RECONSTRUCTION (soft marginalization)")
        print(f"{'='*60}")

        recovered, probs_h1, probs_h2 = reconstruct_key_soft(subkey_scores)
        print(f"\nRecovered key: {recovered.hex()}")

        # Confidence report
        all_probs = np.concatenate([probs_h1, probs_h2])
        confidence = np.abs(all_probs - 0.5) * 2  # 0 = uncertain, 1 = certain
        n_confident = np.sum(confidence > 0.8)
        n_uncertain = np.sum(confidence < 0.3)
        avg_conf = confidence.mean()
        min_conf_bit = np.argmin(confidence)
        print(f"\nBit confidence:")
        print(f"  Average:    {avg_conf:.2%}")
        print(f"  High (>80%): {n_confident}/128 bits")
        print(f"  Low  (<30%): {n_uncertain}/128 bits")
        print(f"  Weakest:    bit {min_conf_bit} ({confidence[min_conf_bit]:.2%})")

        if known_key:
            print(f"\nExpected key:  {known_key.hex()}")
            rec_bits = np.unpackbits(np.frombuffer(recovered, dtype=np.uint8))
            true_bits = np.unpackbits(np.frombuffer(known_key, dtype=np.uint8))
            bit_acc = np.mean(rec_bits == true_bits)
            print(f"Match: {'YES' if recovered == known_key else 'NO'}")
            print(f"Bit accuracy: {bit_acc:.2%} ({int(bit_acc*128)}/128)")

            # Show which bits are wrong and their confidence
            wrong_bits = np.where(rec_bits != true_bits)[0]
            if len(wrong_bits) > 0:
                print(f"\nWrong bits ({len(wrong_bits)}):")
                for wb in wrong_bits:
                    c = confidence[wb] if wb < 128 else 0
                    print(f"  bit {wb:3d}: predicted {rec_bits[wb]}, "
                          f"actual {true_bits[wb]}, confidence {c:.2%}")

    # --- GE summary ------------------------------------------------------
    if ge_results:
        print(f"\n{'='*60}")
        print("GUESSING ENTROPY")
        print(f"{'='*60}")
        for sk in sorted(ge_results):
            ge = ge_results[sk]
            final_ge = ge[-1]
            ge1_idx = np.argmax(ge <= 1.0)
            ge1 = ge1_idx + 1 if ge[ge1_idx] <= 1.0 else ">all"
            print(f"  Subkey {sk:3d}: final GE={final_ge:.1f}, GE=1 @ {ge1} traces")

    # --- Save ------------------------------------------------------------
    if args.output:
        save_dict = {"subkey_results": subkey_results}
        # Save full score arrays for potential reanalysis
        if subkey_scores:
            scores_array = np.full((128, 8), np.nan)
            for sk, sc in subkey_scores.items():
                scores_array[sk] = sc
            save_dict["subkey_scores"] = scores_array
        if ge_results:
            save_dict["ge"] = {str(k): v for k, v in ge_results.items()}
        if args.full_key and len(subkey_scores) >= 64:
            save_dict["recovered_key"] = recovered.hex()
            save_dict["bit_probs_h1"] = probs_h1
            save_dict["bit_probs_h2"] = probs_h2
        np.savez(args.output, **save_dict)
        print(f"\nResults saved to {args.output}")


def main():
    p = argparse.ArgumentParser(description="ASCON-128 key recovery attack.")
    p.add_argument("--data_path", required=True)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--subkey", type=int, default=0)
    p.add_argument("--full_key", action="store_true")
    p.add_argument("--group", default="fixed_keys",  help="HDF5 group for attack traces (default: fixed_keys).")
    p.add_argument("--variant", default="unprotected")
    p.add_argument("--max_traces", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    run_attack(args)


if __name__ == "__main__":
    main()