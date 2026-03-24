#!/usr/bin/env bash
# =============================================================================
# Full ASCON-128 Side-Channel Attack Pipeline
# =============================================================================
#
#  Step 1: SNR analysis → identifies POI window
#  Step 2: Train 128 CNN models (one per subkey) on the POI window
#  Step 3: Attack using trained models → recover full key
#
# Usage:
#   ./run_attack.sh --data /path/to/ascon_hw_unprotected.h5
#   ./run_attack.sh --data dataset.h5 --parallel 4
#   ./run_attack.sh --data dataset.h5 --skip_snr --poi_start 2000 --poi_end 2600
#   ./run_attack.sh --data dataset.h5 --skip_training  # reuse existing checkpoints
# =============================================================================

set -euo pipefail

# ---- Defaults ----
DATA=""
VARIANT="unprotected"
CKPT_DIR="checkpoints"
SNR_DIR="snr_results"
LOG_DIR="logs"
EPOCHS=100
BATCH_SIZE=128
LR="1e-3"
PATIENCE=15
PARALLEL=1
SKIP_SNR=false
SKIP_TRAINING=false
POI_START=""
POI_END=""
MAX_ATTACK_TRACES=""
OUTPUT="attack_results.npz"
TRAIN_GROUP="random_keys"
ATTACK_GROUP="fixed_keys"
SNR_MAX_TRACES=50000

# ---- Parse args ----
usage() {
    cat <<EOF
Usage: $0 --data PATH [OPTIONS]

Required:
  --data PATH               Path to ASCON HDF5 dataset

Options:
  --variant STR             'unprotected' or 'protected' (default: unprotected)
  --ckpt_dir PATH           Checkpoint directory (default: checkpoints)
  --epochs INT              Training epochs (default: 100)
  --batch_size INT          Batch size (default: 128)
  --lr FLOAT                Learning rate (default: 1e-3)
  --patience INT            Early stopping patience (default: 15)
  --parallel INT            Parallel training jobs (default: 1)
  --train_group STR         HDF5 group for training (default: random_keys)
  --attack_group STR        HDF5 group for attack (default: fixed_keys)
  --max_attack_traces INT   Limit attack traces
  --skip_snr                Skip SNR analysis, use --poi_start/--poi_end
  --skip_training           Skip training, use existing checkpoints
  --poi_start INT           Manual POI start (with --skip_snr)
  --poi_end INT             Manual POI end (with --skip_snr)
  --output PATH             Results file (default: attack_results.npz)
  -h, --help                Show this help
EOF
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data)               DATA="$2";               shift 2 ;;
        --variant)            VARIANT="$2";            shift 2 ;;
        --ckpt_dir)           CKPT_DIR="$2";           shift 2 ;;
        --epochs)             EPOCHS="$2";             shift 2 ;;
        --batch_size)         BATCH_SIZE="$2";         shift 2 ;;
        --lr)                 LR="$2";                 shift 2 ;;
        --patience)           PATIENCE="$2";           shift 2 ;;
        --parallel)           PARALLEL="$2";           shift 2 ;;
        --train_group)        TRAIN_GROUP="$2";        shift 2 ;;
        --attack_group)       ATTACK_GROUP="$2";       shift 2 ;;
        --max_attack_traces)  MAX_ATTACK_TRACES="$2";  shift 2 ;;
        --skip_snr)           SKIP_SNR=true;           shift ;;
        --skip_training)      SKIP_TRAINING=true;      shift ;;
        --poi_start)          POI_START="$2";          shift 2 ;;
        --poi_end)            POI_END="$2";            shift 2 ;;
        --output)             OUTPUT="$2";             shift 2 ;;
        -h|--help)            usage ;;
        *)                    echo "Unknown: $1"; usage ;;
    esac
done

[[ -z "$DATA" ]] && { echo "ERROR: --data is required."; usage; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$CKPT_DIR" "$SNR_DIR" "$LOG_DIR"

ts() { date "+%H:%M:%S"; }
sep() { echo ""; echo "$(printf '=%.0s' {1..60})"; echo "  $1"; echo "$(printf '=%.0s' {1..60})"; echo ""; }

# =============================================================================
# STEP 1: SNR Analysis
# =============================================================================
POI_FILE="${SNR_DIR}/poi_window.txt"

if [[ "$SKIP_SNR" == false ]]; then
    sep "STEP 1: SNR ANALYSIS"

    python "${SCRIPT_DIR}/snr_analysis.py" \
        --data_path "$DATA" \
        --group "fixed_keys" \
        --max_traces "$SNR_MAX_TRACES" \
        --output_dir "$SNR_DIR" \
        --save_plot \
        2>&1 | tee "${LOG_DIR}/snr.log"

    # Read the POI window
    read -r POI_START POI_END < "$POI_FILE"
    echo ""
    echo "POI window: [$POI_START, $POI_END)"
else
    if [[ -n "$POI_START" && -n "$POI_END" ]]; then
        echo "$POI_START $POI_END" > "$POI_FILE"
        echo "Using manual POI window: [$POI_START, $POI_END)"
    elif [[ -f "$POI_FILE" ]]; then
        read -r POI_START POI_END < "$POI_FILE"
        echo "Using existing POI window: [$POI_START, $POI_END)"
    else
        echo "No POI window specified. Training on full traces."
        POI_START=""
        POI_END=""
    fi
fi

# =============================================================================
# STEP 2: Training
# =============================================================================
train_subkey() {
    local sk="$1"
    local log_file="${LOG_DIR}/train_subkey_${sk}.log"

    if [[ -f "${CKPT_DIR}/ascon_cnn_subkey${sk}.pt" ]]; then
        echo "[$(ts)] Subkey ${sk}: checkpoint exists, skipping."
        return 0
    fi

    local POI_ARGS=""
    if [[ -n "$POI_START" && -n "$POI_END" ]]; then
        POI_ARGS="--poi_start $POI_START --poi_end $POI_END"
    fi

    echo "[$(ts)] Subkey ${sk}: training..."
    python "${SCRIPT_DIR}/train.py" \
        --data_path "$DATA" \
        --subkey "$sk" \
        --group "$TRAIN_GROUP" \
        --variant "$VARIANT" \
        $POI_ARGS \
        --output_dir "$CKPT_DIR" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --patience "$PATIENCE" \
        > "$log_file" 2>&1

    local st=$?
    if [[ $st -eq 0 ]]; then
        local acc
        acc=$(grep "Best val accuracy" "$log_file" | grep -oP '[0-9]+\.[0-9]+' || echo "?")
        echo "[$(ts)] Subkey ${sk}: DONE (val_acc=${acc})"
    else
        echo "[$(ts)] Subkey ${sk}: FAILED (see ${log_file})"
    fi
    return $st
}

if [[ "$SKIP_TRAINING" == false ]]; then
    sep "STEP 2: TRAINING (128 subkey models)"

    echo "  Data:       $DATA"
    echo "  Group:      $TRAIN_GROUP"
    echo "  Variant:    $VARIANT"
    echo "  POI:        [${POI_START:-full}, ${POI_END:-trace})"
    echo "  Epochs:     $EPOCHS"
    echo "  Parallel:   $PARALLEL"
    echo ""

    T_START=$(date +%s)
    FAILED=0

    if [[ "$PARALLEL" -le 1 ]]; then
        for sk in $(seq 0 127); do
            train_subkey "$sk" || FAILED=$((FAILED + 1))
        done
    else
        if command -v parallel &> /dev/null; then
            export -f train_subkey ts
            export DATA TRAIN_GROUP VARIANT POI_START POI_END CKPT_DIR EPOCHS BATCH_SIZE LR PATIENCE LOG_DIR SCRIPT_DIR
            seq 0 127 | parallel -j "$PARALLEL" --progress train_subkey {}
            FAILED=0
        else
            RUNNING=0
            for sk in $(seq 0 127); do
                train_subkey "$sk" &
                RUNNING=$((RUNNING + 1))
                if [[ $RUNNING -ge $PARALLEL ]]; then
                    wait -n || FAILED=$((FAILED + 1))
                    RUNNING=$((RUNNING - 1))
                fi
            done
            while [[ $RUNNING -gt 0 ]]; do
                wait -n || FAILED=$((FAILED + 1))
                RUNNING=$((RUNNING - 1))
            done
        fi
    fi

    T_END=$(date +%s)
    DT=$((T_END - T_START))
    N_CKPTS=$(find "$CKPT_DIR" -name "ascon_cnn_subkey*.pt" | wc -l)

    sep "TRAINING COMPLETE"
    echo "  Models: ${N_CKPTS}/128,  Failed: ${FAILED}"
    echo "  Time:   $((DT/3600))h $((DT%3600/60))m $((DT%60))s"

    if [[ $N_CKPTS -lt 128 ]]; then
        echo ""
        echo "  Missing subkeys:"
        for sk in $(seq 0 127); do
            [[ ! -f "${CKPT_DIR}/ascon_cnn_subkey${sk}.pt" ]] && echo -n " $sk"
        done
        echo ""
    fi
else
    N_CKPTS=$(find "$CKPT_DIR" -name "ascon_cnn_subkey*.pt" 2>/dev/null | wc -l)
    echo "Skipping training. Found ${N_CKPTS}/128 checkpoints."
fi

# =============================================================================
# STEP 3: Attack
# =============================================================================
sep "STEP 3: KEY RECOVERY"

echo "  Attack data:  $DATA"
echo "  Group:        $ATTACK_GROUP"
echo "  Checkpoints:  $CKPT_DIR (${N_CKPTS} models)"
echo ""

ATTACK_CMD=(
    python "${SCRIPT_DIR}/attack.py"
    --data_path "$DATA"
    --ckpt_dir "$CKPT_DIR"
    --group "$ATTACK_GROUP"
    --variant "$VARIANT"
    --full_key
    --batch_size "$BATCH_SIZE"
    --output "$OUTPUT"
)

[[ -n "$MAX_ATTACK_TRACES" ]]  && ATTACK_CMD+=(--max_traces "$MAX_ATTACK_TRACES")

A_START=$(date +%s)
"${ATTACK_CMD[@]}" 2>&1 | tee "${LOG_DIR}/attack.log"
A_STATUS=${PIPESTATUS[0]}
A_END=$(date +%s)
A_DT=$((A_END - A_START))

sep "DONE"
echo "  Attack: $([ $A_STATUS -eq 0 ] && echo 'SUCCESS' || echo 'FAILED')"
echo "  Time:   $((A_DT/60))m $((A_DT%60))s"
echo "  Output: $OUTPUT"
echo "  Logs:   $LOG_DIR/"

exit $A_STATUS