#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
SRC=src

echo "=================================================="
echo "  Farm Classification — Experiment Pipeline"
echo "=================================================="

# Step 1: Build metadata
echo ""
echo "[Step 1/6] Building metadata CSV …"
python3 "$SRC/preprocessing.py"

# Step 2: Extract features
echo ""
echo "[Step 2/6] Extracting per-image features + temporal aggregation …"
python3 "$SRC/features.py"

# Step 3: Leakage checks (MUST RUN FIRST before trusting any model)
echo ""
echo "[Step 3/6] Running leakage diagnostics …"
python3 "$SRC/leakage_checks.py"

# Step 4: Classical baselines
echo ""
echo "[Step 4/6] Training classical baselines (LR, RF, HistGBM) …"
python3 "$SRC/train_baselines.py"

# Step 5: Temporal sequence models (GRU + Conv1D)
echo ""
echo "[Step 5/6] Training temporal sequence models …"
python3 "$SRC/train_sequence.py" --mode gru
python3 "$SRC/train_sequence.py" --mode conv1d

# Step 6: CNN+GRU (optional — uncomment after validating steps 3-5)
echo ""
echo "[Step 6/6] CNN+GRU (skipped by default — uncomment if justified)"
# python3 "$SRC/train_sequence.py" --mode cnn_gru

echo ""
echo "=================================================="
echo "  All experiments complete."
echo "  Results in: experiments/results/"
echo "=================================================="
