#!/usr/bin/env bash
# End-to-end one-command reproduction script for BIL539 Term Project (v1.0)
set -euo pipefail

SEEDS="42,123,2026"
GAMMA="1.40"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds) SEEDS="$2"; shift 2 ;;
    --gamma) GAMMA="$2"; shift 2 ;;
    *) shift ;;
  esac
done

echo "[1/4] Verifying graph admissibility and exact routing optimality..."
python tests/test_routing_optimality.py

echo "[2/4] Running multi-seed benchmark (seeds=${SEEDS}, gamma=${GAMMA})..."
python scripts/run_full_pipeline.py --seeds "${SEEDS}" --gamma "${GAMMA}"

echo "[3/4] Generating interactive Folium/OSM route comparison demo..."
python src/demo/generate_demo.py

echo "[4/4] Generating publication-grade figures (PNG + PDF)..."
python src/demo/generate_figures.py

echo "[ALL DONE] Artifacts saved under results/"
