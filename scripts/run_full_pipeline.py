"""One-command end-to-end execution script for the BIL539 Dynamic Traffic-Aware Route Optimization pipeline."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import yaml

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
warnings.filterwarnings("ignore", message=".*eval_set.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import load_and_prepare_dataset
from src.evaluation.benchmark import run_full_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full BIL539 PeMS-BAY Traffic-Aware Route Optimization benchmark.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml", help="Path to YAML config.")
    parser.add_argument("--seeds", type=str, default=None, help="Optional comma-separated override seeds, e.g. 42,123,2026")
    parser.add_argument("--gamma", type=float, default=None, help="Optional elliptical pruning slack override.")
    args = parser.parse_args()

    cfg_path = (REPO_ROOT / args.config).resolve()
    with open(cfg_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    if args.seeds:
        cfg["project"]["seeds"] = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.gamma is not None:
        cfg["routing"]["elliptical_gamma"] = float(args.gamma)

    print("=" * 72)
    print("BIL539 Dynamic Traffic-Aware Route Optimization — Reproducible v1.0 Run")
    print(f"Seeds: {cfg['project']['seeds']} | Elliptical gamma: {cfg['routing']['elliptical_gamma']}")
    print("=" * 72)

    ds = load_and_prepare_dataset(cfg, REPO_ROOT, save_cache=True)
    results_dir = REPO_ROOT / "results"
    run_full_benchmark(ds, cfg, results_dir)


if __name__ == "__main__":
    main()
