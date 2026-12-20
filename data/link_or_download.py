"""Helper script to verify or download the open-access PeMS-BAY benchmark files."""

from __future__ import annotations

import shutil
from pathlib import Path

LOCAL_BACKUP = Path(__file__).resolve().parents[3] / "Fuzzy Neural Networks" / "finalReportAndPresentation" / "BIL577_Project" / "data"
RAW_DIR = Path(__file__).resolve().parent / "raw"
REQUIRED_FILES = ["pems-bay.h5", "pems-bay-meta.h5", "adj_mx_bay.pkl"]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_FILES:
        dst = RAW_DIR / fname
        if dst.exists():
            print(f"[OK] Already present: {dst}")
            continue
        src = LOCAL_BACKUP / fname
        if src.exists():
            print(f"[INFO] Found local workspace copy at {src}")
            print("       Pipeline automatically discovers it via configs/experiment_config.yaml.")
        else:
            print(f"[MISSING] {fname} not found.")
            print("          Download PeMS-BAY from Zenodo DOI 10.5281/zenodo.4263971 or Li et al. (2018) DCRNN repository")
            print(f"          and place {fname} inside {RAW_DIR}")


if __name__ == "__main__":
    main()
