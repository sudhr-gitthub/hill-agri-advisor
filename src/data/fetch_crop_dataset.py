"""Fetch and validate the Kaggle Crop Recommendation Dataset (Atharva Ingle)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd
import requests

import config

MIRROR_URLS: list[str] = [
    "https://raw.githubusercontent.com/PAIshanMadusha/crop-recommendation-model/main/dataset/Crop_recommendation.csv",
    "https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv",
    "https://raw.githubusercontent.com/prasad-chavan/Crop-Recommendation-System/master/Crop_recommendation.csv",
]

EXPECTED_COLS: list[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
    "label",
]


def validate_crop_dataframe(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate schema, row count (2200), 22 crops x 100 rows, and zero nulls."""
    if list(df.columns) != EXPECTED_COLS:
        return False, f"Unexpected columns: {list(df.columns)}"
    if len(df) != 2200:
        return False, f"Expected 2200 rows, got {len(df)}"
    if df.isna().any().any():
        return False, f"Dataset contains nulls:\n{df.isna().sum()}"
    counts = df["label"].value_counts()
    if len(counts) != 22 or not (counts == 100).all():
        return False, f"Expected 22 crops with 100 rows each, got {len(counts)} crops"
    return True, "Valid: 2200 rows, 22 crops x 100 rows, 0 nulls."


def _try_download_mirror(url: str, dest: Path) -> bool:
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        df = pd.read_csv(dest)
        ok, msg = validate_crop_dataframe(df)
        if ok:
            print(f"[OK] Downloaded and validated from {url}")
            return True
        print(f"[WARN] Mirror {url} failed validation: {msg}")
        dest.unlink(missing_ok=True)
        return False
    except Exception as exc:
        print(f"[WARN] Mirror {url} failed: {exc}")
        dest.unlink(missing_ok=True)
        return False


def _try_kaggle_cli(dest: Path) -> bool:
    if shutil.which("kaggle") is None:
        return False
    try:
        proc = subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "atharvaingle/crop-recommendation-dataset",
                "-p",
                str(dest.parent),
                "--unzip",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0 and dest.exists():
            df = pd.read_csv(dest)
            ok, _ = validate_crop_dataframe(df)
            return ok
    except Exception:
        return False
    return False


def _record_user_need() -> None:
    needs_path = config.DOCS_DIR / "NEEDS_FROM_USER.md"
    needs_path.parent.mkdir(parents=True, exist_ok=True)
    msg = (
        "## Crop Recommendation Dataset\n"
        "Download `Crop_recommendation.csv` from Kaggle "
        "(https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) "
        "and put it at `data/raw/Crop_recommendation.csv`.\n\n"
    )
    existing = (
        needs_path.read_text(encoding="utf-8") if needs_path.exists() else "# Needs From User\n\n"
    )
    if "Crop_recommendation.csv" not in existing:
        needs_path.write_text(existing + msg, encoding="utf-8")


def fetch_crop_dataset(dest: Path = config.CROP_RAW_CSV) -> bool:
    """Ensure Crop_recommendation.csv is present and valid at dest."""
    if dest.exists():
        df = pd.read_csv(dest)
        ok, msg = validate_crop_dataframe(df)
        if ok:
            print(f"[CACHED] {dest} — {msg}")
            return True
        print(f"[WARN] Existing {dest} invalid ({msg}); re-downloading.")

    for url in MIRROR_URLS:
        if _try_download_mirror(url, dest):
            return True

    if _try_kaggle_cli(dest):
        print(f"[OK] Downloaded via kaggle CLI to {dest}")
        return True

    _record_user_need()
    print("[FAIL] Could not download Crop_recommendation.csv; logged in docs/NEEDS_FROM_USER.md")
    return False


def main() -> int:
    ok = fetch_crop_dataset()
    if ok:
        df = pd.read_csv(config.CROP_RAW_CSV)
        print(
            f"Summary: shape={df.shape}, crops={df['label'].nunique()}, nulls={int(df.isna().sum().sum())}"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
