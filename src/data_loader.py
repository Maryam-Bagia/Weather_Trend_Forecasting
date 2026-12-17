"""Dataset discovery, validation, and download helpers for Global Weather Repository."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, RAW_CSV_CANDIDATES, REQUIRED_RAW_COLUMNS, ensure_directories

logger = logging.getLogger(__name__)


def find_dataset_path() -> Path | None:
    """Return the first existing non-empty raw dataset path, or None if not found."""
    for candidate in RAW_CSV_CANDIDATES:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate that the loaded DataFrame is non-empty and contains required schema columns."""
    if df is None or df.empty:
        raise ValueError("Loaded weather dataset is empty.")
    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")


def download_dataset(target_path: Path | None = None) -> Path:
    """Download GlobalWeatherRepository.csv into data/ using KaggleHub or fallback mirror."""
    ensure_directories()
    destination = target_path or (DATA_DIR / "GlobalWeatherRepository.csv")

    if destination.exists() and destination.stat().st_size > 100_000:
        return destination

    # Attempt 1: kagglehub (requires valid Kaggle dataset version / credentials)
    try:
        import kagglehub

        downloaded_dir = Path(kagglehub.dataset_download("nelgiriyewithana/global-weather-repository"))
        csv_files = list(downloaded_dir.glob("*.csv"))
        if csv_files and csv_files[0].stat().st_size > 100_000:
            shutil.copy2(csv_files[0], destination)
            return destination
    except Exception as exc:
        logger.warning("KaggleHub download did not yield a complete CSV (%s); trying fallback mirror.", exc)

    # Attempt 2: git sparse-checkout from public academic mirror
    mirror_repo = "https://github.com/aaneloy/FRE521D-Winter2026-UBC.git"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "repo"
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", mirror_repo, str(tmp_path)],
            check=True,
        )
        subprocess.run(["git", "-C", str(tmp_path), "sparse-checkout", "set", "Datasets"], check=True)
        mirror_csv = tmp_path / "Datasets" / "GlobalWeatherRepository.csv"
        if mirror_csv.exists():
            shutil.copy2(mirror_csv, destination)
            return destination

    raise FileNotFoundError(
        "Could not locate or download GlobalWeatherRepository.csv. "
        "Please download it from Kaggle "
        "(https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) "
        f"and place it at: {destination}"
    )


def load_raw_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw Global Weather Repository CSV into a DataFrame and validate schema."""
    resolved = Path(path) if path is not None else find_dataset_path()
    if resolved is None:
        resolved = download_dataset()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    df = pd.read_csv(resolved)
    validate_raw_schema(df)
    return df
