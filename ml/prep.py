"""Data loading, preprocessing helpers, and stratified split export for DigitVision."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils import Bunch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BATCH_CSV_PATH = DATA_DIR / "digits_batch.csv"
PIXEL_COLUMNS = [f"p{i}" for i in range(64)]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def scale_pixels(X: np.ndarray) -> np.ndarray:
    """Scale pixel intensities from [0, 16] to [0, 1] without distorting border variance."""
    return np.asarray(X, dtype=np.float64) / 16.0


def make_pixel_scaler() -> FunctionTransformer:
    """Create the shared FunctionTransformer used across training and inference pipelines."""
    return FunctionTransformer(scale_pixels, validate=False)


def load_and_split_digits(
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Bunch]:
    """Load sklearn digits dataset and perform a stratified train/test split."""
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=test_size,
        stratify=digits.target,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test, digits


def export_test_batch(
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_path: Path = BATCH_CSV_PATH,
) -> Path:
    """Export the held-out test set as CSV with columns p0..p63 and label."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(np.rint(X_test).astype(int), columns=PIXEL_COLUMNS)
    df["label"] = np.asarray(y_test, dtype=int)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    """Prepare the dataset split and write data/digits_batch.csv."""
    X_train, X_test, y_train, y_test, digits = load_and_split_digits()
    out_path = export_test_batch(X_test, y_test)
    print(f"Loaded digits dataset: {digits.data.shape[0]} samples, {digits.data.shape[1]} features")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Exported test batch CSV to: {out_path}")


if __name__ == "__main__":
    main()
