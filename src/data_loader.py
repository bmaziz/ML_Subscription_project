"""Data loading, target inference, and initial cleaning utilities."""

from pathlib import Path
import pandas as pd

from src.config import DATA_PATH, ID_COL, TARGET_COL


def load_raw_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset from disk."""
    return pd.read_csv(path)


def infer_target_column(df: pd.DataFrame) -> str:
    """Infer the binary subscription target column from the dataset.

    In `WA_Fn-UseC_-Telco-Customer-Churn.csv`, the column `Churn` ('Yes'/'No')
    represents whether a subscriber cancels or retains their subscription.
    """
    candidates = [col for col in df.columns if col.lower() in {"churn", "subscription", "subscribed", "target"}]
    if candidates:
        return candidates[0]
    if TARGET_COL in df.columns:
        return TARGET_COL
    raise ValueError("Could not infer target column from dataset columns.")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw dataset types and formatting without leaking test statistics.

    - Converts `TotalCharges` from string/whitespace to numeric (NaN for blanks).
    - Maps `SeniorCitizen` (0/1) to 'No'/'Yes' for consistent categorical handling.
    - Removes exact duplicate rows if any exist.
    """
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    if pd.api.types.is_numeric_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def get_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and binary encoded target y (0='No', 1='Yes')."""
    target_col = infer_target_column(df)
    drop_cols = [col for col in (ID_COL, target_col) if col in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_col].map({"No": 0, "Yes": 1}).astype(int)
    return X, y
