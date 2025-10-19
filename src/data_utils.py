"""
data_utils.py
----------------
Basic data loading and cleaning utilities for the Snaphomz trial assignment.

Author: Sai
Phase: 1 - Setup and Data Cleaning
"""

import os
import pandas as pd
import numpy as np


# =========================
# Configuration
# =========================
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def ensure_data_dir():
    """Ensure that the /data directory exists."""
    os.makedirs(DATA_DIR, exist_ok=True)


# =========================
# Data Loading
# =========================
def load_raw(path: str = None) -> pd.DataFrame:
    """
    Load CSV data from the given path, or default to /data/listings_sample.csv.
    """
    if path is None:
        path = os.path.join(DATA_DIR, "listings_sample.csv")

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    return df


def quick_inspect(df: pd.DataFrame, n: int = 5) -> None:
    """
    Print a quick summary of the dataset.
    """
    print("\n===== Quick Inspect =====")
    print(f"Rows: {len(df)}")
    print("\nColumns and types:")
    print(df.dtypes)
    print("\nSample rows:")
    print(df.head(n))
    print("\nNull values per column:")
    print(df.isnull().sum())
    print("=========================\n")


# =========================
# Cleaning Helpers
# =========================
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names: lowercase, underscores instead of spaces.
    """
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def coerce_numeric(df: pd.DataFrame, cols):
    """
    Convert given columns to numeric, coercing invalids to NaN.
    """
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def compute_price_per_sqft(df: pd.DataFrame, price_col="price", sqft_col="sqft"):
    """
    Compute price_per_sqft safely (avoid divide-by-zero).
    """
    df = df.copy()
    df["price_per_sqft"] = np.nan
    mask = (
        df.get(price_col).notnull()
        & df.get(sqft_col).notnull()
        & (df[sqft_col] > 0)
    )
    df.loc[mask, "price_per_sqft"] = df.loc[mask, price_col] / df.loc[mask, sqft_col]
    return df


def basic_missing_value_strategy(df: pd.DataFrame):
    """
    Handle missing values conservatively.
    - Drop rows missing price
    - Fill missing beds/baths with median
    - Replace missing remarks with empty string
    """
    df = df.copy()

    # Drop rows missing price
    if "price" in df.columns:
        before = len(df)
        df = df[df["price"].notnull()].reset_index(drop=True)
        after = len(df)
        print(f"Dropped {before - after} rows with missing price.")

    # Fill beds and baths with median
    for col in ["beds", "baths"]:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Fill remarks
    if "remarks" in df.columns:
        df["remarks"] = df["remarks"].fillna("").astype(str)

    return df


def drop_duplicates(df: pd.DataFrame, subset=None):
    """
    Drop duplicate rows or based on a subset of columns.
    """
    before = len(df)
    df = df.drop_duplicates(subset=subset)
    after = len(df)
    print(f"Dropped {before - after} duplicate rows.")
    return df


def clip_outliers_price_per_sqft(df: pd.DataFrame, low_q=0.01, high_q=0.99):
    """
    Clip price_per_sqft outliers between quantiles.
    """
    df = df.copy()
    if "price_per_sqft" not in df.columns:
        return df

    valid = df["price_per_sqft"].dropna()
    if len(valid) < 10:
        print("Not enough data to clip outliers.")
        return df

    low, high = valid.quantile(low_q), valid.quantile(high_q)
    df["price_per_sqft_clipped"] = df["price_per_sqft"].clip(lower=low, upper=high)
    print(f"Clipped price_per_sqft to [{low:.2f}, {high:.2f}] range.")
    return df


def save_clean(df: pd.DataFrame, filename="cleaned_listings.csv"):
    """
    Save cleaned dataframe to /data folder.
    """
    out_path = os.path.join(DATA_DIR, filename)
    df.to_csv(out_path, index=False)
    print(f"✅ Saved cleaned data to: {out_path}")
    return out_path


# =========================
# Main Cleaning Pipeline
# =========================
def run_clean_pipeline(path: str = None):
    """
    Run full data cleaning pipeline:
      1. Load raw CSV
      2. Standardize columns
      3. Coerce numeric types
      4. Handle missing values
      5. Compute price_per_sqft
      6. Drop duplicates
      7. Clip outliers
      8. Save cleaned CSV
    """
    ensure_data_dir()
    df = load_raw(path)
    quick_inspect(df)

    df = standardize_columns(df)
    df = coerce_numeric(df, ["price", "sqft", "beds", "baths"])
    df = basic_missing_value_strategy(df)
    df = compute_price_per_sqft(df)
    df = drop_duplicates(df)
    df = clip_outliers_price_per_sqft(df)
    save_clean(df)

    print("✅ Data cleaning complete.")
    return df


# =========================
# CLI Entry Point
# =========================
if __name__ == "__main__":
    run_clean_pipeline()