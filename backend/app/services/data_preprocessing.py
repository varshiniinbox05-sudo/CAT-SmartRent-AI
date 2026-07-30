"""
CAT SmartRent AI — Data Preprocessing Service
File: backend/app/services/data_preprocessing.py

Public API (DO NOT rename — downstream services import this):
    load_and_preprocess_data() -> pd.DataFrame

What this module does:
1. Embeds the 7-row seed dataset (from hackathon problem statement).
2. Generates 40-50 synthetic rows with realistic variation AND deliberate
   anomalies (idle-heavy, unassigned, unusually long rentals).
3. Cleans the combined DataFrame:
   - Converts date columns to datetime.
   - Preserves NaN in site_id / last_operator_id (needed downstream).
   - Adds `is_unassigned` derived flag.
   - Adds `utilization_ratio` with safe divide-by-zero handling.
4. Saves the result to backend/app/data/rental_data.csv.
5. Returns the final DataFrame.
"""

from __future__ import annotations

import os
import random
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# This file lives at backend/app/services/data_preprocessing.py
_SERVICES_DIR = Path(__file__).resolve().parent          # backend/app/services/
_APP_DIR = _SERVICES_DIR.parent                          # backend/app/
_DATA_DIR = _APP_DIR / "data"
_CSV_PATH = _DATA_DIR / "rental_data.csv"

# ---------------------------------------------------------------------------
# Seed dataset (verbatim from hackathon problem statement)
# ---------------------------------------------------------------------------

_SEED_CSV = """equipment_id,type,site_id,check_in_date,check_out_date,engine_hours_per_day,idle_hours_per_day,rental_days,last_operator_id
EQX1001,Excavator,S003,2025-04-01,2025-04-16,1.5,10,15,OP101
EQX1002,Crane,NULL,2025-03-10,2025-03-30,0,11,20,NULL
EQX1003,Bulldozer,S002,2025-02-15,2025-03-11,7.5,0.5,25,OP203
EQX1004,Excavator,S004,2025-05-05,2025-05-15,2,9,10,OP106
EQX1005,Bulldozer,S006,2025-01-01,2025-01-31,8,0,30,OP301
EQX1006,Grader,S001,2025-04-05,2025-04-23,3,6,18,OP114
EQX1007,Excavator,NULL,2025-03-20,2025-04-01,0,12,12,NULL
"""

# ---------------------------------------------------------------------------
# Constants for synthetic generation
# ---------------------------------------------------------------------------

_TYPES = ["Excavator", "Crane", "Bulldozer", "Grader"]
_SITES = ["S001", "S002", "S003", "S004", "S005", "S006"]
_OPERATORS = [
    "OP101", "OP102", "OP103", "OP104", "OP105",
    "OP106", "OP107", "OP108", "OP109", "OP110",
    "OP201", "OP202", "OP203", "OP204",
    "OP301", "OP302",
]

# Date range: 2025-01-01 to 2025-07-15
_DATE_START = pd.Timestamp("2025-01-01")
_DATE_END = pd.Timestamp("2025-07-15")


def _random_date(rng: np.random.Generator) -> pd.Timestamp:
    """Return a random date within the allowed range."""
    delta_days = int((_DATE_END - _DATE_START).days)
    return _DATE_START + pd.Timedelta(days=int(rng.integers(0, delta_days)))


def _generate_synthetic_records(
    n: int = 45,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate n synthetic equipment records with realistic variation.

    Deliberate anomalies included:
    - ~15 % idle-heavy  : idle_hours >> engine_hours (utilization near 0)
    - ~12 % unassigned  : site_id and/or last_operator_id is NaN
    - ~10 % long rental : rental_days > 60
    """
    rng = np.random.default_rng(seed)
    records: list[dict] = []

    for i in range(n):
        eq_id = f"EQS{2000 + i:04d}"
        eq_type = rng.choice(_TYPES)

        # --- Anomaly flags ---
        is_idle_heavy = rng.random() < 0.15
        is_unassigned = rng.random() < 0.12
        is_long_rental = rng.random() < 0.10

        # --- Site & operator ---
        site_id = None if is_unassigned else rng.choice(_SITES)
        last_operator_id = None if is_unassigned else rng.choice(_OPERATORS)

        # --- Dates ---
        check_in = _random_date(rng)
        if is_long_rental:
            rental_days = int(rng.integers(65, 120))
        else:
            rental_days = int(rng.integers(5, 45))
        check_out = check_in + pd.Timedelta(days=rental_days)
        # Clamp check_out to end of dataset range (allow some overflow for realism)
        if check_out > _DATE_END + pd.Timedelta(days=30):
            check_out = _DATE_END + pd.Timedelta(days=int(rng.integers(0, 15)))
            rental_days = int((check_out - check_in).days)

        # --- Hours ---
        if is_idle_heavy:
            engine_hours = round(float(rng.uniform(0.0, 1.5)), 2)
            idle_hours = round(float(rng.uniform(8.0, 14.0)), 2)
        else:
            engine_hours = round(float(rng.uniform(2.0, 10.0)), 2)
            idle_hours = round(float(rng.uniform(0.0, 5.0)), 2)

        records.append(
            {
                "equipment_id": eq_id,
                "type": eq_type,
                "site_id": site_id,
                "check_in_date": check_in.strftime("%Y-%m-%d"),
                "check_out_date": check_out.strftime("%Y-%m-%d"),
                "engine_hours_per_day": engine_hours,
                "idle_hours_per_day": idle_hours,
                "rental_days": rental_days,
                "last_operator_id": last_operator_id,
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Core preprocessing helpers
# ---------------------------------------------------------------------------

def _load_seed() -> pd.DataFrame:
    """Parse the embedded seed CSV, handling 'NULL' strings as NaN."""
    df = pd.read_csv(StringIO(_SEED_CSV), na_values=["NULL"])
    return df


def _convert_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date string columns to pandas datetime (date-only)."""
    for col in ("check_in_date", "check_out_date"):
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce")
    return df


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_unassigned and utilization_ratio columns."""

    # is_unassigned: True when site_id OR last_operator_id is missing
    df["is_unassigned"] = df["site_id"].isna() | df["last_operator_id"].isna()

    # utilization_ratio = engine / (engine + idle), safe divide-by-zero → 0
    total = df["engine_hours_per_day"] + df["idle_hours_per_day"]
    df["utilization_ratio"] = np.where(
        total == 0,
        0.0,
        df["engine_hours_per_day"] / total,
    )
    df["utilization_ratio"] = df["utilization_ratio"].round(4)

    return df


def _save_csv(df: pd.DataFrame) -> None:
    """Persist the processed DataFrame to rental_data.csv."""
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(_CSV_PATH, index=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_preprocess_data() -> pd.DataFrame:
    """
    Load, clean, enrich, and return the full equipment rental DataFrame.

    Returns
    -------
    pd.DataFrame
        Combined seed + synthetic data with derived columns.
        Saved to backend/app/data/rental_data.csv as a side-effect.

    Notes
    -----
    - NaN preserved in `site_id` and `last_operator_id` (downstream anomaly
      detection and alert services depend on these being real NaN, not filled).
    - Safe to call multiple times; CSV is overwritten each call.
    """
    # 1. Load seed data
    seed_df = _load_seed()

    # 2. Generate synthetic records
    synthetic_df = _generate_synthetic_records(n=45, seed=42)

    # 3. Combine
    df = pd.concat([seed_df, synthetic_df], ignore_index=True)

    # 4. Parse dates
    df = _convert_dates(df)

    # 5. Ensure numeric types (synthetic already numeric, seed parsed from CSV)
    df["engine_hours_per_day"] = pd.to_numeric(
        df["engine_hours_per_day"], errors="coerce"
    )
    df["idle_hours_per_day"] = pd.to_numeric(
        df["idle_hours_per_day"], errors="coerce"
    )
    df["rental_days"] = pd.to_numeric(df["rental_days"], errors="coerce")

    # 6. Derived columns (NaN preserved in site_id / last_operator_id)
    df = _add_derived_columns(df)

    # 7. Save combined dataset
    _save_csv(df)

    return df


# ---------------------------------------------------------------------------
# Standalone test block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("CAT SmartRent AI — Data Preprocessing")
    print("=" * 60)

    df = load_and_preprocess_data()

    print(f"\nCSV saved to: {_CSV_PATH.resolve()}")
    print(f"Total records: {len(df)}\n")

    print("--- df.head() ---")
    print(df.head().to_string())

    print("\n--- df.info() ---")
    df.info()

    print("\n--- df.isnull().sum() ---")
    print(df.isnull().sum())

    print("\n--- utilization_ratio sample ---")
    print(df[["equipment_id", "type", "engine_hours_per_day",
              "idle_hours_per_day", "utilization_ratio"]].head(10).to_string())

    print("\n--- is_unassigned counts ---")
    print(df["is_unassigned"].value_counts())
