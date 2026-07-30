"""
CAT SmartRent AI — Demand Forecasting Service
File: backend/app/services/demand_forecast.py

Public API (stable — do NOT rename):
    forecast_tomorrow_demand(df, reference_date=None) -> list[dict]
    save_forecasts_to_db(forecasts, session) -> None

Algorithm
---------
- Groups data by (site_id, type).
- Builds a daily active-rental count timeseries per group.
- Uses a 7-day trailing moving average to predict next-day demand.
- Counts equipment becoming available on the reference date.
- Returns shortfall/surplus = predicted_demand − available_tomorrow.

Schema contract (DATABASE.md — DO NOT CHANGE):
    Predictions: prediction_id, equipment_id, prediction_type, prediction, confidence

Design decision (equipment_id mapping):
    Forecasts are at the (site_id, type) level, not per-equipment.
    We store a composite key "SITE<site_id>-<Type>" as the equipment_id
    field (e.g. "S003-Excavator") so the Predictions table can hold
    these rows without schema changes. This is documented here for
    clarity — downstream consumers should treat prediction_type="forecast"
    rows as site/type-level predictions.
"""

from __future__ import annotations

import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Lazy DB import — keeps module runnable without sqlmodel installed
# ---------------------------------------------------------------------------
if TYPE_CHECKING:
    from sqlmodel import Session

# ---------------------------------------------------------------------------
# Portable project root so imports work as script & as package
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from backend.app.services.data_preprocessing import load_and_preprocess_data
except ImportError:
    load_and_preprocess_data = None  # type: ignore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MOVING_AVG_WINDOW = 7       # days of history for the trailing average
_CONFIDENCE_HORIZON = 14     # denominator for confidence normalisation


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_daily_active_counts(
    df: pd.DataFrame,
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
) -> dict[tuple[str, str], pd.Series]:
    """
    For each (site_id, type) group, count how many rentals are active
    on every day in [min_date, max_date].

    A rental is "active" on day d if  check_in_date <= d <= check_out_date.

    Returns
    -------
    dict  (site_id, equip_type) → pd.Series indexed by date with active counts.
    """
    # Filter out rows with no site assignment (cannot forecast unassigned)
    assigned = df.dropna(subset=["site_id"]).copy()

    all_days = pd.date_range(min_date, max_date, freq="D")
    groups: dict[tuple[str, str], pd.Series] = {}

    for (site, etype), grp in assigned.groupby(["site_id", "type"]):
        counts = pd.Series(0, index=all_days, dtype=int)
        for _, row in grp.iterrows():
            ci = row["check_in_date"]
            co = row["check_out_date"]
            if pd.isna(ci) or pd.isna(co):
                continue
            mask = (all_days >= ci) & (all_days <= co)
            counts[mask] += 1
        groups[(str(site), str(etype))] = counts

    return groups


def _compute_available_tomorrow(
    df: pd.DataFrame,
    reference_date: pd.Timestamp,
) -> dict[tuple[str, str], int]:
    """
    Count equipment whose check_out_date == reference_date,
    grouped by (site_id, type).  These units become available.
    """
    assigned = df.dropna(subset=["site_id"]).copy()
    mask = assigned["check_out_date"] == reference_date
    available = assigned[mask].groupby(["site_id", "type"]).size()
    return {
        (str(s), str(t)): int(c)
        for (s, t), c in available.items()
    }


# ---------------------------------------------------------------------------
# Core public functions
# ---------------------------------------------------------------------------

def forecast_tomorrow_demand(
    df: pd.DataFrame,
    reference_date: date | None = None,
) -> list[dict[str, Any]]:
    """
    Forecast demand for the day after the dataset's max date (or a given
    reference_date), per (site_id, type) group.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_and_preprocess_data()``.
    reference_date : date | None
        The "tomorrow" to forecast for.  Defaults to
        ``max(check_out_date) + 1 day`` so the function is testable with
        the seed/synthetic dataset.

    Returns
    -------
    list[dict]
        One entry per (site_id, type) group:
        {
            "equipment_id": "<site_id>-<Type>"  (composite key),
            "prediction_type": "forecast",
            "prediction": <human-readable message>,
            "confidence": float 0-1,
            "site_id": str,
            "type": str,
            "predicted_demand": int,
            "available_tomorrow": int,
            "shortfall": int,
        }
        Sorted by shortfall descending (biggest need first).
    """
    if df.empty:
        return []

    # --- Determine reference_date ------------------------------------------
    if reference_date is None:
        max_date = df["check_out_date"].max()
        ref = pd.Timestamp(max_date) + pd.Timedelta(days=1)
    else:
        ref = pd.Timestamp(reference_date)

    min_date = df["check_in_date"].min()
    max_date_ts = ref - pd.Timedelta(days=1)   # last "known" day

    # --- Build daily active-rental timeseries per group --------------------
    daily_counts = _build_daily_active_counts(df, min_date, max_date_ts)

    # --- Equipment becoming available on reference_date --------------------
    avail_map = _compute_available_tomorrow(df, ref)

    # --- Forecast per group ------------------------------------------------
    results: list[dict[str, Any]] = []

    for (site_id, etype), series in daily_counts.items():
        # 7-day trailing window ending on max_date_ts
        window = series.iloc[-_MOVING_AVG_WINDOW:]
        predicted_demand = int(round(window.mean()))

        # Available tomorrow
        available_tomorrow = avail_map.get((site_id, etype), 0)

        # Shortfall (positive = need more, negative = surplus)
        shortfall = predicted_demand - available_tomorrow

        # Confidence: based on how many historical days we have for this group
        historical_days = int((~series.isna()).sum())
        confidence = round(min(historical_days / _CONFIDENCE_HORIZON, 1.0), 4)

        # Human-readable message
        if shortfall > 0:
            gap_str = f"shortfall of {shortfall}"
        elif shortfall < 0:
            gap_str = f"surplus of {abs(shortfall)}"
        else:
            gap_str = "balanced"

        message = (
            f"{site_id} predicted demand: {predicted_demand} {etype}(s) "
            f"tomorrow, {available_tomorrow} becoming available ({gap_str})"
        )

        # Composite key: e.g. "S003-Excavator"
        composite_id = f"{site_id}-{etype}"

        results.append(
            {
                "equipment_id": composite_id,
                "prediction_type": "forecast",
                "prediction": message,
                "confidence": confidence,
                "site_id": site_id,
                "type": etype,
                "predicted_demand": predicted_demand,
                "available_tomorrow": available_tomorrow,
                "shortfall": shortfall,
            }
        )

    # Sort by shortfall descending (biggest need first)
    results.sort(key=lambda x: x["shortfall"], reverse=True)
    return results


def save_forecasts_to_db(
    forecasts: list[dict[str, Any]],
    session: "Session",
) -> None:
    """
    Persist forecast results to the Predictions table.

    Parameters
    ----------
    forecasts : list[dict]
        Output of ``forecast_tomorrow_demand()``.
    session : sqlmodel.Session
        Active database session (caller is responsible for commit/close).

    Notes
    -----
    - Uses the existing ``Prediction`` SQLModel from ``backend/app/models.py``.
    - Only the columns defined in DATABASE.md are written:
      equipment_id, prediction_type, prediction, confidence.
    - This function does NOT commit; the caller must call ``session.commit()``.
    """
    from backend.app.models import Prediction  # lazy import

    for record in forecasts:
        prediction = Prediction(
            equipment_id=record["equipment_id"],       # composite key
            prediction_type=record["prediction_type"],  # "forecast"
            prediction=record["prediction"],
            confidence=record["confidence"],
        )
        session.add(prediction)


# ---------------------------------------------------------------------------
# Standalone test / verification block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if load_and_preprocess_data is None:
        print("ERROR: data_preprocessing module not found.")
        sys.exit(1)

    print("=" * 70)
    print("CAT SmartRent AI — Demand Forecasting")
    print("=" * 70)

    df = load_and_preprocess_data()
    print(f"\nLoaded {len(df)} records from data preprocessing service.")

    forecasts = forecast_tomorrow_demand(df)

    ref_date = pd.Timestamp(df["check_out_date"].max()) + pd.Timedelta(days=1)
    print(f"Reference date (tomorrow): {ref_date.date()}")
    print(f"Forecast groups generated: {len(forecasts)}\n")

    print("-" * 70)
    header = (
        f"{'Site':<8} {'Type':<12} {'Demand':>8} {'Available':>10} "
        f"{'Shortfall':>10} {'Conf':>6}  Message"
    )
    print(header)
    print("-" * 70)

    for f in forecasts:
        print(
            f"{f['site_id']:<8} {f['type']:<12} "
            f"{f['predicted_demand']:>8} {f['available_tomorrow']:>10} "
            f"{f['shortfall']:>10} {f['confidence']:>6.2f}  "
            f"{f['prediction']}"
        )

    print("-" * 70)

    # Summary
    total_shortfall = sum(f["shortfall"] for f in forecasts if f["shortfall"] > 0)
    total_surplus = sum(abs(f["shortfall"]) for f in forecasts if f["shortfall"] < 0)
    print(f"\nTotal shortfall across all sites/types: {total_shortfall}")
    print(f"Total surplus  across all sites/types: {total_surplus}")
    print("\nDone.")
