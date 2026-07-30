"""
CAT SmartRent AI — AI Recommendations Service
File: backend/app/services/recommendations.py

Public API (stable — do NOT rename):
    generate_recommendations(anomalies, forecasts, df) -> list[dict]
    save_recommendations_to_db(recommendations, session) -> None

Logic
-----
Rule-based synthesis — NOT a new ML model.  Cross-references outputs from
anomaly detection and demand forecasting to produce actionable recommendations.

Priority levels:
    high   → linked to BOTH an anomaly AND a forecast shortfall
    medium → linked to an anomaly only
    low    → general observation

Schema contract (DATABASE.md — DO NOT CHANGE):
    Predictions: prediction_id, equipment_id, prediction_type, prediction, confidence
    prediction_type = "recommendation"
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from sqlmodel import Session

# ---------------------------------------------------------------------------
# Portable project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from backend.app.services.data_preprocessing import load_and_preprocess_data
    from backend.app.services.anomaly_detection import run_anomaly_detection
    from backend.app.services.demand_forecast import forecast_tomorrow_demand
except ImportError:
    load_and_preprocess_data = None  # type: ignore
    run_anomaly_detection = None     # type: ignore
    forecast_tomorrow_demand = None  # type: ignore

# ---------------------------------------------------------------------------
# Priority ordering helper
# ---------------------------------------------------------------------------
_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


# ---------------------------------------------------------------------------
# Internal: classify anomaly type from its reason string
# ---------------------------------------------------------------------------

def _classify_anomaly(reason: str) -> str:
    """Return a tag: 'idle', 'unassigned', 'long_rental', or 'other'."""
    lower = reason.lower()
    if "unassigned" in lower:
        return "unassigned"
    if "idle" in lower or "low utilization" in lower or "low engine" in lower:
        return "idle"
    if "long rental" in lower or "unusually long" in lower:
        return "long_rental"
    return "other"


# ---------------------------------------------------------------------------
# Core public functions
# ---------------------------------------------------------------------------

def generate_recommendations(
    anomalies: list[dict[str, Any]],
    forecasts: list[dict[str, Any]],
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """
    Synthesise anomaly detection and demand forecast results into
    actionable recommendations.

    Parameters
    ----------
    anomalies : list[dict]
        Output of ``run_anomaly_detection()``.
    forecasts : list[dict]
        Output of ``forecast_tomorrow_demand()``.
    df : pd.DataFrame
        Preprocessed equipment DataFrame.

    Returns
    -------
    list[dict]
        Sorted by priority (high → low), then confidence descending:
        {
            "equipment_id": str,
            "prediction_type": "recommendation",
            "prediction": <message>,
            "confidence": float 0-1,
            "priority": "high" | "medium" | "low",
        }
    """
    recommendations: list[dict[str, Any]] = []
    handled_equipment: set[str] = set()

    # -----------------------------------------------------------------------
    # Build lookup: equipment_id → row data from df
    # -----------------------------------------------------------------------
    equip_lookup: dict[str, dict] = {}
    for _, row in df.iterrows():
        eid = str(row["equipment_id"])
        equip_lookup[eid] = row.to_dict()

    # -----------------------------------------------------------------------
    # Build shortfall lookup: (type) → list of sites with shortfall > 0
    # -----------------------------------------------------------------------
    shortfall_by_type: dict[str, list[dict]] = {}
    for fc in forecasts:
        if fc.get("shortfall", 0) > 0:
            etype = fc["type"]
            shortfall_by_type.setdefault(etype, []).append(fc)

    # -----------------------------------------------------------------------
    # Rule 1: Cross-reference idle/underutilised anomalies with shortfalls
    # -----------------------------------------------------------------------
    for anom in anomalies:
        eq_id = anom["equipment_id"]
        reason = anom.get("prediction", "")
        anom_conf = anom.get("confidence", 0.5)
        tag = _classify_anomaly(reason)

        eq_data = equip_lookup.get(eq_id, {})
        eq_type = str(eq_data.get("type", "Unknown"))
        eq_site = eq_data.get("site_id", None)
        rental_days = eq_data.get("rental_days", "?")

        # --- Rule 1: Idle + Shortfall elsewhere → reallocation (HIGH) -----
        if tag == "idle" and eq_type in shortfall_by_type:
            for fc in shortfall_by_type[eq_type]:
                target_site = fc["site_id"]
                shortfall_n = fc["shortfall"]
                fc_conf = fc.get("confidence", 0.5)

                # Skip if the equipment is already at the target site
                if eq_site == target_site:
                    continue

                avg_conf = round((anom_conf + fc_conf) / 2, 4)
                msg = (
                    f"Reassign {eq_id} from {eq_site or 'unassigned'} to "
                    f"{target_site} — currently idle, {target_site} has "
                    f"predicted shortfall of {shortfall_n} {eq_type}(s)."
                )
                recommendations.append({
                    "equipment_id": eq_id,
                    "prediction_type": "recommendation",
                    "prediction": msg,
                    "confidence": avg_conf,
                    "priority": "high",
                })
                handled_equipment.add(eq_id)
                break  # one reallocation recommendation per anomaly

        # --- Rule 2: Unassigned equipment → assign operator (MEDIUM) ------
        if tag == "unassigned" and eq_id not in handled_equipment:
            # If there's also a shortfall for this type → HIGH
            if eq_type in shortfall_by_type:
                target = shortfall_by_type[eq_type][0]
                target_site = target["site_id"]
                fc_conf = target.get("confidence", 0.5)
                avg_conf = round((anom_conf + fc_conf) / 2, 4)
                msg = (
                    f"Assign operator to {eq_id} and deploy to "
                    f"{target_site} — currently unassigned for "
                    f"{rental_days} days, {target_site} needs "
                    f"{target['shortfall']} more {eq_type}(s)."
                )
                recommendations.append({
                    "equipment_id": eq_id,
                    "prediction_type": "recommendation",
                    "prediction": msg,
                    "confidence": avg_conf,
                    "priority": "high",
                })
            else:
                msg = (
                    f"Assign operator to {eq_id} at "
                    f"{eq_site or 'no site'} — currently unassigned "
                    f"for {rental_days} days."
                )
                recommendations.append({
                    "equipment_id": eq_id,
                    "prediction_type": "recommendation",
                    "prediction": msg,
                    "confidence": round(anom_conf, 4),
                    "priority": "medium",
                })
            handled_equipment.add(eq_id)

        # --- Rule 3: Long rental duration → review (MEDIUM) ---------------
        if tag == "long_rental" and eq_id not in handled_equipment:
            msg = (
                f"Review rental terms for {eq_id} — duration "
                f"({rental_days} days) significantly exceeds average "
                f"for {eq_type}."
            )
            recommendations.append({
                "equipment_id": eq_id,
                "prediction_type": "recommendation",
                "prediction": msg,
                "confidence": round(anom_conf, 4),
                "priority": "medium",
            })
            handled_equipment.add(eq_id)

        # --- Rule 4: Fallback for any remaining anomaly (LOW) -------------
        if eq_id not in handled_equipment:
            msg = (
                f"Investigate {eq_id} ({eq_type}) — flagged as anomaly: "
                f"{reason}."
            )
            recommendations.append({
                "equipment_id": eq_id,
                "prediction_type": "recommendation",
                "prediction": msg,
                "confidence": round(anom_conf, 4),
                "priority": "low",
            })
            handled_equipment.add(eq_id)

    # -----------------------------------------------------------------------
    # Sort: priority (high first), then confidence descending
    # -----------------------------------------------------------------------
    recommendations.sort(
        key=lambda r: (_PRIORITY_ORDER.get(r["priority"], 9), -r["confidence"])
    )
    return recommendations


def save_recommendations_to_db(
    recommendations: list[dict[str, Any]],
    session: "Session",
) -> None:
    """
    Persist recommendation results to the Predictions table.

    Parameters
    ----------
    recommendations : list[dict]
        Output of ``generate_recommendations()``.
    session : sqlmodel.Session
        Active database session (caller responsible for commit/close).

    Notes
    -----
    - Uses the existing ``Prediction`` SQLModel from ``backend/app/models.py``.
    - prediction_type = "recommendation"
    - This function does NOT commit; caller must call ``session.commit()``.
    """
    from backend.app.models import Prediction  # lazy import

    for record in recommendations:
        prediction = Prediction(
            equipment_id=record["equipment_id"],
            prediction_type=record["prediction_type"],
            prediction=record["prediction"],
            confidence=record["confidence"],
        )
        session.add(prediction)


# ---------------------------------------------------------------------------
# Standalone test / verification block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if any(fn is None for fn in [
        load_and_preprocess_data,
        run_anomaly_detection,
        forecast_tomorrow_demand,
    ]):
        print("ERROR: required service modules not found.")
        sys.exit(1)

    print("=" * 70)
    print("CAT SmartRent AI — AI Recommendations")
    print("=" * 70)

    # 1. Load data
    df = load_and_preprocess_data()
    print(f"\nLoaded {len(df)} records.\n")

    # 2. Run anomaly detection
    anomalies = run_anomaly_detection(df)
    print(f"Anomalies detected: {len(anomalies)}")

    # 3. Run demand forecasting
    forecasts = forecast_tomorrow_demand(df)
    print(f"Forecast groups:    {len(forecasts)}")

    # 4. Generate recommendations
    recs = generate_recommendations(anomalies, forecasts, df)
    print(f"Recommendations:    {len(recs)}\n")

    print("-" * 70)
    header = f"{'Priority':<10} {'Conf':>6}  {'Equip ID':<14} Message"
    print(header)
    print("-" * 70)

    for r in recs:
        print(
            f"{r['priority']:<10} {r['confidence']:>6.4f}  "
            f"{r['equipment_id']:<14} {r['prediction']}"
        )

    print("-" * 70)

    # Summary
    by_prio = {}
    for r in recs:
        by_prio[r["priority"]] = by_prio.get(r["priority"], 0) + 1
    print(f"\nSummary: {by_prio}")
    print("Done.")
