"""
CAT SmartRent AI — AI Router
File: backend/app/routers/ai.py

Endpoints (DO NOT RENAME — per Master Prompt API rules):
    GET /anomalies
    GET /forecast
    GET /recommendations

Strategy
--------
Each endpoint computes results LIVE from the service modules rather than
reading from the Predictions DB table. This avoids issues with:
- Foreign key constraints on equipment_id for composite forecast keys
- Stale data if the underlying rental_data.csv is updated
- Needing a separate "seed the DB" step before the demo works

The results are returned in the Predictions-table-compatible shape:
    [{prediction_id, equipment_id, prediction_type, prediction, confidence}]

If the service modules are unavailable or data is empty, the endpoint
returns an empty list with HTTP 200 (frontend handles empty state).

Example curl commands:
    curl http://localhost:8000/anomalies
    curl http://localhost:8000/forecast
    curl http://localhost:8000/recommendations
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.app.services.data_preprocessing import load_and_preprocess_data
from backend.app.services.anomaly_detection import run_anomaly_detection
from backend.app.services.demand_forecast import forecast_tomorrow_demand
from backend.app.services.recommendations import generate_recommendations

# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

router = APIRouter(tags=["AI"])


# ---------------------------------------------------------------------------
# Helper: convert service dicts to Predictions-table shape
# ---------------------------------------------------------------------------

def _to_prediction_shape(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Normalise service output to the Predictions table schema:
    {prediction_id, equipment_id, prediction_type, prediction, confidence}

    prediction_id is set to None (not persisted, just computed live).
    Extra keys from the service dicts are stripped so the response is clean.
    """
    out = []
    for r in results:
        out.append({
            "prediction_id": None,
            "equipment_id": r.get("equipment_id", ""),
            "prediction_type": r.get("prediction_type", ""),
            "prediction": r.get("prediction", ""),
            "confidence": r.get("confidence"),
        })
    return out


# ---------------------------------------------------------------------------
# GET /anomalies
# ---------------------------------------------------------------------------

@router.get("/anomalies", response_model=list[dict[str, Any]])
def get_anomalies() -> list[dict[str, Any]]:
    """
    Run IsolationForest anomaly detection on the preprocessed dataset
    and return flagged equipment with human-readable explanations.
    Returns an empty list if no anomalies are detected.
    """
    try:
        df = load_and_preprocess_data()
        anomalies = run_anomaly_detection(df)
        return _to_prediction_shape(anomalies)
    except Exception:
        return []


# ---------------------------------------------------------------------------
# GET /forecast
# ---------------------------------------------------------------------------

@router.get("/forecast", response_model=list[dict[str, Any]])
def get_forecast() -> list[dict[str, Any]]:
    """
    Compute demand forecast per (site_id, type) group using a 7-day
    moving average of active rental counts.
    Returns an empty list if no forecast data is available.
    """
    try:
        df = load_and_preprocess_data()
        forecasts = forecast_tomorrow_demand(df)
        return _to_prediction_shape(forecasts)
    except Exception:
        return []


# ---------------------------------------------------------------------------
# GET /recommendations
# ---------------------------------------------------------------------------

@router.get("/recommendations", response_model=list[dict[str, Any]])
def get_recommendations() -> list[dict[str, Any]]:
    """
    Synthesise anomaly detection and demand forecast outputs into
    actionable recommendations (reallocation, operator assignment, etc.).
    Returns an empty list if no recommendations are generated.
    """
    try:
        df = load_and_preprocess_data()
        anomalies = run_anomaly_detection(df)
        forecasts = forecast_tomorrow_demand(df)
        recs = generate_recommendations(anomalies, forecasts, df)
        return _to_prediction_shape(recs)
    except Exception:
        return []
