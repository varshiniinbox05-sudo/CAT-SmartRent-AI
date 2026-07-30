"""
CAT SmartRent AI — Anomaly Detection Service
File: backend/app/services/anomaly_detection.py

Public API (stable — do NOT rename):
    run_anomaly_detection(df: pd.DataFrame) -> list[dict]
    save_anomalies_to_db(anomalies: list[dict], session: Session) -> None

Algorithm
---------
- Model  : IsolationForest (unsupervised, no labelled anomalies needed)
- Scaler : StandardScaler (applied before fitting)
- Output : Written to the Predictions table
           (prediction_type="anomaly", prediction=<reason>, confidence=<0-1 float>)

Schema contract (DATABASE.md — DO NOT CHANGE):
    Predictions: prediction_id, equipment_id, prediction_type, prediction, confidence
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# sqlmodel is only needed when persisting to DB (save_anomalies_to_db).
# Keep it as a lazy import so this module loads cleanly for standalone testing
# even before FastAPI/SQLModel are installed in the environment.
if TYPE_CHECKING:
    from sqlmodel import Session

# ---------------------------------------------------------------------------
# Portable project imports: resolve project root for both package and script use
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])  # .../CAT-SmartRent-AI
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from backend.app.services.data_preprocessing import load_and_preprocess_data
except ImportError:
    load_and_preprocess_data = None  # type: ignore  # only needed in __main__

# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------

# Ordered list of features fed to IsolationForest (must stay stable)
_FEATURES = [
    "engine_hours_per_day",
    "idle_hours_per_day",
    "utilization_ratio",
    "rental_days",
    "is_unassigned_int",   # boolean coerced to 0/1 below
]

# Contamination: expected fraction of anomalies in the dataset
_CONTAMINATION = 0.10
_RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------

def _prepare_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Extract and scale the model features from the preprocessed DataFrame.

    Returns
    -------
    X_scaled : np.ndarray  — scaled feature matrix (n_samples × 5)
    feat_df  : pd.DataFrame — raw (unscaled) feature values for explanation
    """
    feat_df = df[
        [
            "engine_hours_per_day",
            "idle_hours_per_day",
            "utilization_ratio",
            "rental_days",
        ]
    ].copy()

    # Convert boolean is_unassigned to int (NaN-safe)
    feat_df["is_unassigned_int"] = df["is_unassigned"].astype(int)

    # Drop rows where any required feature is NaN (shouldn't happen but guard)
    feat_df = feat_df.fillna(0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df[_FEATURES].values)

    return X_scaled, feat_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Anomaly score normalization
# ---------------------------------------------------------------------------

def _normalize_scores(decision_scores: np.ndarray) -> np.ndarray:
    """
    Normalize IsolationForest decision_function scores to [0, 1].

    Raw decision_function:  lower  → more anomalous (negative = anomaly)
    After normalization:    higher → more anomalous (matches "confidence")
    """
    # Invert so higher raw = more anomalous
    inverted = -decision_scores

    min_val = inverted.min()
    max_val = inverted.max()

    if max_val == min_val:
        return np.zeros_like(inverted, dtype=float)

    normalized = (inverted - min_val) / (max_val - min_val)
    return normalized.round(4)


# ---------------------------------------------------------------------------
# Human-readable explanation generator
# ---------------------------------------------------------------------------

_FEATURE_LABELS = {
    "engine_hours_per_day": "engine_hours_per_day",
    "idle_hours_per_day": "idle_hours_per_day",
    "utilization_ratio": "utilization_ratio",
    "rental_days": "rental_days",
    "is_unassigned_int": "assignment status",
}


def _explain_anomaly(row: pd.Series, feat_df: pd.DataFrame) -> str:
    """
    Produce a short human-readable reason for why this row is anomalous.

    Strategy: identify the 1-2 features that deviate most from the dataset
    mean (in z-score terms) and describe the direction of deviation.
    """
    reasons: list[str] = []

    col_stats: dict[str, dict[str, float]] = {}
    for col in _FEATURES:
        col_stats[col] = {
            "mean": feat_df[col].mean(),
            "std": feat_df[col].std() or 1.0,
        }

    # Calculate z-scores for this row's features
    z_scores: dict[str, float] = {}
    for col in _FEATURES:
        z = (row[col] - col_stats[col]["mean"]) / col_stats[col]["std"]
        z_scores[col] = abs(z)

    # Sort by highest deviation
    top_features = sorted(z_scores.items(), key=lambda x: x[1], reverse=True)[:2]

    for col, _ in top_features:
        val = row[col]
        mean = col_stats[col]["mean"]
        label = _FEATURE_LABELS[col]

        if col == "is_unassigned_int":
            if val == 1:
                reasons.append("unassigned equipment (no site or operator)")
        elif col == "utilization_ratio":
            if val < mean:
                reasons.append(f"low utilization ratio ({val:.2f} vs avg {mean:.2f})")
            else:
                reasons.append(f"unusually high utilization ratio ({val:.2f} vs avg {mean:.2f})")
        elif col == "idle_hours_per_day":
            if val > mean:
                reasons.append(f"idle_hours_per_day significantly above average ({val:.1f} vs avg {mean:.1f})")
            else:
                reasons.append(f"idle_hours_per_day near zero ({val:.1f})")
        elif col == "engine_hours_per_day":
            if val < mean:
                reasons.append(f"very low engine_hours_per_day ({val:.1f} vs avg {mean:.1f})")
            else:
                reasons.append(f"engine_hours_per_day above average ({val:.1f} vs avg {mean:.1f})")
        elif col == "rental_days":
            if val > mean:
                reasons.append(f"unusually long rental ({int(val)} days vs avg {mean:.0f})")
            else:
                reasons.append(f"very short rental duration ({int(val)} days)")

    if not reasons:
        return "flagged as anomaly by IsolationForest (multi-feature deviation)"

    return "; ".join(reasons)


# ---------------------------------------------------------------------------
# Core public functions
# ---------------------------------------------------------------------------

def run_anomaly_detection(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Run IsolationForest anomaly detection on the preprocessed equipment DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of `load_and_preprocess_data()` — must contain all required
        feature columns.

    Returns
    -------
    list[dict]
        Records flagged as anomalies, sorted by confidence descending:
        [
            {
                "equipment_id": str,
                "prediction_type": "anomaly",
                "prediction": <human-readable reason>,
                "confidence": float (0-1, higher = more anomalous)
            },
            ...
        ]
    """
    if df.empty:
        return []

    # 1. Prepare features (scale)
    X_scaled, feat_df = _prepare_feature_matrix(df)

    # 2. Align df index to feat_df (in case df had non-default index)
    df_reset = df.reset_index(drop=True)

    # 3. Fit IsolationForest
    model = IsolationForest(
        contamination=_CONTAMINATION,
        random_state=_RANDOM_STATE,
        n_estimators=200,
    )
    model.fit(X_scaled)

    # 4. Predict: -1 = anomaly, 1 = normal
    labels = model.predict(X_scaled)            # shape (n,)
    raw_scores = model.decision_function(X_scaled)  # shape (n,) lower = more anomalous

    # 5. Normalize scores → 0-1 confidence (1 = most anomalous)
    confidence_scores = _normalize_scores(raw_scores)

    # 6. Build results for flagged anomalies only
    results: list[dict[str, Any]] = []
    for idx in range(len(df_reset)):
        if labels[idx] == -1:  # anomaly
            eq_id = str(df_reset.loc[idx, "equipment_id"])
            reason = _explain_anomaly(feat_df.iloc[idx], feat_df)
            results.append(
                {
                    "equipment_id": eq_id,
                    "prediction_type": "anomaly",
                    "prediction": reason,
                    "confidence": float(confidence_scores[idx]),
                }
            )

    # 7. Sort by confidence descending (most anomalous first)
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results


def save_anomalies_to_db(
    anomalies: list[dict[str, Any]],
    session: "Session",
) -> None:
    """
    Persist anomaly detection results to the Predictions table.

    Parameters
    ----------
    anomalies : list[dict]
        Output of `run_anomaly_detection()`.
    session : sqlmodel.Session
        Active database session (caller is responsible for commit/close).

    Notes
    -----
    - Uses the existing `Prediction` SQLModel from `backend/app/models.py`.
    - Schema contract: prediction_type="anomaly", prediction=<reason>,
      confidence=<float 0-1>  — matches DATABASE.md exactly.
    - This function does NOT commit; the caller must call `session.commit()`.
    - sqlmodel is imported lazily here so the rest of the module works without
      it installed (useful during dev / standalone testing).
    """
    from backend.app.models import Prediction  # lazy — only when DB write needed

    for record in anomalies:
        prediction = Prediction(
            equipment_id=record["equipment_id"],
            prediction_type=record["prediction_type"],  # "anomaly"
            prediction=record["prediction"],
            confidence=record["confidence"],
        )
        session.add(prediction)


# ---------------------------------------------------------------------------
# Standalone test / verification block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 65)
    print("CAT SmartRent AI — Anomaly Detection (IsolationForest)")
    print("=" * 65)

    # Load preprocessed data via existing service
    if load_and_preprocess_data is None:
        print("ERROR: data_preprocessing module not found. Make sure backend package is importable.")
        sys.exit(1)

    df = load_and_preprocess_data()
    print(f"\nLoaded {len(df)} records from data preprocessing service.\n")

    # Step 2: Run anomaly detection
    anomalies = run_anomaly_detection(df)

    print(f"Total anomalies detected: {len(anomalies)}")
    print(f"Expected ~{int(len(df) * _CONTAMINATION)} (contamination={_CONTAMINATION})\n")
    print("-" * 65)
    print(f"{'equipment_id':<14} {'confidence':>10}  {'reason'}")
    print("-" * 65)

    for a in anomalies:
        eq_id = a["equipment_id"]
        conf = a["confidence"]
        reason = a["prediction"]
        print(f"{eq_id:<14} {conf:>10.4f}  {reason}")

    print("-" * 65)

    # Step 3: Quick sanity check — verify known seed anomalies are caught
    known_anomaly_ids = {"EQX1002", "EQX1007"}   # Seed rows with NULL site & operator
    detected_ids = {a["equipment_id"] for a in anomalies}
    caught = known_anomaly_ids & detected_ids
    missed = known_anomaly_ids - detected_ids

    print(f"\n[Sanity Check] Known seed anomalies: {known_anomaly_ids}")
    print(f"  Caught : {caught}")
    print(f"  Missed : {missed} (may be within contamination boundary)")
    print("\nDone.")
