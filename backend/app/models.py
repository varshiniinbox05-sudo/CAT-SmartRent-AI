"""
CAT SmartRent AI - SQLModel Database Models
File: backend/app/models.py

Defines all database models using SQLModel (per MASTER_PROMPT rules).
Do NOT change column names or add extra tables without approval.
"""

from typing import Optional
from datetime import date, datetime
from sqlmodel import SQLModel, Field


# ---------------------------------------------------------------------------
# Equipment
# ---------------------------------------------------------------------------

class Equipment(SQLModel, table=True):
    """
    Primary equipment table.
    Schema is fixed per DATABASE.md — do NOT rename or add columns here.
    """

    equipment_id: str = Field(primary_key=True)
    type: str
    site_id: Optional[str] = Field(default=None)
    check_in_date: Optional[date] = Field(default=None)
    check_out_date: Optional[date] = Field(default=None)
    engine_hours_per_day: Optional[float] = Field(default=None)
    idle_hours_per_day: Optional[float] = Field(default=None)
    rental_days: Optional[int] = Field(default=None)
    last_operator_id: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

class Alert(SQLModel, table=True):
    """
    Alerts table — stores generated alerts for equipment.
    Schema is fixed per DATABASE.md.
    """

    alert_id: Optional[int] = Field(default=None, primary_key=True)
    equipment_id: str = Field(foreign_key="equipment.equipment_id")
    alert_type: str
    message: str
    status: str
    created_at: Optional[datetime] = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

class Prediction(SQLModel, table=True):
    """
    Predictions table — stores AI-generated forecasts/anomaly scores.
    Schema is fixed per DATABASE.md.
    """

    prediction_id: Optional[int] = Field(default=None, primary_key=True)
    equipment_id: str = Field(foreign_key="equipment.equipment_id")
    prediction_type: str
    prediction: str
    confidence: Optional[float] = Field(default=None)
    generated_at: Optional[datetime] = Field(default_factory=datetime.utcnow)
