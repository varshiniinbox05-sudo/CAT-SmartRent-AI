"""
CAT SmartRent AI — FastAPI Application Entrypoint
File: backend/app/main.py

Run with:
    cd backend
    uvicorn app.main:app --reload

Or from project root:
    uvicorn backend.app.main:app --reload
"""

from __future__ import annotations

import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])  # .../CAT-SmartRent-AI
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.app.database import create_db_and_tables
from backend.app.routers.ai import router as ai_router


# ---------------------------------------------------------------------------
# Lifespan — runs on startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create DB tables on startup (idempotent)."""
    create_db_and_tables()
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CAT SmartRent AI",
    description="Smart Rental Tracking System for Construction Equipment",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# CORS — allow the Vite React dev server and common origins
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:3000",   # CRA / alt dev server
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

# AI endpoints — GET /anomalies, GET /forecast, GET /recommendations
app.include_router(ai_router)

# --- Placeholder: teammate modules (not in scope for this task) -----------
# app.include_router(equipment_router)   # TODO: Equipment CRUD endpoints
# app.include_router(rental_router)      # TODO: Rental check-in/check-out
# app.include_router(dashboard_router)   # TODO: Dashboard endpoint
# app.include_router(alerts_router)      # TODO: Alerts endpoints


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    """Health check — confirms the backend is running."""
    return {"status": "CAT SmartRent AI backend running"}
