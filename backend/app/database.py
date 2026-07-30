"""
CAT SmartRent AI — Database Configuration
File: backend/app/database.py

Sets up the SQLModel engine and session for SQLite.
All routers use get_session() for dependency injection.
"""

from sqlmodel import SQLModel, Session, create_engine

# ---------------------------------------------------------------------------
# Engine — SQLite stored in backend/app/data/
# ---------------------------------------------------------------------------

DATABASE_URL = "sqlite:///./app/data/database.db"

engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False},  # needed for SQLite + FastAPI
)


# ---------------------------------------------------------------------------
# Startup helper
# ---------------------------------------------------------------------------

def create_db_and_tables() -> None:
    """Create all tables defined by SQLModel metadata (idempotent)."""
    SQLModel.metadata.create_all(engine)


# ---------------------------------------------------------------------------
# Session dependency (used by all routers via Depends)
# ---------------------------------------------------------------------------

def get_session():
    """Yield a SQLModel Session for FastAPI dependency injection."""
    with Session(engine) as session:
        yield session
