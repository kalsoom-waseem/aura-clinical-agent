# src/database.py
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from src.config import settings
import logging

logger = logging.getLogger(__name__)


# Create the database engine
# pool_pre_ping=True tests connection before using it
# pool_size=5 means maximum 5 connections at the same time
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10
)

# SessionLocal creates database sessions
# Each request gets its own session
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# Base class for all database table definitions
class Base(DeclarativeBase):
    pass


def init_db():
    """
    Called once when the app starts.
    1. Enables pgvector extension in PostgreSQL
    2. Creates all tables
    """
    with engine.connect() as conn:
        # This adds VECTOR type to PostgreSQL
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
        logger.info("pgvector extension enabled")

    # Import models here to avoid circular imports
    from src.models import Base as ModelBase
    ModelBase.metadata.create_all(bind=engine)
    logger.info("All database tables created")


def get_db():
    """
    FastAPI dependency.
    Gives each API request its own database session.
    Automatically closes the session when request is done.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()