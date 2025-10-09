import os
import logging

from sqlmodel import create_engine, Session
from sqlalchemy import text


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


DATABASE_URL: str = ""
PSYCOPG_DATABASE_URL: str = ""
engine = None

try:
    DB_USER = require_env("DB_USER")
    DB_PASSWORD = require_env("DB_PASSWORD")
    DB_HOST = require_env("DB_HOST")
    DB_PORT = require_env("DB_PORT")
    DB_NAME = require_env("DB_NAME")

    DATABASE_URL = (
        f"postgresql+psycopg://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

    PSYCOPG_DATABASE_URL = (
        f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )

    engine = create_engine(DATABASE_URL, echo=True)
except RuntimeError as e:
    logging.error(f"Failed to load database environment variables: {e}")
    pass


def get_session():
    if engine is None:
        raise RuntimeError(
            "Database engine not initialized. Check environment variables."
        )
    with Session(engine) as session:
        yield session


def check_db_connection():
    """Verify DB connectivity at startup."""
    if engine is None:
        logging.error("Database engine not initialized. Check environment variables.")
        return False

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logging.info("Database connected successfully")
        return True
    except Exception as e:
        logging.error(f"Database connection failed: {e}")
        return False
