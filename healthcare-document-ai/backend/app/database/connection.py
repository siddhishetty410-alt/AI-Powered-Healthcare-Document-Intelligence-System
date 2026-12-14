"""
DocuMind AI — Database Connection
-----------------------------------
SQLAlchemy engine and session factory.

Why SQLAlchemy?
  It abstracts the database so we can switch from SQLite (development)
  to PostgreSQL (production) by changing DATABASE_URL only.

SQLite note:
  SQLite requires check_same_thread=False when used with FastAPI because
  async endpoints may run on different threads.
"""

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.app.core.config import get_settings

settings = get_settings()

# Build engine — SQLite needs special connect_args; PostgreSQL does not
_connect_args = {}
if settings.database_url.startswith("sqlite"):
    _connect_args = {"check_same_thread": False}

engine = create_engine(
    settings.database_url,
    connect_args=_connect_args,
    echo=settings.debug,  # Logs all SQL when DEBUG=true — useful for development
)

# Enable WAL mode for SQLite — improves concurrent read performance
if settings.database_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_conn, _connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


class Base(DeclarativeBase):
    """
    Declarative base class.
    All SQLAlchemy models inherit from this.
    It tracks all table definitions so create_all() can build the schema.
    """
    pass


def get_db():
    """
    FastAPI dependency that provides a database session per request.

    Usage in a route:
        @router.get("/items")
        def list_items(db: Session = Depends(get_db)):
            ...

    The session is closed after every request even if an error occurs.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables() -> None:
    """Create all tables defined in models. Called at application startup."""
    # Import models here so SQLAlchemy sees them before create_all runs
    from backend.app.models import document, evaluation, review  # noqa: F401
    Base.metadata.create_all(bind=engine)
