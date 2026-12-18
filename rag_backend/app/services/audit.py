from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Column, DateTime, Integer, JSON, MetaData, String, Table, Text, UniqueConstraint, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings

metadata = MetaData()
query_audit = Table(
    "rag_query_audit", metadata,
    Column("id", Integer, primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("request_id", String(36), unique=True, nullable=True),
    Column("question", Text, nullable=False),
    Column("source_used", String(40), nullable=False),
    Column("trace_json", JSON, nullable=False),
    Column("legacy_source", String(200), nullable=True),
    Column("legacy_id", Integer, nullable=True),
    UniqueConstraint("legacy_source", "legacy_id", name="uq_rag_audit_legacy"),
)


def database_url():
    settings = get_settings()
    if settings.audit_database_url:
        raw = settings.audit_database_url
        if raw.startswith("postgres://"):
            raw = "postgresql://" + raw[len("postgres://"):]
        url = make_url(raw)
        if url.drivername == "postgresql":
            url = url.set(drivername="postgresql+psycopg")
        if "pgbouncer" in url.query:
            url = url.set(query={key: value for key, value in url.query.items() if key != "pgbouncer"})
        if url.drivername not in {"sqlite", "postgresql+psycopg"}:
            raise ValueError("Only SQLite and PostgreSQL audit databases are supported")
        return url
    return URL.create("sqlite", database=settings.audit_db_path)


@lru_cache(maxsize=4)
def engine_for(url):
    options = {"pool_pre_ping": True}
    if url.get_backend_name() == "sqlite":
        if url.database and url.database != ":memory:":
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        options["connect_args"] = {"check_same_thread": False, "timeout": 5}
        if url.database == ":memory:":
            options["poolclass"] = StaticPool
    else:
        options.update(pool_size=2, max_overflow=2, pool_recycle=300)
        options["connect_args"] = {"connect_timeout": 5}
    return create_engine(url, **options)


def get_engine():
    return engine_for(database_url())


def init_db() -> None:
    metadata.create_all(get_engine())


def write_audit(question: str, source_used: str, trace: list[str], request_id: str) -> None:
    # Operational audit only by default; conversation history belongs to the app DB.
    with get_engine().begin() as conn:
        conn.execute(query_audit.insert().values(
            created_at=datetime.now(timezone.utc),
            request_id=request_id,
            question=question if get_settings().audit_store_questions else "",
            source_used=source_used,
            trace_json=trace,
        ))
