"""Run only against an explicitly supplied disposable PostgreSQL Unix socket."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import tempfile
from uuid import uuid4

parser = argparse.ArgumentParser()
parser.add_argument("--socket", required=True)
parser.add_argument("--port", default="55439")
args = parser.parse_args()
os.environ.clear()
os.environ.update({
    "APP_ENV": "test",
    "AUDIT_DATABASE_URL": f"postgresql+psycopg://rag_test@/postgres?host={args.socket}&port={args.port}&client_encoding=utf8",
})

from sqlalchemy import func, select
from app.services import audit
from scripts.migrate_audit import migrate_audit

audit.init_db()
request_id = str(uuid4())
audit.write_audit("Synthetic verification question", "private_kb", ["Router -> kb"], request_id)
with audit.get_engine().connect() as connection:
    saved = connection.execute(select(audit.query_audit).where(audit.query_audit.c.request_id == request_id)).mappings().one()
    assert saved["question"] == ""
    assert saved["trace_json"] == ["Router -> kb"]
with tempfile.TemporaryDirectory() as folder:
    source = Path(folder) / "generated-legacy.db"
    with sqlite3.connect(source) as connection:
        connection.execute("CREATE TABLE query_audit (id INTEGER PRIMARY KEY, created_at TEXT, question TEXT, source_used TEXT, trace_json TEXT)")
        connection.execute("INSERT INTO query_audit VALUES (1, ?, ?, ?, ?)", (
            datetime.now(timezone.utc).isoformat(), "Synthetic old question", "direct", '["General response"]',
        ))
    before = source.read_bytes()
    source_id = str(uuid4())
    first = migrate_audit(source, source_id, apply=True)
    second = migrate_audit(source, source_id, apply=True)
    assert first["inserted"] == 1
    assert second["already_imported"] == 1
    assert source.read_bytes() == before
print("PostgreSQL schema, audit write/read, and repeatable legacy migration passed.")
audit.get_engine().dispose()
