"""Copy legacy SQLite audit records without modifying the source."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.core.config import get_settings
from app.services.audit import get_engine, metadata, query_audit


def migrate_audit(source: Path, source_id: str, *, apply: bool = False, target_engine=None) -> dict:
    source = source.resolve(strict=True)
    # Read only connection: this command never updates or deletes the legacy database.
    connection = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    counts = {"source_rows": 0, "inserted": 0, "already_imported": 0}
    try:
        if apply:
            target_engine = target_engine or get_engine()
            metadata.create_all(target_engine)
        transaction = target_engine.begin() if apply else nullcontext(None)
        with transaction as target:
            cursor = connection.execute("SELECT id, created_at, question, source_used, trace_json FROM query_audit ORDER BY id")
            while rows := cursor.fetchmany(250):
                for row in rows:
                    trace = json.loads(row["trace_json"])
                    if not isinstance(trace, list) or not all(isinstance(item, str) for item in trace):
                        raise ValueError("Legacy trace is not a list of strings")
                    created = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    counts["source_rows"] += 1
                    if apply:
                        insert = pg_insert if target_engine.dialect.name == "postgresql" else sqlite_insert
                        result = target.execute(insert(query_audit).values(
                            created_at=created, question=row["question"], source_used=row["source_used"],
                            trace_json=trace, legacy_source=source_id, legacy_id=row["id"],
                        ).on_conflict_do_nothing(index_elements=["legacy_source", "legacy_id"]).returning(query_audit.c.id))
                        counts["inserted" if result.scalar_one_or_none() is not None else "already_imported"] += 1
        return counts
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-id", required=True, help="Stable label reused on retries, at most 200 characters")
    parser.add_argument("--apply", action="store_true", help="Write to AUDIT_DATABASE_URL; default only validates source")
    args = parser.parse_args()
    if not 1 <= len(args.source_id) <= 200:
        parser.error("source-id must contain 1 to 200 characters")
    if args.apply and not get_settings().audit_database_url.startswith(("postgresql://", "postgres://", "postgresql+psycopg://")):
        parser.error("--apply requires a PostgreSQL AUDIT_DATABASE_URL in the server configuration")
    try:
        print(json.dumps(migrate_audit(args.source, args.source_id, apply=args.apply)))
    except Exception as error:
        # Do not print database connection details or historical questions.
        raise SystemExit(f"Migration failed ({type(error).__name__}); no source records were changed.") from None


if __name__ == "__main__":
    main()
