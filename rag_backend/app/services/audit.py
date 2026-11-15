import json
import sqlite3
from datetime import datetime, timezone
from app.core.config import get_settings

settings = get_settings()


def init_db() -> None:
    """
    Initializes the SQLite database and creates the audit_logs table if it doesn't exist.
    """
    conn = sqlite3.connect(settings.audit_db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS query_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            source_used TEXT NOT NULL,
            trace_json TEXT NOT NULL,
        )
        """)
    conn.commit()
    conn.close()


def write_audit(question: str, source_used: str, trace: list[str]) -> None:
    """
    Writes an audit log entry to the SQLite database.

    Args:
        question (str): The question asked.
        source_used (str): The source used to answer the question.
        trace (list): The trace of the decision-making process.
    """
    conn = sqlite3.connect(settings.audit_db_path)
    cursor = conn.cursor()
    created_at = datetime.now(timezone.utc).isoformat()
    trace_json = json.dumps(trace)
    cursor.execute(
        """
        INSERT INTO query_audit (created_at, question, source_used, trace_json)
        VALUES (?, ?, ?, ?)
        """,
        (created_at, question, source_used, trace_json),
    )
    conn.commit()
    conn.close()
