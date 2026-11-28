"""Guarded SQLAlchemy helper for read-only SELECT queries."""

import re
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

_MUTATING_KEYWORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|"
    r"REPLACE|MERGE|GRANT|REVOKE|CALL|EXEC(?:UTE)?)\b",
    re.IGNORECASE,
)


def create_read_only_engine(database_url: str) -> Engine:
    """Create an engine; use a read-only database account as a second barrier."""
    return create_engine(database_url, pool_pre_ping=True)


def inspect_schema(engine: Engine) -> dict[str, list[str]]:
    inspector = inspect(engine)
    return {
        table_name: [
            column["name"] for column in inspector.get_columns(table_name)
        ]
        for table_name in inspector.get_table_names()
    }


def execute_read_only_select(
    engine: Engine, query: str, parameters: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    statement = query.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()
    if not statement or ";" in statement:
        raise ValueError("Provide exactly one SQL statement without separators.")
    if not re.match(r"^SELECT\b", statement, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if _MUTATING_KEYWORDS.search(statement):
        raise ValueError("Mutating SQL keywords are not allowed.")

    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            if connection.dialect.name == "postgresql":
                connection.execute(text("SET TRANSACTION READ ONLY"))
            result = connection.execute(text(statement), parameters or {})
            rows = [dict(row) for row in result.mappings()]
            transaction.rollback()
            return rows
        except Exception:
            transaction.rollback()
            raise
