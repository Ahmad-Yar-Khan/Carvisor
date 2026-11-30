"""Apply SQL migrations in db/migrations/ in filename order.

Usage
    python db/migrate.py            # apply pending migrations
    python db/migrate.py --reset    # drop every table, then apply all migrations
    python db/migrate.py --status   # list applied / pending migrations

Each file runs in its own transaction and is recorded in schema_migrations with a checksum.
`{{EMBEDDING_DIM}}` in a migration is replaced by MANDI_EMBED_DIM (default 768), so the
vector size is fixed when the table is created; changing it needs --reset.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import psycopg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db import config  # noqa: E402

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def migration_files() -> list[Path]:
    return sorted(MIGRATIONS_DIR.glob("*.sql"))


def render(sql: str, dim: int) -> str:
    return sql.replace("{{EMBEDDING_DIM}}", str(dim))


def _checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _ensure_table(conn: psycopg.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    text PRIMARY KEY,
            checksum   text NOT NULL,
            applied_at timestamptz NOT NULL DEFAULT now()
        )""")
    conn.commit()


def applied(conn: psycopg.Connection) -> dict[str, str]:
    _ensure_table(conn)
    return dict(conn.execute("SELECT version, checksum FROM schema_migrations").fetchall())


def reset(conn: psycopg.Connection) -> None:
    """Drop and recreate the public schema (all tables, data and migration history)."""
    conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
    conn.execute("CREATE SCHEMA public")
    conn.execute("GRANT ALL ON SCHEMA public TO public")
    conn.commit()


def migrate(conn: psycopg.Connection, dim: int | None = None, verbose: bool = True) -> list[str]:
    """Apply pending migrations. Returns the versions applied."""
    dim = dim or config.embed_dim()
    done = applied(conn)
    ran = []
    for path in migration_files():
        sql = render(path.read_text(encoding="utf-8"), dim)
        version, checksum = path.name, _checksum(sql)
        if version in done:
            if done[version] != checksum:
                print(f"warning: {version} changed after it was applied (or MANDI_EMBED_DIM "
                      "changed); run with --reset to rebuild", file=sys.stderr)
            continue
        with conn.transaction():
            conn.execute(sql)
            conn.execute("INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                         (version, checksum))
        ran.append(version)
        if verbose:
            print(f"applied {version}")
    return ran


def embedding_column_dim(conn: psycopg.Connection) -> int | None:
    """Declared dimension of listings.embedding (pgvector stores it as the type modifier)."""
    row = conn.execute("""
        SELECT a.atttypmod FROM pg_attribute a
        WHERE a.attrelid = 'public.listings'::regclass AND a.attname = 'embedding'""").fetchone()
    return row[0] if row and row[0] > 0 else None


def connect(url: str | None = None) -> psycopg.Connection:
    url = url or config.database_url()
    try:
        return psycopg.connect(url)
    except psycopg.OperationalError as e:
        raise SystemExit(f"Cannot connect to Postgres ({e.__class__.__name__}). "
                         "Is it running? Try: docker compose up -d") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="drop all tables first")
    parser.add_argument("--status", action="store_true", help="show applied and pending migrations")
    args = parser.parse_args(argv)
    with connect() as conn:
        if args.status:
            done = applied(conn)
            for path in migration_files():
                print(f"{'applied' if path.name in done else 'pending'}  {path.name}")
            return 0
        if args.reset:
            reset(conn)
            print("dropped all tables")
        ran = migrate(conn)
        if not ran:
            print("database is up to date")
        print(f"listings.embedding is vector({embedding_column_dim(conn)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
