"""Settings shared by db/, data/seed.py and data/embed.py.

Values come from the environment, then the project's .env file (git-ignored).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_DATABASE_URL = "postgresql://mandi:mandi@localhost:5432/mandi"
DEFAULT_EMBED_MODEL = "gemini-embedding-2"
DEFAULT_EMBED_DIM = 768
MAX_HNSW_DIM = 2000  # pgvector's HNSW limit for the `vector` type
# Prices in the PakWheels snapshot are treated as of this year (audit fix 7). Pricing
# reports and the UI quote PRICE_BASIS, e.g. "PKR 32-35 lakh, based on 2025 market data".
PRICE_DATE_YEAR = 2025
PRICE_BASIS = f"based on {PRICE_DATE_YEAR} market data"


def car_age(year):
    """Age in years at the price date: PRICE_DATE_YEAR - model year (a 2025 car is 0).

    Works on an int or a pandas Series. Always derive age from `year` with this function;
    no stored age column is kept, so age can't drift from the price date."""
    return PRICE_DATE_YEAR - year

DEFAULT_DEMO_EMAILS ="demo.ali@example.com,demo.sana@example.com,demo.bilal@example.com"


def load_env(path: Path = ENV_PATH) -> None:
    """Load KEY=VALUE lines from .env without overriding variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if not m or line.lstrip().startswith("#"):
            continue
        value = m.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(m.group(1), value)


def database_url() -> str:
    load_env()
    return os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL


DEFAULT_READONLY_DATABASE_URL = "postgresql://mandi_readonly:mandi_readonly@localhost:5432/mandi"


def readonly_database_url() -> str:
    """Connection for the market and knowledge MCP servers: the mandi_readonly role
    (migration 008), which can SELECT only non-label columns."""
    load_env()
    return os.environ.get("READONLY_DATABASE_URL") or DEFAULT_READONLY_DATABASE_URL


def embed_model() -> str:
    load_env()
    return os.environ.get("MANDI_EMBED_MODEL") or DEFAULT_EMBED_MODEL


def demo_emails() -> list[str]:
    """DEMO_EMAIL_ALLOWLIST: comma-separated test addresses. Demo users get these emails, and
    the gateway only lets outgoing email and calendar invites go to them. The default uses
    example.com, which is reserved (RFC 2606) and can never reach a real inbox."""
    load_env()
    raw = os.environ.get("DEMO_EMAIL_ALLOWLIST") or DEFAULT_DEMO_EMAILS
    emails = [e.strip().lower() for e in raw.split(",") if e.strip()]
    bad = [e for e in emails if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e)]
    if bad:
        raise SystemExit(f"DEMO_EMAIL_ALLOWLIST has invalid addresses: {', '.join(bad)}")
    return list(dict.fromkeys(emails))  # unique, order kept


def embed_dim() -> int:
    load_env()
    raw = os.environ.get("MANDI_EMBED_DIM") or str(DEFAULT_EMBED_DIM)
    try:
        dim = int(raw)
    except ValueError:
        raise SystemExit(f"MANDI_EMBED_DIM must be an integer, got {raw!r}")
    if not 1 <= dim <= MAX_HNSW_DIM:
        raise SystemExit(f"MANDI_EMBED_DIM must be 1-{MAX_HNSW_DIM} (pgvector HNSW limit), got {dim}")
    return dim
