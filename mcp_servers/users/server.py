"""Users MCP server (read + low-risk writes): saved preferences and saved reports.

Run:  python mcp_servers/users/server.py       (stdio; normally started by an MCP client)

Returns no personal data: get_preferences gives only the preferences, never name or email.
"""

import json
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from db import config  # noqa: E402
from mcp_servers.common import READ, WRITE, tool_errors  # noqa: E402

mcp = FastMCP(
    "users",
    instructions="Mandi AI demo users: read and save a user's car-buying preferences, and "
                 "save reports the copilot produced for them.",
)

MAX_REPORT_BYTES = 100_000
UserId = Annotated[int, Field(ge=1, description="Demo user id")]
Name = Annotated[str, Field(min_length=1, max_length=40)]


class Preferences(BaseModel):
    """What a buyer is looking for. Every field is optional."""
    model_config = ConfigDict(extra="forbid")

    budget_max_pkr: int | None = Field(None, ge=100_000, le=500_000_000,
                                       description="Maximum budget in PKR (1 lakh = 100,000)")
    cities: list[Name] | None = Field(None, max_length=5, description="Cities to buy in")
    makes: list[Name] | None = Field(None, max_length=10, description="Preferred makes")
    models: list[Name] | None = Field(None, max_length=10, description="Preferred models")
    body_types: list[Name] | None = Field(None, max_length=5, description="e.g. sedan, hatchback, SUV")
    transmission: Literal["automatic", "manual"] | None = None
    fuel: list[Literal["petrol", "diesel", "hybrid", "electric", "cng", "lpg"]] | None = Field(
        None, max_length=6)
    year_min: int | None = Field(None, ge=1950, le=config.PRICE_DATE_YEAR + 1)
    max_mileage_km: int | None = Field(None, ge=0, le=1_000_000)
    priorities: list[Literal["fuel_economy", "resale", "safety", "space", "low_maintenance",
                             "parts_availability", "comfort", "reliability"]] | None = Field(
        None, max_length=8, description="What matters most to the buyer, most important first")
    notes: str | None = Field(None, max_length=300,
                              description="Anything else, e.g. 'needs 7 seats'. No personal data.")


def connect() -> psycopg.Connection:
    """A read-write connection. Tests replace this to point at a test schema."""
    return psycopg.connect(config.database_url(), connect_timeout=5)


@mcp.tool(annotations=READ)
@tool_errors
def get_preferences(user_id: UserId) -> dict:
    """Get a user's saved car-buying preferences (budget, cities, makes, body type, ...).

    Call this at the start of a buyer conversation so you don't ask again for things the
    user already told you. An empty object means nothing is saved yet.
    """
    with connect() as conn:
        row = conn.execute("SELECT preferences FROM users WHERE id = %s", (user_id,)).fetchone()
    if row is None:
        raise ToolError(f"No user with id {user_id}.")
    return {"user_id": user_id, "preferences": row[0]}


@mcp.tool(annotations=WRITE)
@tool_errors
def save_preferences(user_id: UserId, preferences: Preferences) -> dict:
    """Save what a buyer told you they want, so later conversations remember it.

    Only the fields you pass are updated; fields you leave out keep their saved value.
    Use it when the user states a lasting preference ("my budget is 35 lakh", "only
    automatics"), not for a one-off search. Returns the full saved preferences.
    """
    update = preferences.model_dump(exclude_none=True)
    if not update:
        raise ToolError("No preferences given; pass at least one field.")
    with connect() as conn:
        row = conn.execute("UPDATE users SET preferences = preferences || %s::jsonb "
                           "WHERE id = %s RETURNING preferences",
                           (json.dumps(update), user_id)).fetchone()
    if row is None:
        raise ToolError(f"No user with id {user_id}.")
    return {"user_id": user_id, "preferences": row[0]}


@mcp.tool(annotations=WRITE)
@tool_errors
def save_report(
    user_id: UserId,
    kind: Literal["pricing", "buyer", "ad_check"],
    input: Annotated[dict[str, Any], Field(description="What the user asked for, as JSON")],
    output: Annotated[dict[str, Any], Field(description="The report you produced, as JSON")],
) -> dict:
    """Save a finished report (pricing report, buyer shortlist or ad check) to the user's
    history, so they can find it again.

    Call it once, after the report is complete. kind is 'pricing', 'buyer' or 'ad_check'.
    Returns the new report id.
    """
    input_json, output_json = json.dumps(input), json.dumps(output)
    if len(input_json) + len(output_json) > MAX_REPORT_BYTES:
        raise ToolError(f"Report too large (over {MAX_REPORT_BYTES // 1000} KB); save a summary.")
    with connect() as conn:
        row = conn.execute(
            "INSERT INTO saved_reports (user_id, kind, input, output) "
            "SELECT id, %s, %s::jsonb, %s::jsonb FROM users WHERE id = %s RETURNING id, created_at",
            (kind, input_json, output_json, user_id)).fetchone()
    if row is None:
        raise ToolError(f"No user with id {user_id}.")
    return {"report_id": row[0], "user_id": user_id, "kind": kind,
            "created_at": row[1].isoformat()}


if __name__ == "__main__":
    mcp.run()   # stdio transport
