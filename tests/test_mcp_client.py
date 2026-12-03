"""agents/pricing/mcp_client.py: calling our MCP servers through langchain-mcp-adapters.

The stdio test launches the real market server as a child process (skips without Postgres).

Run: python -m pytest tests/test_mcp_client.py -q
"""

import pytest

from agents.pricing import mcp_client
from pricing_helpers import run


def test_parse_text_and_content_blocks():
    assert mcp_client._parse('{"a": 1}') == {"a": 1}
    assert mcp_client._parse([{"type": "text", "text": '{"a": 1}'}]) == {"a": 1}
    with pytest.raises(mcp_client.MCPToolError):
        mcp_client._parse("not json")
    with pytest.raises(mcp_client.MCPToolError):
        mcp_client._parse("[1, 2]")


def test_connections_use_stdio_and_quiet_logs():
    conns = mcp_client.connections(("market",))
    assert conns["market"]["transport"] == "stdio"
    assert conns["market"]["args"][0].replace("\\", "/").endswith("mcp_servers/market/server.py")
    assert "MANDI_MCP_LOG_LEVEL" in conns["market"]["env"]


def test_market_server_over_stdio():
    psycopg = pytest.importorskip("psycopg")
    from db import config
    try:
        with psycopg.connect(config.readonly_database_url(), connect_timeout=3) as conn:
            if not conn.execute("SELECT count(*) FROM market_comparables").fetchone()[0]:
                pytest.skip("market_comparables is empty (python data/seed.py)")
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable (docker compose up -d)")

    async def go():
        stats = await mcp_client.call_tool("market", "get_price_stats",
                                           {"make": "Toyota", "model": "Corolla", "city": None})
        with pytest.raises(mcp_client.MCPToolError, match="^No 2025 market data"):
            await mcp_client.call_tool("market", "get_price_stats", {"make": "Toyota", "model": "Zzz"})
        with pytest.raises(mcp_client.MCPToolError, match="no tool named"):
            await mcp_client.call_tool("market", "drop_tables", {})
        return stats

    stats = run(go())
    assert stats["data_as_of"] == "2025 market snapshot"
    assert stats["count"] > 100 and stats["p25_pkr"] <= stats["median_pkr"] <= stats["p75_pkr"]
