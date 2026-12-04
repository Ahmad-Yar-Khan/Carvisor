"""gateway/tool_registry.yaml lists exactly the tools our MCP servers expose, each with a
valid risk tier, and the tiers agree with the tools' MCP annotations. No database needed.

Run: python -m pytest tests/test_tool_registry.py -q
"""

import sys
from pathlib import Path

import anyio
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
pytest.importorskip("mcp")
from mcp_servers.knowledge import server as knowledge  # noqa: E402
from mcp_servers.market import server as market  # noqa: E402
from mcp_servers.users import server as users  # noqa: E402

REGISTRY = yaml.safe_load((ROOT / "gateway" / "tool_registry.yaml").read_text(encoding="utf-8"))
SERVERS = {"market": market.mcp, "knowledge": knowledge.mcp, "users": users.mcp}


@pytest.mark.parametrize("name", sorted(SERVERS))
def test_registry_matches_server(name):
    tools = {t.name: t for t in anyio.run(SERVERS[name].list_tools)}
    registered = REGISTRY["servers"][name]
    assert set(registered) == set(tools)
    assert set(registered.values()) <= {"read", "write", "external"}
    for tool, tier in registered.items():
        # read tier <=> the tool says it is read-only
        assert (tier == "read") == bool(tools[tool].annotations.readOnlyHint), tool
