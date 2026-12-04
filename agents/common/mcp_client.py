"""How agents reach our MCP servers: langchain-mcp-adapters' MultiServerMCPClient over stdio.

Agents never open a database connection. They call a tool on an MCP server, and the server
(a separate Python process) talks to Postgres with its own, narrower database role.

    result = await call_tool("market", "get_comparables", {"make": "Toyota", ...})

Each call starts the server as a child process, runs one tool call over stdin/stdout and
closes it (the adapter's default, stateless sessions). That costs about a second, which is
fine for a CLI. In Phase 4 the policy gateway sits inside call_tool: allowlist check,
argument validation, approval for external actions and an audit_log row, before the call.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, ToolException
from langchain_mcp_adapters.client import MultiServerMCPClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVERS = ("market", "knowledge", "users")


class MCPToolError(Exception):
    """A tool refused the call or failed. The message is the server's one-line reason,
    e.g. "No user with id 7.", safe to show to the user."""


def connections(servers: tuple[str, ...] = SERVERS) -> dict[str, dict[str, Any]]:
    """stdio launch settings per server: this same Python interpreter runs server.py.

    The servers read .env themselves by absolute path, so the env block only sets their log
    level (their logs go to our stderr; INFO would print a line for every request)."""
    log_level = os.environ.get("MANDI_MCP_LOG_LEVEL", "WARNING")
    return {
        name: {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(PROJECT_ROOT / "mcp_servers" / name / "server.py")],
            "cwd": str(PROJECT_ROOT),
            "env": {"MANDI_MCP_LOG_LEVEL": log_level},
        }
        for name in servers
    }


_client: MultiServerMCPClient | None = None
_tools: dict[str, dict[str, BaseTool]] = {}   # server -> tool name -> LangChain tool


def get_client() -> MultiServerMCPClient:
    global _client
    if _client is None:
        # handle_tool_errors=False: a failed tool raises instead of returning its error text
        # as if it were a normal result, so call_tool can tell the two apart.
        _client = MultiServerMCPClient(connections(), handle_tool_errors=False)
    return _client


async def get_tools(server: str) -> dict[str, BaseTool]:
    """The server's tools as LangChain tools, by name. Listed once per process, then cached.
    (Later agents pass these to llm.bind_tools so the LLM can choose which to call.)"""
    if server not in SERVERS:
        raise ValueError(f"Unknown MCP server {server!r}; expected one of {SERVERS}")
    if server not in _tools:
        tools = await get_client().get_tools(server_name=server)
        _tools[server] = {t.name: t for t in tools}
    return _tools[server]


async def call_tool(server: str, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Call one tool by name and return its JSON result as a dict.

    Raises MCPToolError if the tool rejects the arguments or fails (for example the
    database is down). Arguments with value None are dropped, so you can pass optional
    fields straight from a CarSpecs.
    """
    tools = await get_tools(server)
    if tool not in tools:
        raise MCPToolError(f"The {server} server has no tool named {tool!r}.")
    clean = {k: v for k, v in args.items() if v is not None}
    try:
        content = await tools[tool].ainvoke(clean)
    except ToolException as e:
        message = _text(e.args[0] if e.args else str(e))
        raise MCPToolError(re.sub(r"^Error executing tool \w+: ", "", message)) from None
    return _parse(content)


def _text(content: Any) -> str:
    """Tool content can be a string or a list of content blocks; join the text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _parse(content: Any) -> dict[str, Any]:
    text = _text(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise MCPToolError(f"Tool returned non-JSON output: {text[:200]}") from None
    if not isinstance(data, dict):
        raise MCPToolError(f"Tool returned {type(data).__name__}, expected a JSON object.")
    return data
