"""Helpers shared by the three MCP servers.

stdio servers talk JSON-RPC over stdout, so nothing else may print there: logs go to stderr.
"""

import functools
import logging
import os
import sys

import psycopg
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

DATA_AS_OF = "2025 market snapshot"
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

log = logging.getLogger("mandi.mcp")
# MANDI_MCP_LOG_LEVEL: agents launch the servers with WARNING so each request isn't logged.
logging.basicConfig(stream=sys.stderr, level=os.environ.get("MANDI_MCP_LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")


def lakh(pkr: float | int | None) -> float | None:
    """PKR -> lakh (1 lakh = 100,000 PKR), rounded to 2 decimals."""
    return None if pkr is None else round(pkr / 100_000, 2)


def tool_errors(fn):
    """Turn any failure into a short message for the model; the traceback goes to stderr only.

    Raise ToolError("...") inside a tool for expected problems (unknown user, no matches)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except psycopg.OperationalError:
            log.exception("database connection failed in %s", fn.__name__)
            raise ToolError("The database is unavailable right now. Try again later.") from None
        except psycopg.errors.InsufficientPrivilege:
            log.exception("permission denied in %s", fn.__name__)
            raise ToolError("This tool is not allowed to read that data.") from None
        except Exception as e:
            log.exception("unexpected error in %s", fn.__name__)
            raise ToolError(f"Internal error ({type(e).__name__}). The request was not completed.") from None
    return wrapper
