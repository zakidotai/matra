"""MCP server: expose every registered tool over stdio (Cursor-compatible)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from . import pipeline as _pipeline  # noqa: F401  registers run_pipeline
from . import tools as _tools  # noqa: F401
from .registry import get_registry

mcp = FastMCP("matra")


def _register_mcp_tools() -> None:
    registry = get_registry()
    for name, spec in registry.tools.items():
        fn = spec["function"]
        try:
            mcp.tool(name=name, description=spec["description"])(fn)
        except Exception:
            mcp.add_tool(fn, name=name, description=spec["description"])


_register_mcp_tools()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
