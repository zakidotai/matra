"""Tool registry: one decorator, OpenAI schemas, and MCP export."""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, func: Callable, description: str, parameters: Dict[str, Any]) -> None:
        self.tools[name] = {
            "function": func,
            "description": description,
            "parameters": parameters,
        }
        logger.debug("Registered tool: %s", name)

    def get_function_schema(self, name: str) -> Optional[Dict[str, Any]]:
        tool = self.tools.get(name)
        if not tool:
            return None
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": tool["description"],
                "parameters": {
                    "type": "object",
                    "properties": tool["parameters"].get("properties", {}),
                    "required": tool["parameters"].get("required", []),
                },
            },
        }

    def get_all_schemas(self) -> List[Dict[str, Any]]:
        return [self.get_function_schema(name) for name in self.tools]

    def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self.tools:
            return {"success": False, "result": None, "error": f"Unknown tool: {name}"}
        try:
            result = self.tools[name]["function"](**arguments)
            return {"success": True, "result": result, "error": None}
        except Exception as exc:
            logger.exception("Tool %s failed", name)
            return {"success": False, "result": None, "error": str(exc)}

    def list_tools(self) -> List[str]:
        return list(self.tools.keys())


_registry = ToolRegistry()


def get_registry() -> ToolRegistry:
    return _registry


def tool(name: str, description: str, parameters: Dict[str, Any]):
    def decorator(func: Callable) -> Callable:
        _registry.register(name, func, description, parameters)

        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper

    return decorator
