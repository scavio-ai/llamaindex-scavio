"""Every Scavio endpoint as LlamaIndex tools, from the tool list bundled with ``scavio``.

    from llama_index.tools.scavio import get_scavio_agent_tools, get_scavio_platform_tools

    tools = get_scavio_agent_tools()  # search_tools, get_tool_details, call_tool
    tools = get_scavio_platform_tools(["costco", "walmart"])  # every endpoint of two

Searching and reading a tool's details are free; calling a tool bills that endpoint's
credits, stated in its description. Errors come back as ``{"error": ...}``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Iterable
from typing import Any

from llama_index.core.tools import FunctionTool
from pydantic import BaseModel, Field

from scavio import ScavioClient


class SearchToolsInput(BaseModel):
    query: str = Field(..., description="What you need, with the site name if known.")
    limit: int | None = Field(
        None, ge=1, le=20, description="Tools to return, default 8."
    )


class GetToolDetailsInput(BaseModel):
    name: str = Field(..., description="Tool name, e.g. walmart_reviews.")


class CallToolInput(BaseModel):
    name: str = Field(..., description="Tool name from search_tools.")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="The tool's inputs."
    )


_AGENT_INPUTS: dict[str, Any] = {
    "search_tools": SearchToolsInput,
    "get_tool_details": GetToolDetailsInput,
    "call_tool": CallToolInput,
}


def _client(api_key: str | None, client: ScavioClient | None) -> ScavioClient:
    if client is not None:
        return client
    key = api_key or os.environ.get("SCAVIO_API_KEY")
    if not key:
        raise ValueError(
            "Scavio API key is required. Pass api_key or set SCAVIO_API_KEY."
        )
    return ScavioClient(api_key=key)


def scavio_tool_name(name: str) -> str:
    """Catalog name to tool name: prefixed, hyphens made underscores."""
    return "scavio_" + name.replace("-", "_")


def _tool(
    name: str,
    description: str,
    schema: Any,
    run: Callable[[dict[str, Any]], dict[str, Any]],
) -> FunctionTool:
    def call(**kwargs: Any) -> dict[str, Any]:
        # The model sends the API's own field names (the schema's aliases).
        args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            return run(args)
        except Exception as exc:  # noqa: BLE001 - the model reads the error
            return {"error": str(exc)}

    async def acall(**kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(call, **kwargs)

    return FunctionTool.from_defaults(
        fn=call, async_fn=acall, name=name, description=description, fn_schema=schema
    )


def get_scavio_agent_tools(
    api_key: str | None = None, *, client: ScavioClient | None = None
) -> list[FunctionTool]:
    """search_tools, get_tool_details and call_tool: three tools for every endpoint.

    The agent describes the data it needs, reads the inputs of the tool it picked and calls
    it. An input the API refuses returns the tool's schema and is not charged.
    """
    scavio = _client(api_key, client)

    def runner(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda args: scavio.tools.run_agent_tool(name, args)

    return [
        _tool(s["name"], s["description"], _AGENT_INPUTS[s["name"]], runner(s["name"]))
        for s in scavio.tools.agent_tools("json_schema")
    ]


def get_scavio_platform_tools(
    platforms: str | Iterable[str],
    api_key: str | None = None,
    *,
    client: ScavioClient | None = None,
) -> list[FunctionTool]:
    """Every endpoint of the named platforms as its own tool, e.g. ``["costco"]``.

    Names are ``scavio_<platform>_<endpoint>`` (``scavio_costco_gas``); descriptions state
    the credit cost. Keep the list short: every tool's definition is sent to the model.
    """
    scavio = _client(api_key, client)
    names = [platforms] if isinstance(platforms, str) else list(platforms)

    def runner(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda args: scavio.tools.call(name, args)

    return [
        _tool(
            scavio_tool_name(d["name"]),
            d["description"],
            scavio.tools.input_model(d["name"]),
            runner(d["name"]),
        )
        for d in scavio.tools.definitions(platforms=names, format="json_schema")
    ]
