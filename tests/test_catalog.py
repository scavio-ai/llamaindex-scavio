"""Catalog tools: every Scavio endpoint. HTTP is stubbed: no key or network."""

import asyncio
import json

import pytest
from scavio import ScavioClient

from llama_index.tools.scavio import get_scavio_agent_tools, get_scavio_platform_tools


def by_name(tools):
    return {t.metadata.name: t for t in tools}


def test_agent_tools_reach_every_endpoint():
    tools = by_name(get_scavio_agent_tools(client=ScavioClient(api_key="sk_test")))
    assert sorted(tools) == ["call_tool", "get_tool_details", "search_tools"]
    found = tools["search_tools"].call(query="etsy ceramic mug").raw_output
    assert found["tools"][0]["name"] == "etsy_search"
    details = tools["get_tool_details"].call(name="etsy_search").raw_output
    assert details["path"] == "/api/v1/etsy/search"
    refused = tools["call_tool"].call(name="etsy_search").raw_output
    assert "needs query" in json.dumps(refused)
    params = tools["call_tool"].metadata.get_parameters_dict()
    assert params["required"] == ["name"]


def test_platform_tools_one_per_endpoint(monkeypatch):
    c = ScavioClient(api_key="sk_test")
    seen = []
    monkeypatch.setattr(
        c.tools,
        "call",
        lambda name, args=None: seen.append((name, args)) or {"data": {}},
    )
    tools = by_name(get_scavio_platform_tools(["costco", "Home Depot"], client=c))
    assert "scavio_costco_gas" in tools and "scavio_homedepot_clearance" in tools
    clearance = tools["scavio_homedepot_clearance"]
    assert "credit" in clearance.metadata.description
    assert "store_id" in clearance.metadata.get_parameters_dict()["required"]
    clearance.call(store_id="1103")
    assert seen == [("homedepot_clearance", {"store_id": "1103"})]


def test_async_and_errors_come_back_as_data(monkeypatch):
    c = ScavioClient(api_key="sk_test")

    def boom(name, args=None):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(c.tools, "call", boom)
    tools = by_name(get_scavio_platform_tools("homedepot", client=c))
    out = asyncio.run(tools["scavio_homedepot_clearance"].acall(store_id="1"))
    assert out.raw_output == {"error": "upstream down"}


def test_unknown_platform_fails_loudly():
    with pytest.raises(Exception, match="Unknown platform"):
        get_scavio_platform_tools("not-a-site", client=ScavioClient(api_key="sk_test"))


def test_missing_key(monkeypatch):
    monkeypatch.delenv("SCAVIO_API_KEY", raising=False)
    with pytest.raises(ValueError):
        get_scavio_agent_tools()
