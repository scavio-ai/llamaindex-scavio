# llama-index-tools-scavio

[![PyPI version](https://img.shields.io/pypi/v/llama-index-tools-scavio.svg)](https://pypi.org/project/llama-index-tools-scavio/)
[![Python versions](https://img.shields.io/pypi/pyversions/llama-index-tools-scavio.svg)](https://pypi.org/project/llama-index-tools-scavio/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Scavio](https://scavio.dev) real-time search and page-extraction tools for [LlamaIndex](https://www.llamaindex.ai/) — Google, Google News, Reddit, YouTube, Amazon, and `extract` (read any URL) as clean `Document`s, plus opt-in tools to map a site's URLs, crawl a whole site, and batch-extract a URL list, with one API key. A drop-in [Tavily alternative](https://scavio.dev/docs) and [SerpAPI alternative](https://scavio.dev/docs) for LlamaIndex RAG pipelines and agents.

## Install

```bash
pip install llama-index-tools-scavio
```

## Setup

Get a Scavio API key from the [Scavio Dashboard](https://dashboard.scavio.dev) (new accounts get 50 free signup credits, one-time, no credit card). Set `SCAVIO_API_KEY` or pass `api_key=` to the tool spec.

## Usage

```python
from llama_index.tools.scavio import ScavioToolSpec

tool_spec = ScavioToolSpec()  # reads SCAVIO_API_KEY

# Direct call — returns a list of llama_index Document objects
docs = tool_spec.search("best real-time search API for AI agents", max_results=5)
for doc in docs:
    print(doc.text, doc.metadata["url"])

# Read the page behind a result — one Document holding the whole page
page = tool_spec.extract(docs[0].metadata["url"])
print(page[0].text)
```

Hand the tools to an agent:

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

agent = FunctionAgent(
    tools=ScavioToolSpec().to_tool_list(),
    llm=OpenAI(model="gpt-5.5"),
    system_prompt="You are a research assistant. Use Scavio for fresh web data.",
)
response = await agent.run("What are people on Reddit saying about Tavily alternatives?")
```

## Map, crawl and batch (opt-in)

`ScavioToolSpec(enable_crawl=True)` adds five tools for whole sites. They are off by default because crawl and batch bill per page, so an existing tool list is unchanged until you opt in.

| Tool | Endpoint | What it returns | Credits |
|---|---|---|---|
| `map_website` | `POST /api/v1/extract/map` | One Document: the site's page URLs, one per line, from its sitemaps and start page; `total_found` / `truncated` in metadata | 1 on `normal` (up to 2 on `advanced`, up to 10 on `ultra`) |
| `crawl_website` | `POST /api/v1/extract/crawl` | A job-summary Document, then one Document per page | per successful page: 1 / 1 / 2 by `mode` |
| `crawl_status` | `GET /api/v1/extract/crawl/{id}` | The same, for a crawl that outlived the wait or the next `cursor` page | free |
| `batch_extract` | `POST /api/v1/extract/batch` | A job-summary Document, then one Document per URL, in input order | per successful page: 1 / 1 / 2 by `mode` |
| `batch_status` | `GET /api/v1/extract/batch/{id}` | The same, for a batch | free |

Crawl and batch run as background jobs. `crawl_website` and `batch_extract` start the job and **wait up to `wait_seconds` (default 45, max 300)** for it to finish, then return the job summary (`id`, `status`, `pages`, `credits_used`, `next_cursor`) as the first Document and up to `limit` pages (default 10) after it. A job still `queued` or `running` when the wait ends keeps going; read the rest with `crawl_status` / `batch_status` and its `id`. That keeps an agent step bounded while a large crawl (up to 6 hours) runs on.

```python
import json

tool_spec = ScavioToolSpec(enable_crawl=True)

urls = tool_spec.map_website("https://hono.dev/docs", limit=50)[0].text.splitlines()

docs = tool_spec.crawl_website("https://hono.dev/docs", max_pages=25, include_paths=["/docs/**"])
job = json.loads(docs[0].text)        # {"id", "status", "pages", "credits_used", "next_cursor", ...}
pages = docs[1:]                      # one Document per page, metadata url/status/depth
if job["next_cursor"]:
    more = tool_spec.crawl_status(job["id"], cursor=job["next_cursor"])

batch = tool_spec.batch_extract(["https://example.com/", "https://hono.dev/docs/getting-started/basic"])
```

Crawl and batch bill **per successful page** at extract's price for the mode (normal and advanced 1 credit, ultra 2); failed and skipped pages are free, and a job stops cleanly with `stopped_reason: "insufficient_credits"` if the balance runs out. Reading a job is free. Crawl and map obey the site's robots.txt and stay on the start site (subdomains optional); results are kept for 3 days. Plan limits (pages per crawl / active jobs / URLs per batch): Free 10/1/10, PAYG 100/1/50, Project 500/2/100, Bootstrap 2,000/3/500, Startup 5,000/5/1,000, Growth 10,000/10/1,000. Cancellation, webhooks and idempotency keys exist on the [REST API](https://scavio.dev/docs/extract) and in the `scavio` SDK (`client.extract.cancel_crawl(...)`), but are not agent tools here.

## Scope: 16 document tools, plus every endpoint through the catalog

`ScavioToolSpec` is a **curated subset** built for RAG: every function returns `List[Document]`. By default it exposes **16** tools (plus the five opt-in map/crawl/batch tools above):

| Tool | Endpoint | Platform | What it does | Credits |
|---|---|---|---|---|
| `search` | `POST /api/v2/google` | Google | Real-time organic web results | 1 |
| `news` | `POST /api/v2/google/news` | Google | Recent articles on a topic | 1 |
| `reddit_search` | `POST /api/v1/reddit/search` | Reddit | Community discussion and sentiment | 1 |
| `youtube_search` | `POST /api/v1/youtube/search` | YouTube | Videos, channels, playlists | 2 |
| `youtube_video` | `POST /api/v1/youtube/video` | YouTube | Full details for one video | 1 |
| `youtube_transcript` | `POST /api/v1/youtube/transcript` | YouTube | Transcript or timed subtitles | 5 |
| `youtube_comments` | `POST /api/v1/youtube/comments` | YouTube | Top-level comments on a video | 1 |
| `amazon_search` | `POST /api/v1/amazon/search` | Amazon | Product listings | 1 |
| `extract` | `POST /api/v1/extract` | *(core, not a platform)* | Any URL as Markdown, plain text, or raw HTML | 1 / 1 / 2 by `mode` |
| `heb_search`, `heb_product`, `heb_stores` | `/api/v1/heb/*` | HEB | Store-priced grocery search, product, stores | 1 each |
| `kroger_search`, `kroger_product` | `/api/v1/kroger/*` | Kroger | Grocery search and product | 2 each |
| `decathlon_search`, `decathlon_product` | `/api/v1/decathlon/*` | Decathlon | Sporting goods search and product | 1 each |

### Every endpoint: agent tools and platform tools

Two functions reach every Scavio endpoint (2,400+ on 337 platforms) as plain tools returning the API's JSON, from the tool list bundled with the `scavio` package:

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.tools.scavio import get_scavio_agent_tools, get_scavio_platform_tools

# Three tools that reach all of them: search_tools, get_tool_details, call_tool.
# The agent searches for the right endpoint, reads its inputs and calls it.
agent = FunctionAgent(tools=get_scavio_agent_tools(), llm=OpenAI(model="gpt-5-mini"))
print(await agent.run("What is Costco charging for regular gas near 98052?"))

# Or every endpoint of a few platforms as its own tool: scavio_costco_gas, ...
tools = get_scavio_platform_tools(["costco", "walmart"])
```

Searching and reading a tool's details are free; calling a tool bills that endpoint's credits, stated in its description. An input the API refuses comes back with the tool's schema and is not charged, and errors come back as `{"error": ...}`. Both work with `call` and `acall`. Keep platform lists short: each tool's definition is sent to the model on every turn, which is what the three agent tools avoid.

The hosted MCP server at `https://mcp.scavio.dev/mcp` serves the same catalog with no install; see the [MCP docs](https://scavio.dev/docs/mcp?utm_source=llamaindex&utm_medium=readme).

## Scavio vs Tavily vs SerpAPI

These rows compare the **APIs**, not this tool spec. Rows marked below the table are the ones `ScavioToolSpec` itself exposes; the rest are reachable via MCP or the `scavio` SDK.

| | Scavio | Tavily | SerpAPI |
|---|---|---|---|
| Google SERP | Yes | No (web search only) | Yes |
| Google News | Yes | No | Yes |
| Reddit | Yes | No | No |
| YouTube | Yes | No | Yes |
| Amazon / Walmart | Yes | No | Yes (add-on) |
| TikTok / TikTok Shop / Instagram | Yes | No | No |
| X / LinkedIn | Yes | No | No |
| Read any URL (extract) | Yes | Yes | No |
| Hosted MCP server | Yes | Yes | No |
| LlamaIndex tool | Yes | Yes | Yes |

In `ScavioToolSpec`: Google SERP, Google News, Reddit, YouTube, Amazon search, and URL extraction. Everything else in the Scavio column comes from MCP or the SDK.

## Migrating from Tavily

```diff
- from llama_index.tools.tavily_research import TavilyToolSpec
- tool_spec = TavilyToolSpec(api_key="tvly-...")
+ from llama_index.tools.scavio import ScavioToolSpec
+ tool_spec = ScavioToolSpec(api_key="sk_live_...")

  docs = tool_spec.search("your query")
```

## Credits

**This package is not flat 1 credit.** Most tools cost 1, `youtube_search` costs 2, `youtube_transcript` costs **5** — budget for it if you are bulk-ingesting transcripts into an index — and `extract` is priced by the tier you ask for, not per call.

| Tool | Credits |
|---|---|
| `search`, `news`, `reddit_search`, `youtube_video`, `youtube_comments`, `amazon_search` | 1 |
| `youtube_search` | 2 |
| `youtube_transcript` | 5 |
| `extract` | **1** on `mode="normal"`, **1** on `"advanced"`, **2** on `"ultra"` |
| `map_website` *(opt-in)* | **1** on `normal`; up to 2 on `advanced`, up to 10 on `ultra` |
| `crawl_website`, `batch_extract` *(opt-in)* | per successful page: **1** on `normal` or `advanced`, **2** on `ultra` |
| `crawl_status`, `batch_status` *(opt-in)* | free |

`extract` bills only on a successful read: a dead link, a bot wall or a timeout costs nothing. Start on `normal`; move to `advanced` when the page builds its content with JavaScript, and to `ultra` only for the hardest pages.

Elsewhere in the API (not exposed here): YouTube streams 3, Instagram 1-2 (up to 10), LinkedIn 1-10 with a job at 30, Kuaishou 1-40 per endpoint, G2 5, Capterra 2, everything else 1. New accounts get 50 one-time signup credits — no monthly refill. See [scavio.dev/docs](https://scavio.dev/docs) and [the extract docs](https://scavio.dev/docs/extract).

## About Scavio

[Scavio](https://scavio.dev) is a real-time data API built for AI agents — 2,400+ endpoints across 337 platforms (Google, YouTube, Amazon, Walmart, Reddit, TikTok, Instagram, X, LinkedIn, eBay, Zillow, Booking, Indeed, the App Store, SEC filings and more), plus `extract` to read any URL, all returning clean JSON on one key. It is a cost-effective [Tavily alternative](https://scavio.dev/docs) and [SerpAPI alternative](https://scavio.dev/docs) with broader platform coverage. Learn more in the [LlamaIndex integration docs](https://scavio.dev/docs/llamaindex).

## Links

- Scavio: https://scavio.dev
- Docs: https://scavio.dev/docs/llamaindex
- Dashboard: https://dashboard.scavio.dev
