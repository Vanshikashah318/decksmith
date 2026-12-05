"""Client-side web tools, for providers without hosted web search/fetch.

`web_search` uses DuckDuckGo (free, no key). `web_fetch` downloads a page and
extracts readable text. They share the names of Claude's hosted tools, so the
researcher prompt works unchanged on every provider.

Optional Firecrawl (free plan: 1,000 credits a month, no card). If
FIRECRAWL_API_KEY is set:
  * web_fetch reads pages through Firecrawl's /v2/scrape (clean markdown,
    handles PDFs and JS-heavy pages), falling back to the built-in fetcher on
    any Firecrawl error or rate limit
  * web_search falls back to Firecrawl's /v2/search if DuckDuckGo fails or
    returns nothing (DuckDuckGo first, to save credits)

Safety: fetched pages are untrusted. Only http(s) is allowed. Every redirect
hop is checked before it's requested, and hosts that resolve to private,
loopback or link-local addresses are refused (to prevent SSRF). Responses are
size-capped, and page text only goes back to the model as a tool result.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field

from .registry import ToolContext, tool

MAX_BYTES = 3_000_000
MAX_CHARS = 14_000
MAX_REDIRECTS = 5
UA = "Mozilla/5.0 (compatible; DeckSmith research agent)"
FIRECRAWL_URL = "https://api.firecrawl.dev/v2"
TRANSPORT: httpx.AsyncBaseTransport | None = None   # tests inject httpx.MockTransport


_sems: dict[tuple[str, int], asyncio.Semaphore] = {}


def _sem(name: str, n: int) -> asyncio.Semaphore:
    """Per-event-loop semaphore (module globals would bind to the first loop)."""
    key = (name, id(asyncio.get_running_loop()))
    if key not in _sems:
        _sems[key] = asyncio.Semaphore(n)
    return _sems[key]


def firecrawl_key() -> str | None:
    return os.getenv("FIRECRAWL_API_KEY") or None


def _client(**kw: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=TRANSPORT, **kw)


# ── web_search ───────────────────────────────────────────────────────────────
class WebSearchInput(BaseModel):
    query: str = Field(description="Search query. Be specific; add a year for recent figures")
    max_results: int = Field(description="Number of results, 1-10", ge=1, le=10)


@tool(name="web_search", description="""
Search the web. Returns title, URL and snippet for each result. Use it to find sources,
then call web_fetch on the most promising URLs to read and quote them. Snippets alone
are usually too short to quote as evidence.
""")
async def web_search(args: WebSearchInput, ctx: ToolContext) -> list[dict]:
    try:
        rows = await ddg_search(args.query, args.max_results)
        if rows or not firecrawl_key():
            return rows
    except Exception:
        if not firecrawl_key():
            raise
    return await firecrawl_search(args.query, args.max_results)




async def ddg_search(query: str, n: int, attempts: int = 3) -> list[dict]:
    """Free metasearch (ddgs). It's occasionally rate-limited or flaky, so retry
    with backoff, then raise an error the model can act on."""
    from ddgs import DDGS

    last: Exception | None = None
    for i in range(attempts):
        try:
            async with _sem("ddg", 2):   # parallel researchers share one quota
                rows = await asyncio.to_thread(lambda: DDGS().text(query, max_results=n))
            return [{"title": r.get("title", ""), "url": r.get("href", ""),
                     "snippet": r.get("body", "")} for r in rows]
        except Exception as e:  # ddgs raises DDGSException for both "no results" and blocks
            last = e
            await asyncio.sleep(1.5 * (i + 1))
    raise RuntimeError(f"web search failed after {attempts} tries ({last}); "
                       "try a shorter or differently worded query")


async def firecrawl_search(query: str, n: int) -> list[dict]:
    data = await _firecrawl("search", {"query": query, "limit": n})
    web = (data.get("data") or {}).get("web") or []
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "snippet": r.get("description", "")} for r in web]


# ── web_fetch ────────────────────────────────────────────────────────────────
class WebFetchInput(BaseModel):
    url: str = Field(description="http(s) URL to read, typically from web_search results")


@tool(name="web_fetch", description="""
Download a web page and return its readable text (truncated for long pages). Use this
to read a source before saving notes from it, since quotes must come from text you've
read. If a page fails or has no useful text, try another source.
""")
async def web_fetch(args: WebFetchInput, ctx: ToolContext) -> dict:
    url = args.url.strip()
    await asyncio.to_thread(assert_public_url, url)
    if firecrawl_key():
        try:
            return await firecrawl_scrape(url)
        except Exception:
            pass  # rate limit / timeout / unsupported: fall back to the built-in fetcher
    return await direct_fetch(url)


async def firecrawl_scrape(url: str) -> dict:
    data = await _firecrawl("scrape", {"url": url, "formats": ["markdown"],
                                       "onlyMainContent": True, "timeout": 30000})
    page = data.get("data") or {}
    meta = page.get("metadata") or {}
    title = meta.get("title") or ""
    if isinstance(title, list):
        title = title[0] if title else ""
    text = (page.get("markdown") or "").strip()
    if not text:
        raise ValueError("firecrawl returned no content")
    return {"url": meta.get("url") or meta.get("sourceURL") or url, "title": title,
            "text": text[:MAX_CHARS], "truncated": len(text) > MAX_CHARS, "via": "firecrawl"}


async def _firecrawl(endpoint: str, body: dict) -> dict:
    key = firecrawl_key()
    if not key:
        raise RuntimeError("FIRECRAWL_API_KEY not set")
    async with _sem("firecrawl", 2), _client(timeout=45) as http:   # free plan: 2 concurrent
        resp = await http.post(f"{FIRECRAWL_URL}/{endpoint}", json=body,
                               headers={"Authorization": f"Bearer {key}"})
    data = resp.json() if resp.content else {}
    if resp.status_code >= 400 or not data.get("success", False):
        raise RuntimeError(f"firecrawl {endpoint} failed ({resp.status_code}): "
                           f"{data.get('error', resp.text[:200])}")
    return data


async def direct_fetch(url: str) -> dict:
    async with _client(timeout=20, follow_redirects=False, headers={"User-Agent": UA}) as http:
        for _ in range(MAX_REDIRECTS + 1):
            async with http.stream("GET", url) as resp:
                if resp.is_redirect:
                    nxt = urljoin(url, resp.headers.get("location", ""))
                    await asyncio.to_thread(assert_public_url, nxt)   # check BEFORE requesting
                    url = nxt
                    continue
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "")
                if "pdf" in ctype:
                    raise ValueError("PDF documents need Firecrawl (set FIRECRAWL_API_KEY); "
                                     "otherwise find an HTML source")
                if ctype and not any(t in ctype for t in ("html", "text", "xml", "json")):
                    raise ValueError(f"unsupported content type {ctype!r}")
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        break
                encoding = resp.encoding or "utf-8"
                break
        else:
            raise ValueError("too many redirects")
    html = body.decode(encoding, errors="replace")
    is_html = "html" in ctype or "<html" in html[:500].lower()
    title, text = html_to_text(html) if is_html else ("", html)
    return {"url": url, "title": title, "text": text[:MAX_CHARS],
            "truncated": len(text) > MAX_CHARS}


def assert_public_url(url: str) -> None:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError(f"only http(s) URLs are allowed: {url!r}")
    try:
        infos = socket.getaddrinfo(p.hostname, None)
    except socket.gaierror as e:
        raise ValueError(f"could not resolve {p.hostname}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"refusing to fetch non-public address {p.hostname}")


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"}
    BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "section",
             "article", "blockquote", "td", "th"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    p = _TextExtractor()
    p.feed(html)
    text = "".join(p.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    # drop very short boilerplate lines (menus, buttons)
    lines = [ln for ln in lines if len(ln) > 30 or ln == ""]
    return " ".join(p.title.split()), re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


CLIENT_WEB_TOOLS = [web_search, web_fetch]
