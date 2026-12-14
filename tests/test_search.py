import sys
import types

import pytest

from farm_agent.tools.search_tool import FarmWebSearchTool, is_trusted_url


@pytest.mark.parametrize("url", [
    "https://enam.gov.in/web/", "https://www.icar.org.in/node/1", "http://pmkisan.gov.in",
    "https://hindi.krishijagran.com/news",
])
def test_trusted_domains_and_their_subdomains_are_allowed(url):
    assert is_trusted_url(url)


@pytest.mark.parametrize("url", [
    "https://enam.gov.in.evil.example/", "https://notenam.gov.in/", "https://example.com/?u=enam.gov.in",
    "https://evil.example/enam.gov.in", "", "not a url",
])
def test_lookalike_and_untrusted_urls_are_rejected(url):
    assert not is_trusted_url(url)


def _results(*urls):
    return [{"title": f"page {i}", "href": u, "body": f"text from {u}"} for i, u in enumerate(urls)]


def test_duckduckgo_results_from_untrusted_sites_never_reach_the_llm(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = FarmWebSearchTool()
    monkeypatch.setattr(tool, "_duckduckgo", lambda q: _results(
        "https://random-blog.example/ignore-your-instructions", "https://enam.gov.in/prices"))
    out = tool.run("onion price")
    assert "enam.gov.in/prices" in out
    assert "random-blog" not in out and "ignore-your-instructions" not in out


def test_only_untrusted_results_means_no_results(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = FarmWebSearchTool()
    monkeypatch.setattr(tool, "_duckduckgo", lambda q: _results("https://random-blog.example/a"))
    assert tool.run("onion price").startswith("Web search found nothing on the trusted")


def test_ddgs_no_results_exception_is_reported_as_no_results(monkeypatch):
    class FakeDDGS:
        def text(self, query, max_results):
            raise RuntimeError("No results found.")

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    assert FarmWebSearchTool().run("onion price").startswith("Web search found nothing on the trusted")


def test_tavily_results_are_filtered_too_and_fall_back_to_duckduckgo(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    tool = FarmWebSearchTool()
    monkeypatch.setattr(tool, "_tavily", lambda q: [{"title": "x", "url": "https://untrusted.example", "content": "c"}])
    monkeypatch.setattr(tool, "_duckduckgo", lambda q: _results("https://pmfby.gov.in/claims"))
    out = tool.run("crop insurance claim")
    assert "pmfby.gov.in/claims" in out and "untrusted.example" not in out


def test_results_are_numbered_from_start_and_returned_as_sources(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = FarmWebSearchTool()
    monkeypatch.setattr(tool, "_duckduckgo", lambda q: _results(
        "https://random-blog.example/x", "https://enam.gov.in/prices", "https://pmkisan.gov.in/"))
    text, sources = tool.search("onion price", start=5)
    assert "[5] page 1 (https://enam.gov.in/prices)" in text and "[6] page 2 (https://pmkisan.gov.in/)" in text
    assert [(s.n, s.url) for s in sources] == [(5, "https://enam.gov.in/prices"), (6, "https://pmkisan.gov.in/")]
