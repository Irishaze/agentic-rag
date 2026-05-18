import os
import requests
from tavily import TavilyClient


def _client() -> TavilyClient:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is not set in environment")
    return TavilyClient(api_key=api_key)


def search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web via Tavily. Returns a list of {title, url, content, score}."""
    response = _client().search(
        query=query,
        max_results=max_results,
        search_depth="advanced",
        include_answer=False,
    )
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "score": round(item.get("score", 0.0), 3),
        }
        for item in response.get("results", [])
    ]


def fetch_page(url: str) -> str:
    """
    Fetch the full text content of a URL.

    For GitHub blob URLs (github.com/.../blob/...) we convert to the raw URL and
    download directly — avoids burning Tavily extract credits on plain text files.
    For everything else we use Tavily's extract endpoint.
    """
    if "github.com" in url and "/blob/" in url:
        raw_url = (
            url.replace("github.com", "raw.githubusercontent.com")
               .replace("/blob/", "/")
        )
        try:
            resp = requests.get(raw_url, timeout=10)
            resp.raise_for_status()
            return resp.text[:8000]
        except requests.RequestException:
            pass  # fall through to Tavily extract

    try:
        result = _client().extract(urls=[url])
        items = result.get("results", [])
        if items:
            return items[0].get("raw_content", "No content returned")[:8000]
        return "No content returned"
    except Exception as e:
        return f"Error fetching page: {e}"
