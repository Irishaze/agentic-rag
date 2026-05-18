import os
import requests

_API_URL = "https://api.github.com/search/code"


def _headers() -> dict:
    # text-match+json makes GitHub return code snippets in text_matches
    headers = {"Accept": "application/vnd.github.v3.text-match+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"
    return headers


def search(query: str, language: str = "CUDA", max_results: int = 5) -> list[dict]:
    """
    Search GitHub code for CUDA kernel implementations.

    Returns a list of {name, path, repository, file_url, code_snippets}.
    'code_snippets' contains the matching fragments GitHub found in the file —
    these are the most relevant portions, not the whole file.
    """
    params = {
        "q": f"{query} language:{language}",
        "per_page": max_results,
    }

    try:
        resp = requests.get(_API_URL, params=params, headers=_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        return [{"error": f"GitHub API request failed: {e}"}]

    if "message" in data:
        # GitHub returns {"message": "..."} for rate-limit and auth errors
        return [{"error": data["message"]}]

    results = []
    for item in data.get("items", []):
        snippets = [
            match.get("fragment", "")
            for match in item.get("text_matches", [])
        ]
        results.append({
            "name": item.get("name", ""),
            "path": item.get("path", ""),
            "repository": item.get("repository", {}).get("full_name", ""),
            "repository_url": item.get("repository", {}).get("html_url", ""),
            "file_url": item.get("html_url", ""),
            "code_snippets": snippets[:3],  # cap at 3 snippets per file
        })

    return results
