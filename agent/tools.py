import json
from retrieval import tavily, github

# ---------------------------------------------------------------------------
# Tool schemas — passed to the Anthropic API so Claude knows what it can call
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "web_search",
        "description": (
            "Search the web for CUDA kernel implementations, NVIDIA documentation, "
            "technical blogs, and research papers. Use specific queries such as "
            "'softmax CUDA kernel warp reduction NVIDIA' or 'flash attention CUDA optimization'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Be specific about the kernel and the aspect you want to learn about.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return. Default 5, max 10.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "github_code_search",
        "description": (
            "Search GitHub for CUDA kernel source code (.cu, .cuh files). "
            "Returns code snippets and file URLs. Use to find actual implementations "
            "with real CUDA API calls. "
            "Example queries: 'softmax kernel __shfl_sync', 'layernorm shared memory cuda'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Code search keywords, e.g. 'softmax kernel __shfl_down_sync'",
                },
                "language": {
                    "type": "string",
                    "description": "Language filter: 'CUDA' (for .cu files), 'C++' (for .cuh), or 'C'.",
                    "enum": ["CUDA", "C++", "C"],
                    "default": "CUDA",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of results. Default 5.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": (
            "Fetch the full content of a specific URL — a GitHub source file, "
            "a blog post, or documentation page — to read more than what the search snippet shows. "
            "For GitHub files, provide the github.com/…/blob/… URL; it will be converted to raw automatically."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full URL to fetch.",
                },
            },
            "required": ["url"],
        },
    },
]

# ---------------------------------------------------------------------------
# Tool dispatch — routes a tool call from Claude to the right Python function
# ---------------------------------------------------------------------------

def dispatch(name: str, inputs: dict) -> str:
    """
    Execute the named tool with the given inputs.
    Always returns a string (JSON or plain text) to send back to Claude.
    """
    try:
        if name == "web_search":
            results = tavily.search(
                query=inputs["query"],
                max_results=inputs.get("max_results", 5),
            )
            return json.dumps(results, ensure_ascii=False, indent=2)

        elif name == "github_code_search":
            results = github.search(
                query=inputs["query"],
                language=inputs.get("language", "CUDA"),
                max_results=inputs.get("max_results", 5),
            )
            return json.dumps(results, ensure_ascii=False, indent=2)

        elif name == "fetch_page":
            content = tavily.fetch_page(inputs["url"])
            return content[:6000]

        else:
            return json.dumps({"error": f"Unknown tool: {name}"})

    except Exception as e:
        return json.dumps({"error": str(e)})
