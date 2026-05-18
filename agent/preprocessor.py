"""
Pre-processing pipeline that runs before the main agentic loop.

Three steps:
  1. Query Clarification  — check if the query is too vague; if so, ask the user
  2. Query Rewriting      — rewrite the query to be more effective for search
  3. Conversation History — load past sessions so follow-up questions work naturally
"""

import os
import json
import anthropic
from datetime import datetime

HISTORY_FILE = "conversation_history.json"
MODEL = "claude-sonnet-4-6"
MAX_HISTORY_SESSIONS = 5   # keep last 5 sessions so context doesn't grow forever


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# Step 1: Query Clarification
def clarify(query: str) -> str | None:
    """
    Ask Claude whether the query is specific enough to research.

    Returns a clarifying question string if the query is too vague,
    or None if the query is already clear.

    Examples:
      "softmax"         → "Are you asking about the forward or backward pass?
                           And what GPU target — consumer or data center?"
      "softmax CUDA kernel optimization"  → None  (clear enough)
    """
    response = _client().messages.create(
        model=MODEL,
        max_tokens=300,
        system=(
            "You are a CUDA kernel research assistant checking if a query is specific enough to research.\n\n"
            "If the query clearly identifies a specific CUDA kernel or operation to research, "
            "respond with exactly the word: CLEAR\n\n"
            "If the query is too vague or ambiguous (e.g. just 'CUDA', 'kernel', 'optimization'), "
            "respond with a single short clarifying question that would make the research more focused. "
            "Do not explain yourself — just ask the question."
        ),
        messages=[{"role": "user", "content": f"Query: {query}"}],
    )

    answer = response.content[0].text.strip()

    if answer.upper().startswith("CLEAR"):
        return None
    return answer


# Step 2: Query Rewriting

def rewrite(query: str) -> str:
    """
    Rewrite the query into a form that produces better search results.

    Adds relevant CUDA technical terms and makes the query more specific.

    Example:
      "how do i make softmax faster on gpu"
      → "softmax CUDA kernel optimization warp reduction shared memory"
    """
    response = _client().messages.create(
        model=MODEL,
        max_tokens=150,
        system=(
            "You are a search query optimizer for CUDA kernel research.\n\n"
            "Rewrite the given query to be more specific and searchable on GitHub and technical blogs. "
            "Add relevant CUDA technical terms where appropriate. "
            "Return ONLY the rewritten query — no explanation, no punctuation at the end."
        ),
        messages=[{"role": "user", "content": f"Original query: {query}"}],
    )

    return response.content[0].text.strip()


# Step 3: Conversation History

def load_history() -> list[dict]:
    """Load previous research sessions from disk."""
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_to_history(original_query: str, rewritten_query: str, report: str) -> None:
    """Save this session to disk so future runs can reference it."""
    history = load_history()
    history.append(
        {
            "timestamp": datetime.now().isoformat(),
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "report_summary": report[:600],   # first 600 chars as a summary
        }
    )
    history = history[-MAX_HISTORY_SESSIONS:]   # keep only the most recent sessions
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def build_history_context(history: list[dict]) -> str:
    """
    Format conversation history into a short context string for Claude.

    This is prepended to the initial user message so Claude knows what
    was already researched — enabling natural follow-up questions like
    "what about the backward pass?" after a softmax session.
    """
    if not history:
        return ""

    lines = ["The user has previously researched the following CUDA topics in this session:"]
    for entry in history:
        lines.append(
            f"  - \"{entry['original_query']}\" "
            f"(searched as: \"{entry['rewritten_query']}\")"
        )
        if entry.get("report_summary"):
            lines.append(f"    Summary: {entry['report_summary']}")
    lines.append(
        "Take this context into account when interpreting the new query — "
        "it may be a follow-up to one of the above."
    )

    return "\n".join(lines)
