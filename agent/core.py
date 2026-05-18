"""
CUDAResearchAgent — the agentic loop.

Features:
  - Iterative retrieval: Claude decides when to search and when to stop (sets a cap)
  - Self-correction: after generating a report, grades it and re-searches if incomplete
  - Observability: tracks every LLM call, tool call, and token count
  - Conversation history: accepts prior session context for follow-up queries
"""

import os
import json
import time
import anthropic
from dataclasses import dataclass, field

from .tools import TOOL_SCHEMAS, dispatch
from .prompts import SYSTEM_PROMPT

MAX_ITERATIONS = 5
MAX_CORRECTIONS = 2    # how many times we allow self-correction before giving up
MODEL = "claude-sonnet-4-6"
_RATE_LIMIT_RETRIES = 3
_RATE_LIMIT_WAIT = 65   # seconds to wait after a 429 before retrying


# ── Observability ─────────────────────────────────────────────────────────────

@dataclass
class RunMetrics:
    """
    Tracks everything that happens during one agent run.
    Printed at the end and saved to logs/ for observability.
    """
    query: str
    start_time: float = field(default_factory=time.time)
    llm_calls: int = 0
    tool_calls: int = 0
    self_corrections: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tools_used: list = field(default_factory=list)   # e.g. ["web_search", "github_code_search"]

    def elapsed(self) -> float:
        return round(time.time() - self.start_time, 1)

    def summary(self) -> str:
        return (
            f"LLM calls: {self.llm_calls} | "
            f"Tool calls: {self.tool_calls} | "
            f"Self-corrections: {self.self_corrections} | "
            f"Tokens: {self.input_tokens} in / {self.output_tokens} out | "
            f"Time: {self.elapsed()}s"
        )


# ── Agent ─────────────────────────────────────────────────────────────────────

class CUDAResearchAgent:
    def __init__(self, verbose: bool = True):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set in environment")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.verbose = verbose

    def run(self, query: str, history_context: str = "") -> tuple[str, RunMetrics]:
        """
        Run the research agent for the given query.

        Args:
            query:           The (rewritten) search query.
            history_context: Summary of previous sessions — enables follow-up questions.

        Returns:
            (report_markdown, metrics)
        """
        metrics = RunMetrics(query=query)

        # Prepend conversation history if available so Claude handles follow-ups
        context_prefix = f"{history_context}\n\n" if history_context else ""

        messages = [
            {
                "role": "user",
                "content": (
                    f"{context_prefix}"
                    f"请研究以下CUDA算子并生成技术分析报告：\n\n{query}\n\n"
                    "请先进行多轮检索（web_search + github_code_search），"
                    "收集至少2-3个不同来源的实现，然后生成完整的分析报告。"
                ),
            }
        ]

        if self.verbose:
            print(f"\n[Agent] Query: {query}")
            if history_context:
                print("[Agent] Prior session context loaded.")
            print("[Agent] Starting iterative retrieval...\n")

        # ── Main agentic loop ─────────────────────────────────────────────────
        report = self._loop(messages, metrics)

        # ── Self-correction ───────────────────────────────────────────────────
        # Grade the report; if incomplete, give Claude a chance to fix it.
        for _ in range(MAX_CORRECTIONS):
            is_ok, feedback = self._grade_report(report, metrics)
            if is_ok:
                break

            metrics.self_corrections += 1
            if self.verbose:
                print(f"\n[Self-correction #{metrics.self_corrections}] {feedback}")
                print("[Agent] Re-searching to fill gaps...\n")

            messages.append({"role": "assistant", "content": report})
            messages.append({
                "role": "user",
                "content": (
                    f"Your report is incomplete: {feedback}\n\n"
                    "Please search for the missing information and rewrite the complete report."
                ),
            })
            report = self._loop(messages, metrics)

        return report, metrics

    def _create(self, **kwargs):
        """Wrapper around messages.create with exponential backoff on 429."""
        for attempt in range(_RATE_LIMIT_RETRIES):
            try:
                return self.client.messages.create(**kwargs)
            except anthropic.RateLimitError:
                if attempt == _RATE_LIMIT_RETRIES - 1:
                    raise
                wait = _RATE_LIMIT_WAIT * (attempt + 1)
                if self.verbose:
                    print(f"[Agent] Rate limit hit — waiting {wait}s before retry {attempt + 1}/{_RATE_LIMIT_RETRIES - 1}...")
                time.sleep(wait)

    def _loop(self, messages: list, metrics: RunMetrics) -> str:
        """
        Inner agentic loop: keep calling Claude until end_turn or MAX_ITERATIONS.
        Updates metrics in place.
        """
        for iteration in range(MAX_ITERATIONS):
            response = self._create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )

            # ── Track observability ───────────────────────────────────────────
            metrics.llm_calls += 1
            if response.usage:
                metrics.input_tokens += response.usage.input_tokens
                metrics.output_tokens += response.usage.output_tokens

            messages.append({"role": "assistant", "content": response.content})

            # ── Case 1: Claude is done ────────────────────────────────────────
            if response.stop_reason == "end_turn":
                if self.verbose:
                    print(
                        f"\n[Agent] Done — {iteration + 1} iterations, "
                        f"{metrics.tool_calls} tool calls."
                    )
                return _extract_text(response.content)

            # ── Case 2: Claude wants to call tools ────────────────────────────
            if response.stop_reason == "tool_use":
                tool_results = []

                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    metrics.tool_calls += 1
                    metrics.tools_used.append(block.name)

                    if self.verbose:
                        print(
                            f"[Tool #{metrics.tool_calls}] {block.name}"
                            f"({json.dumps(block.input, ensure_ascii=False)})"
                        )

                    result_str = dispatch(block.name, block.input)

                    if self.verbose:
                        preview = result_str[:200].replace("\n", " ")
                        print(f"  → {preview}…\n")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                    })

                messages.append({"role": "user", "content": tool_results})

            else:
                if self.verbose:
                    print(f"[Agent] Unexpected stop reason: {response.stop_reason}")
                break

        if self.verbose:
            print("[Agent] Max iterations reached — requesting final report.")
        return self._force_report(messages, metrics)

    def _grade_report(self, report: str, metrics: RunMetrics) -> tuple[bool, str]:
        """
        Self-correction: ask Claude to evaluate whether the report is complete.

        Returns (is_sufficient, feedback_if_not).
        A report passes if it has at least 2 implementations with code and a comparison table.
        """
        response = self._create(
            model=MODEL,
            max_tokens=200,
            system=(
                "You are a strict quality checker for CUDA kernel research reports.\n\n"
                "A report PASSES only if it contains ALL FIVE of the following sections:\n"
                "  一、At least 2 distinct implementations, each with a real code snippet\n"
                "  二、A comparison table (实现对比)\n"
                "  三、关键优化技巧总结 — optimization techniques with explanations\n"
                "  四、推荐实现思路 — a concrete recommendations section\n"
                "  五、引用来源 — a list of cited URLs\n\n"
                "If ALL five sections are present, respond with exactly: SUFFICIENT\n"
                "If any are missing, respond in one sentence naming the missing sections."
            ),
            messages=[{"role": "user", "content": report}],
        )

        metrics.llm_calls += 1
        if response.usage:
            metrics.input_tokens += response.usage.input_tokens
            metrics.output_tokens += response.usage.output_tokens

        text = response.content[0].text.strip()
        return text.upper().startswith("SUFFICIENT"), text

    def _force_report(self, messages: list, metrics: RunMetrics) -> str:
        """Force Claude to write the report with whatever it has collected so far."""
        messages.append({
            "role": "user",
            "content": (
                "Based on all the information retrieved so far, "
                "please write the complete structured analysis report now."
            ),
        })
        response = self._create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        metrics.llm_calls += 1
        if response.usage:
            metrics.input_tokens += response.usage.input_tokens
            metrics.output_tokens += response.usage.output_tokens

        return _extract_text(response.content)


def _extract_text(content_blocks) -> str:
    """Pull all TextBlock text out of a response content list."""
    return "\n".join(
        block.text for block in content_blocks if hasattr(block, "text")
    )
