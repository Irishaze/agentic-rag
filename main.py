"""
Entry point for the CUDA Kernel Research Agent.

Pipeline:
  1. Query Clarification  — ask the user to be more specific if needed
  2. Query Rewriting      — rephrase query for better search results
  3. Conversation History — load prior sessions for follow-up question support
  4. Agentic Loop         — iterative retrieval + self-correction
  5. Observability        — save metrics log for every run

Usage:
    python main.py                                       # interactive prompt
    python main.py "softmax CUDA kernel optimization"    # query from command line
"""

import sys
import os
import json
from datetime import datetime
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt

load_dotenv()

console = Console()


def main():
    console.print(
        Panel.fit(
            "[bold cyan]CUDA Kernel Research Agent[/bold cyan]\n"
            "[dim]Agentic RAG · Clarification · Rewriting · Self-Correction · Observability[/dim]",
            border_style="cyan",
        )
    )

    # ── Get raw query ─────────────────────────────────────────────────────────
    if len(sys.argv) > 1:
        raw_query = " ".join(sys.argv[1:])
    else:
        raw_query = Prompt.ask(
            "\n[cyan]Enter your CUDA kernel research query[/cyan]",
            default="softmax CUDA kernel optimization",
        )

    console.print(f"\n[bold]Query:[/bold] {raw_query}")

    # import here so load_dotenv() runs before any API clients are created
    from agent.core import CUDAResearchAgent
    from agent.preprocessor import (
        clarify,
        rewrite,
        load_history,
        save_to_history,
        build_history_context,
    )

    # ── Step 1: Query Clarification ───────────────────────────────────────────
    console.print("\n[dim]Checking if query needs clarification...[/dim]")
    clarifying_question = clarify(raw_query)

    if clarifying_question:
        console.print(f"\n[yellow bold]Clarification needed:[/yellow bold] {clarifying_question}")
        clarification = Prompt.ask("[cyan]Your answer[/cyan]")
        query = f"{raw_query}. {clarification}"
        console.print(f"[dim]Updated query: {query}[/dim]")
    else:
        query = raw_query
        console.print("[dim]Query is clear — no clarification needed.[/dim]")

    # ── Step 2: Query Rewriting ───────────────────────────────────────────────
    console.print("\n[dim]Rewriting query for better search results...[/dim]")
    rewritten_query = rewrite(query)
    console.print(f"[dim]Rewritten: {rewritten_query}[/dim]")

    # ── Step 3: Load Conversation History ────────────────────────────────────
    history = load_history()
    history_context = build_history_context(history)
    if history:
        console.print(f"[dim]Loaded {len(history)} previous session(s) for context.[/dim]")

    console.print()
    console.rule("[dim]Agent starting[/dim]")

    # ── Step 4: Run Agent (with self-correction built in) ─────────────────────
    agent = CUDAResearchAgent(verbose=True)

    try:
        report, metrics = agent.run(rewritten_query, history_context=history_context)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")
        return
    except Exception as e:
        console.print(f"\n[red bold]Error:[/red bold] {e}")
        raise

    # ── Step 5: Observability — print and save metrics ────────────────────────
    console.rule("[dim]Observability[/dim]")
    console.print(f"[bold]Run summary:[/bold] {metrics.summary()}")

    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = f"logs/{timestamp}_metrics.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "original_query": raw_query,
                "rewritten_query": rewritten_query,
                "llm_calls": metrics.llm_calls,
                "tool_calls": metrics.tool_calls,
                "self_corrections": metrics.self_corrections,
                "input_tokens": metrics.input_tokens,
                "output_tokens": metrics.output_tokens,
                "tools_used": metrics.tools_used,
                "elapsed_seconds": metrics.elapsed(),
            },
            f,
            indent=2,
        )
    console.print(f"[dim]Metrics saved → {log_path}[/dim]")

    # ── Display report ────────────────────────────────────────────────────────
    console.rule("[dim]Report[/dim]")
    console.print(Markdown(report))

    # ── Save report and conversation history ──────────────────────────────────
    os.makedirs("reports", exist_ok=True)
    safe_name = raw_query[:40].replace(" ", "_").replace("/", "-")
    report_path = f"reports/{timestamp}_{safe_name}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Research Query\n\n{raw_query}\n\n---\n\n")
        f.write(report)
    console.print(f"\n[green]Report saved →[/green] {report_path}")

    save_to_history(raw_query, rewritten_query, report)
    console.print("[dim]Session saved to conversation history.[/dim]")


if __name__ == "__main__":
    main()
