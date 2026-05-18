# CUDA Kernel Research Agent

An **Agentic RAG** system that autonomously researches CUDA kernel implementations, compares them, and generates a structured technical analysis report.

---

## How it works

```
User Query
    │
    ▼
CUDAResearchAgent.run()          ← agent/core.py
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Agentic Loop (up to 15 iterations)                 │
│                                                     │
│  Claude (claude-sonnet-4-6)                         │
│      │                                              │
│      ├── stop_reason == "tool_use"  ──────────────┐ │
│      │       │                                    │ │
│      │       ├── web_search(query)                │ │
│      │       │       └── Tavily API               │ │
│      │       ├── github_code_search(query, lang)  │ │
│      │       │       └── GitHub Code Search API   │ │
│      │       └── fetch_page(url)                  │ │
│      │               └── raw GitHub / Tavily      │ │
│      │                   extract                  │ │
│      │                                            │ │
│      │   tool results injected back ◄─────────────┘ │
│      │                                              │
│      └── stop_reason == "end_turn"  → Final Report  │
└─────────────────────────────────────────────────────┘
    │
    ▼
Structured Markdown Report  (saved to reports/)
```

### Why this is Agentic RAG

| Concept | What happens here |
|---------|------------------|
| **Retrieval** | Claude calls `web_search` and `github_code_search` to pull real data |
| **Augmentation** | Retrieved code snippets and articles are appended to the conversation context |
| **Generation** | Claude writes the final report grounded in retrieved content |
| **Agentic** | Claude decides *when* to search, *what* query to use, and *when* it has enough — no hard-coded search steps |
| **Iterative** | The loop repeats until Claude signals `end_turn`, enabling multi-hop research |

---

## Project Structure

```
agentic_rag/
├── main.py              ← CLI entry point
├── agent/
│   ├── core.py          ← CUDAResearchAgent: the agentic loop
│   ├── tools.py         ← Tool schemas (passed to Claude) + dispatch function
│   └── prompts.py       ← System prompt (research process + output format)
└── retrieval/
    ├── tavily.py        ← Tavily web search + page fetch
    └── github.py        ← GitHub Code Search API
```

---

## Setup

**1. Clone and create a virtual environment**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Set API keys**
```bash
cp .env.example .env
# Edit .env and fill in your keys
```

| Key | Where to get it | Required? |
|-----|----------------|-----------|
| `ANTHROPIC_API_KEY` | console.anthropic.com | Yes |
| `TAVILY_API_KEY` | app.tavily.com (free tier: 1000 searches/month) | Yes |
| `GITHUB_TOKEN` | github.com → Settings → Developer settings | Optional (raises rate limit from 10→30 req/min) |

**3. Run**
```bash
# Interactive
python main.py

# Direct query
python main.py "softmax CUDA kernel warp reduction optimization"
python main.py "layernorm CUDA kernel shared memory"
python main.py "CUDA matrix transpose optimization"
```

---

## Example Output

The agent generates a report with five sections:

1. **检索到的实现** — Each implementation found (GitHub, NVIDIA blog, paper) with code snippets
2. **实现对比** — Comparison table across parallelism strategy, memory optimization, pros/cons
3. **关键优化技巧总结** — Memory coalescing, warp primitives, vectorized loads, etc.
4. **推荐实现思路** — Concrete recommendation with tradeoff reasoning
5. **引用来源** — All URLs cited

Reports are saved to `reports/<timestamp>_<query>.md`.

---

## Key Design Decisions

**Why Claude over GPT-4o?**
Tool use reliability is significantly better for multi-step agentic loops. The agent needs to decide what to search next based on partial results — Claude handles this more consistently.

**Why Tavily over raw Google?**
Tavily returns clean structured content (no HTML parsing needed) and has an extract endpoint for fetching full page text. The free tier (1000 calls/month) is sufficient for demos.

**Why explicit loop over a framework (LangChain, etc.)?**
The loop in `core.py` is 60 lines and completely transparent. You can trace exactly what happens at each step — important for understanding and explaining the system.
