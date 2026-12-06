# Hybrid RAG Agent – built from scratch, no frameworks

An AI agent that answers questions about a document using **hybrid search (BM25 + dense vectors, fused with RRF)**, **tool calling**, **chat memory** and **structured output**.

I built every part by hand (no LangChain or LlamaIndex) to understand how RAG and agents really work under the hood.

> ✍️ TODO: add a short demo GIF or screenshot here

---

## What it does

```
You:   How old is Sam Altman today?
  🔧 search_docs("Sam Altman date of birth")   -> "...born April 22, 1985..."
  🔧 get_today_date()                           -> "2026-12-06"
  🔧 calculator("2026 - 1985")                  -> "41"
Agent: Sam Altman is 41 years old today.

You:   Where was he born?          <- the agent remembers who "he" is
Agent: He was born in Chicago.
```

The agent **decides by itself** which tools to use, in what order, and when to stop.

---

## Architecture

```mermaid
flowchart LR
    Q[User question] --> A{Agent loop<br/>LLM decides}
    A -->|search_docs| H[Hybrid search]
    A -->|calculator| C[Calculator]
    A -->|get_today_date| D[Date]
    H --> DS[Dense search<br/>OpenAI embeddings + Qdrant]
    H --> BM[BM25 keyword search]
    DS --> R[RRF fusion]
    BM --> R
    R --> T[Top 3 chunks]
    T --> A
    C --> A
    D --> A
    A -->|final answer| ANS[Answer]
```

### Indexing pipeline
`document_load.py` → `chunkdata.py` (paragraph chunks, 500 chars, 50 overlap) → `createembeddings.py` (OpenAI `text-embedding-3-small`, 1536 dims) → `storeEmbeddings.py` (Qdrant Cloud)

### Hybrid retrieval
| Method | File | Good at |
|---|---|---|
| Dense (semantic) | `retrievechunks.py` | same meaning, different words ("fired" ≈ "removed") |
| BM25 (lexical) | `bm25search.py` | exact rare words, names, IDs, codes |
| **RRF fusion** | `rrf.py` | combines both by **rank**, not score: `1 / (60 + rank)` |

### Agent
- `tools.py` – 3 tools (hybrid `search_docs`, `calculator`, `get_today_date`) + JSON schemas
- `agent.py` – the agent loop: LLM → tool call → run tool → result back to LLM → repeat (max 5 steps)
- `chat.py` – chat with **short-term memory** (full message history resent every turn)
- `extract.py` – **structured output** with Pydantic (`responses.parse`)

---

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # then add your OpenAI + Qdrant keys

python index.py               # 1. chunk, embed and store the document (run once)
python chat.py                # 2. chat with the agent
```

Other scripts: `python hybrid_query.py` (compare dense vs BM25 vs hybrid), `python extract.py` (structured output).

---

## What I learned (real bugs I hit)

1. **Hybrid isn't always best, but it's the most robust.** For "what happened when he was **fired**", BM25 failed because the text says "**removed**". Dense caught it. For exact rare tokens, BM25 is stronger. RRF rarely fails badly.
2. **Agents can be wrong even when the answer is right.** Once, the LLM called `calculator("2026 - 1985 - 1")` → 40, then still answered "41", ignoring its own tool result. Lesson: always read the trace, and put critical logic in deterministic code.
3. **The LLM never sees your code comments.** My extraction returned companies Sam only *invested in*. The field was just named `companies`. Renaming it to `founded_companies` with a `Field(description=...)` fixed the **precision**, but OpenAI was still missing because retrieval only returned 3 chunks: a **recall** problem. Prompt problems and retrieval problems need different fixes.
4. **Structured output guarantees the shape, not the truth.** A perfectly valid `list[str]` can still hold wrong facts.

---

## Next steps
- [ ] Move BM25 into Qdrant sparse vectors (in-memory BM25 doesn't scale)
- [ ] Evaluation with RAGAS
- [ ] Rebuild the agent with LangGraph
- [ ] FastAPI + Streamlit UI, Docker, deploy

## Tech
Python · OpenAI (embeddings + Responses API) · Qdrant Cloud · rank-bm25 · Pydantic

---
✍️ TODO: Built by **[your name]** – [LinkedIn](https://linkedin.com/in/your-profile)
