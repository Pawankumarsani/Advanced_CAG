# ADVANCED_CAG

Cache-Augmented Generation built with LangGraph. A semantic cache sits in front of the normal RAG loop: if a new question is close enough to one already answered, the cached answer is returned and no retrieval or LLM call happens. Otherwise the query goes through retrieve → generate and the answer is written back to the cache.

## Flow

```mermaid
graph TD
    START(["__start__"]) --> NQ["normalize_query"]
    NQ --> SCL["semantic_cache_lookup"]
    SCL -. "hit" .-> RFC["respond_from_cache"]
    SCL -. "miss" .-> RET["retrieve"]
    RET --> GEN["generate"]
    GEN --> CW["cache_write"]
    RFC --> END(["__end__"])
    CW --> END
```

## Files

```
ADVANCED_CAG/
├── node.py           # graph nodes
├── graph.py          # graph wiring and conditional routing
├── requirements.txt  # dependencies
└── README.md
```

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- A Groq API key

## Setup

```bash
git clone <your-repo-url>
cd ADVANCED_CAG

uv venv --python 3.14
uv pip install -r requirements.txt
```

Add your key in a `.env` file:

```env
GROQ_API_KEY=your_key_here
```

## Run

```bash
uv run python graph.py
```

Ask the same question twice — the second call should answer from the cache and skip retrieval and generation.

## Notes

- The similarity threshold, embedding model and LLM model name are set in `node.py`. Tune the threshold against real queries: too loose and the cache answers the wrong question, too tight and you rarely get a hit.
- The cache is in-memory by default, so it resets on every run. Persist the FAISS index if you want it to survive restarts.
- `faiss-cpu` and `sentence-transformers` may not have Python 3.14 wheels yet. If install fails, use a 3.13 venv for those packages.
