# Architecture

This document describes the rag-pipeline architecture: components, data flow,
and the contracts between them. The implementation goal is "production-shaped"
— not the smallest possible RAG, but a layout you can grow into without
re-architecting.

## High-level view

```
                                ┌──────────────────────┐
   files (md/pdf/html/txt) ───► │  ingest.pipeline     │
                                │  load → preprocess → │
                                │  chunk → embed →     │
                                │  write {vec, bm25}   │
                                └──────────┬───────────┘
                                           │
                       ┌───────────────────┴───────────────────┐
                       ▼                                       ▼
              ┌────────────────┐                     ┌────────────────┐
              │ ChromaVectorSt │                     │  BM25Index     │
              │ (cosine HNSW)  │                     │  (rank_bm25)   │
              └────────┬───────┘                     └────────┬───────┘
                       │                                      │
                       └──────────────┬───────────────────────┘
                                      ▼
                          ┌──────────────────────┐
   user query ──────────► │  HybridRetriever     │
                          │  RRF(dense, sparse)  │
                          └──────────┬───────────┘
                                     │ top-K candidates
                                     ▼
                          ┌──────────────────────┐
                          │ CrossEncoderReranker │  (optional)
                          └──────────┬───────────┘
                                     │ top-N reranked
                                     ▼
                          ┌──────────────────────┐
                          │ Generator (LLM)      │
                          │ + Guardrails         │ ──► answer + sources
                          └──────────────────────┘
                                     │
                                     ▼
                       observability: trace, costs, logs
```

## Component contracts

### Embedder (`rag_pipeline.embeddings.base.Embedder`)

```python
class Embedder(ABC):
    model_name: str
    dim: int
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
```

Two backends ship out of the box: OpenAI and sentence-transformers (local).
The contract is intentionally tiny — order-preserving batched embedding.

### VectorStore (`rag_pipeline.retrieval.vector_store.VectorStore`)

A `Protocol`, not an ABC. Default impl is ChromaDB; swap by writing an adapter
that implements `add`, `query`, `count`, `reset`. We use cosine similarity
internally because both shipped embedders produce normalized vectors.

### BM25Index (`rag_pipeline.retrieval.bm25.BM25Index`)

In-memory BM25 over a JSONL-persisted corpus. The persisted JSONL means the
sparse index can be rebuilt deterministically and travels with the vector
store directory.

### HybridRetriever

Runs dense + sparse, then fuses with Reciprocal Rank Fusion:

```
score(d) = w_dense  / (k + rank_dense(d))
        +  w_sparse / (k + rank_sparse(d))
```

Tunable via `RAG_HYBRID_DENSE_WEIGHT`, `RAG_HYBRID_SPARSE_WEIGHT`, `RAG_RRF_K`.

### CrossEncoderReranker

Re-scores `(query, candidate)` pairs jointly using a cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2` by default). Roughly two orders of
magnitude slower per pair than a bi-encoder but materially more precise on
the top-K, so we run it on ≤50 candidates.

### Generator + Guardrails

Backend-agnostic over OpenAI and Anthropic. The prompt template numbers each
context chunk and asks the model to cite the numbers it uses; the guardrail
then walks each sentence of the answer and checks token-level overlap with
the retrieved context. Cheap, deterministic, regression-safe.

## Data flow per query

1. Embed the query.
2. Dense top-K from ChromaDB.
3. Sparse top-K from BM25.
4. Merge with RRF → unified candidate list.
5. (optional) Cross-encoder rerank → final top-N.
6. Render prompt with numbered sources.
7. LLM generates an answer.
8. Guardrail checks per-sentence grounding.
9. Trace, cost, and per-stage timings are written to the logger / cost tracker.

## Configuration

All settings are read from environment variables prefixed `RAG_` (or a `.env`
file). See `rag_pipeline/config.py` for the schema. The `get_settings()`
helper is `lru_cache`-d so settings parse once per process.

## Extension points

| You want to | Implement |
|---|---|
| New file format | A loader function in `ingest/loader.py` |
| New chunking strategy | Subclass `Chunker` and add to `build_chunker` |
| New embedder | Subclass `Embedder` and update `build_embedder` |
| New vector store | Implement the `VectorStore` Protocol |
| New LLM backend | Add a branch in `Generator._call_*` |
| Custom guardrail | Add a function in `generation/guardrails.py` and call from `Generator.generate` |
| New eval metric | Add a function in `evaluation/*_metrics.py` and wire into `EvalRunner` |

## Observability model

- **Logs**: structured (`extra=`-driven) per stage, level-controlled by
  `RAG_LOG_LEVEL`. JSON output via `RAG_LOG_JSON=1`.
- **Cost**: `CostTracker` aggregates token usage and dollar cost per model.
  Prices live in `observability/cost_tracker.py:_PRICING` — keep that table
  in sync with provider rates.
- **Traces**: a `Trace` is a flat ordered list of `Span`s. Each span records
  `name`, `duration_ms`, and arbitrary `attributes`. Pipeline stages emit
  spans for `load`, `chunk`, `embed`, `write_vector_store`, `write_bm25`,
  `dense_retrieve`, `sparse_retrieve`, `rerank`, and `generate`.
