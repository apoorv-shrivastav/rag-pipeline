# rag-pipeline

A production-shaped RAG pipeline with hybrid retrieval, reranking, and built-in evaluation.

Most RAG tutorials stop at "embed and retrieve." This project includes the parts that
matter in production: chunking strategies you can compare, retrieval metrics you can
measure, reranking that improves precision, and observability that tells you what's
actually happening.

## What's in here

| Layer | Pieces |
|---|---|
| **Ingest** | PDF / Markdown / HTML / text loaders, three pluggable chunking strategies (fixed, recursive, semantic), metadata extraction |
| **Embeddings** | Pluggable interface with OpenAI and local sentence-transformers backends |
| **Retrieval** | ChromaDB vector store, BM25 sparse index, hybrid retrieval with Reciprocal Rank Fusion, cross-encoder reranker |
| **Generation** | Source-attributed prompts, configurable LLM (OpenAI or Anthropic), guardrails for hallucination detection |
| **Evaluation** | Retrieval metrics (MRR, Recall@K, Precision@K, NDCG) + generation metrics (faithfulness, answer relevance, context utilization) |
| **Observability** | Structured per-stage logging, token + cost tracking, simple trace/span model |

## Install

```bash
pip install -e .[dev]
```

You'll need an `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`) if you use the API-backed
embedder or generator. The defaults use local sentence-transformers for embeddings
so you can run the pipeline end-to-end with no API keys.

## Quick start

```bash
# 1. Ingest a folder of documents
rag ingest ./sample_docs --chunking recursive --chunk-size 512

# 2. Ask a question
rag query "What does Acme's refund policy cover?" --top-k 5 --rerank

# 3. Run evaluation against a labeled test set
rag eval rag_pipeline/evaluation/test_sets/sample_qa.jsonl

# 4. Inspect index stats
rag stats
```

## CLI

```text
rag ingest <path> [--chunking fixed|recursive|semantic] [--chunk-size N] [--overlap N]
rag query "<question>" [--top-k N] [--rerank] [--no-generate]
rag eval <test_set.jsonl> [--top-k N] [--rerank]
rag stats
```

## Configuration

Configuration is via environment variables (12-factor) or a `.env` file.
See `rag_pipeline/config.py` for the full schema. Key knobs:

- `RAG_EMBEDDER` — `sentence-transformers` (default) or `openai`
- `RAG_GENERATOR` — `openai` (default) or `anthropic`
- `RAG_VECTOR_STORE_PATH` — where ChromaDB persists (default `./.rag_index`)
- `RAG_HYBRID_DENSE_WEIGHT` / `RAG_HYBRID_SPARSE_WEIGHT` — RRF blend weights
- `RAG_RERANKER_MODEL` — cross-encoder model name

## Architecture

See `docs/architecture.md` for the full pipeline diagram and component contracts.

## Why these choices

- **ChromaDB** for the default vector store — local, embedded, no infra to stand up.
  The `VectorStore` protocol means you can swap to FAISS / pgvector / Qdrant later
  without touching upstream code.
- **Hybrid retrieval** because dense embeddings miss exact-match queries and rare
  tokens; BM25 catches them. RRF is parameter-light and beats most learned blends
  on small corpora.
- **Reranking** because top-K from any first-stage retriever is noisy. A cross-encoder
  re-scoring the top-50 down to top-5 typically lifts precision noticeably without
  blowing the latency budget.
- **Built-in evaluation** because you cannot tune what you don't measure. The
  `evaluation/` package gives you the same metrics published RAG benchmarks use,
  computed against your own labeled data.

## Testing

```bash
pytest
```

## License

MIT.
