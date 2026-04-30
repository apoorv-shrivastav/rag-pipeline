"""Command-line interface for the RAG pipeline.

Run `rag --help` for the full list of subcommands.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from rag_pipeline.config import get_settings
from rag_pipeline.embeddings.base import build_embedder
from rag_pipeline.evaluation.eval_runner import EvalRunner
from rag_pipeline.generation.generator import Generator
from rag_pipeline.ingest.pipeline import IngestPipeline
from rag_pipeline.observability.cost_tracker import CostTracker
from rag_pipeline.observability.logger import get_logger
from rag_pipeline.retrieval.bm25 import BM25Index
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.retrieval.reranker import CrossEncoderReranker
from rag_pipeline.retrieval.vector_store import ChromaVectorStore

app = typer.Typer(help="Production-shaped RAG pipeline.")
console = Console()
log = get_logger("cli")


def _bm25_path() -> Path:
    s = get_settings()
    return Path(s.vector_store_path) / "bm25.jsonl"


def _components(*, with_reranker: bool = False):
    s = get_settings()
    embedder = build_embedder(s)
    vstore = ChromaVectorStore(path=s.vector_store_path, collection_name=s.collection_name)
    bm25 = BM25Index(persist_path=_bm25_path())
    reranker = CrossEncoderReranker(model=s.reranker_model) if with_reranker else None
    return s, embedder, vstore, bm25, reranker


@app.command()
def ingest(
    path: str = typer.Argument(..., help="File or directory to ingest."),
    chunking: str = typer.Option("recursive", help="Chunking strategy: fixed | recursive | semantic."),
    chunk_size: int = typer.Option(512, help="Target chunk size (characters)."),
    overlap: int = typer.Option(64, help="Chunk overlap (characters)."),
) -> None:
    """Ingest documents into the index."""
    _, embedder, vstore, bm25, _ = _components()
    pipeline = IngestPipeline(embedder=embedder, vector_store=vstore, bm25_index=bm25)
    result = pipeline.run(
        path, chunking_strategy=chunking, chunk_size=chunk_size, overlap=overlap
    )
    console.print(
        f"[green]Ingest complete[/green]: "
        f"{result.documents_loaded} docs → {result.chunks_written} chunks "
        f"in {result.trace.to_dict()['total_ms']:.1f} ms"
    )


@app.command()
def query(
    question: str = typer.Argument(..., help="The question to answer."),
    top_k: int = typer.Option(5, help="Number of chunks to return / pass to generator."),
    rerank: bool = typer.Option(False, help="Apply cross-encoder reranking."),
    no_generate: bool = typer.Option(False, "--no-generate", help="Skip LLM generation."),
) -> None:
    """Run a single query end-to-end."""
    s, embedder, vstore, bm25, reranker = _components(with_reranker=rerank)
    if vstore.count() == 0:
        console.print("[red]Index is empty. Run `rag ingest <path>` first.[/red]")
        raise typer.Exit(code=1)

    retriever = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)
    retrieved = retriever.retrieve(question, top_k=max(top_k * 5, 25) if rerank else top_k)
    if reranker is not None:
        retrieved = reranker.rerank(question, retrieved, top_k=top_k)
    else:
        retrieved = retrieved[:top_k]

    table = Table(title="Retrieved chunks")
    table.add_column("#", justify="right")
    table.add_column("source")
    table.add_column("section")
    table.add_column("score", justify="right")
    table.add_column("rerank", justify="right")
    table.add_column("preview")
    for i, c in enumerate(retrieved, start=1):
        table.add_row(
            str(i),
            str(c.metadata.get("source", "?")).split("/")[-1],
            str(c.metadata.get("section") or "—"),
            f"{c.score:.4f}",
            f"{c.rerank_score:.4f}" if c.rerank_score is not None else "—",
            (c.text[:100] + "…") if len(c.text) > 100 else c.text,
        )
    console.print(table)

    if no_generate:
        return

    cost = CostTracker()
    gen = Generator(settings=s, cost_tracker=cost)
    result = gen.generate(question, retrieved)
    console.print("\n[bold]Answer[/bold]:")
    console.print(result.answer)
    console.print("\n[bold]Sources[/bold]:")
    for src in result.sources:
        console.print(f"  [{src['number']}] {src['source']}" + (f" — {src['section']}" if src.get("section") else ""))
    g = result.guardrail
    flag = "[green]grounded[/green]" if g.overall_grounded else "[yellow]some sentences unsupported[/yellow]"
    console.print(f"\nGuardrail: {flag} (score={g.grounding_score})")
    if g.unsupported_sentences:
        for s_ in g.unsupported_sentences:
            console.print(f"  [yellow]?[/yellow] {s_}")
    console.print(f"\nCost: ${cost.total_cost_usd:.6f} ({cost.total_tokens} tokens)")


@app.command()
def eval(
    test_set: str = typer.Argument(..., help="Path to JSONL test set."),
    top_k: int = typer.Option(5),
    rerank: bool = typer.Option(False, "--rerank/--no-rerank"),
    no_generate: bool = typer.Option(False, "--no-generate"),
) -> None:
    """Run retrieval (and optionally generation) eval over a labeled test set."""
    _, embedder, vstore, bm25, reranker = _components(with_reranker=rerank)
    if vstore.count() == 0:
        console.print("[red]Index is empty. Run `rag ingest <path>` first.[/red]")
        raise typer.Exit(code=1)

    retriever = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)
    generator = None if no_generate else Generator()
    runner = EvalRunner(retriever=retriever, generator=generator, reranker=reranker)
    report = runner.run(test_set, top_k=top_k, run_generation=not no_generate)

    table = Table(title=f"Eval ({len(report.per_query)} queries)")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for k, v in report.aggregate.items():
        table.add_row(k, f"{v:.4f}")
    console.print(table)


@app.command()
def stats() -> None:
    """Show index statistics."""
    _, _, vstore, bm25, _ = _components()
    chunks = vstore.all_chunks()
    sources = {c.metadata.get("source", "?") for c in chunks}
    avg = mean(len(c.text) for c in chunks) if chunks else 0
    table = Table(title="Index stats")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("documents", str(len(sources)))
    table.add_row("vector chunks", str(vstore.count()))
    table.add_row("bm25 chunks", str(bm25.count()))
    table.add_row("avg chunk size (chars)", f"{avg:.1f}")
    console.print(table)


@app.command()
def reset() -> None:
    """Wipe the index. Asks for confirmation."""
    if not typer.confirm("This will delete the local index. Continue?"):
        raise typer.Exit()
    _, _, vstore, bm25, _ = _components()
    vstore.reset()
    bm25.reset()
    console.print("[green]Index reset.[/green]")


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
