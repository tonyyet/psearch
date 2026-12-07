"""CLI: ``psearch sync`` / ``psearch query`` / ``psearch serve``."""

from __future__ import annotations

import asyncio
import json as jsonlib
import logging
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .config import ConfigError, domains_cache_path, load_config
from .history import load_cache, sync_history
from .pipeline import run_search
from .retrieval import RetrievalError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Search only the sites you actually visit.",
)
console = Console()
error_console = Console(stderr=True)


def _fail(message: str, code: int = 1) -> None:
    error_console.print(f"[bold red]error[/bold red] {message}")
    raise typer.Exit(code)


def _mode(value: Optional[str]) -> str:
    allowed = ("fast", "turbo", "basic")
    if value is None:
        return ""
    if value not in allowed:
        _fail(f"--mode must be one of {', '.join(allowed)}")
    return value


def _short_time(value: str | None) -> str:
    if not value:
        return ""
    try:
        from datetime import datetime

        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return value[:16]


@app.command()
def sync(
    browser: str = typer.Option("auto", "--browser", "-b", help="auto|chrome|chromium|edge|brave|firefox"),
    db_path: Optional[Path] = typer.Option(None, "--db-path", help="Explicit History / places.sqlite file"),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="How many domains to keep"),
    show: int = typer.Option(20, "--show", help="Rows to print"),
) -> None:
    """Read browser history and refresh the cached top domains."""
    try:
        config = load_config()
    except ConfigError as exc:
        _fail(str(exc))

    wanted = limit or config.history.limit
    started = time.perf_counter()
    try:
        cache = sync_history(
            browser=browser or config.history.browser,
            db_path=db_path or config.history.db_path,
            limit=wanted,
            exclude_domains=config.exclude_domains,
        )
    except FileNotFoundError as exc:
        _fail(str(exc))
    except OSError as exc:
        _fail(f"Could not read browser history: {exc}")

    elapsed = time.perf_counter() - started

    console.print()
    summary = Text()
    summary.append("synced ", style="dim")
    summary.append(f"{len(cache.domains)}", style="bold")
    summary.append(" domains from ", style="dim")
    summary.append(f"{cache.total_urls:,}", style="bold")
    summary.append(" urls in ", style="dim")
    summary.append(f"{elapsed:.2f}s", style="bold")
    console.print(summary)

    table = Table(box=None, pad_edge=False, show_edge=False)
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("domain", style="bold")
    table.add_column("visits", justify="right")
    table.add_column("share", width=18)

    peak = max((d.visits for d in cache.domains), default=1) or 1
    for index, item in enumerate(cache.domains[:show], start=1):
        filled = max(int(round(16 * item.visits / peak)), 1)
        table.add_row(
            str(index),
            item.domain,
            str(item.visits),
            f"[cyan]{'#' * filled}[/cyan][dim]{'.' * (16 - filled)}[/dim]",
        )
    if cache.domains:
        console.print()
        console.print(table)

    console.print()
    console.print(f"[dim]cache[/dim] {domains_cache_path()}")
    if cache.sources:
        console.print(f"[dim]from [/dim] {len(cache.sources)} database(s)", no_wrap=True)
        console.print(Text("     " + cache.sources[0], style="dim"), no_wrap=True, overflow="ellipsis")
    console.print()


@app.command()
def query(
    q: str = typer.Argument(..., help="What to search for"),
    top: Optional[int] = typer.Option(None, "--top", "-k", help="Results to return"),
    split: bool = typer.Option(True, "--split/--no-split", help="Two-bucket split + RRF"),
    rerank: bool = typer.Option(True, "--rerank/--no-rerank", help="Local cross-encoder reranking"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="fast|turbo|basic"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
) -> None:
    """Search your top domains."""
    try:
        config = load_config()
    except ConfigError as exc:
        _fail(str(exc))

    chosen_mode = _mode(mode) or config.retrieval.mode
    cached = load_cache()
    domains = cached.domains if cached else []
    synced_at = cached.generated_at if cached else None
    if not domains:
        _fail("No domain cache found. Run [bold]psearch sync[/bold] first.")

    try:
        response = asyncio.run(
            run_search(
                q,
                domains=domains,
                config=config,
                top_k=top,
                mode=chosen_mode,
                split=split,
                rerank=rerank,
            )
        )
    except RetrievalError as exc:
        _fail(str(exc))
    except ConfigError as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))

    if as_json:
        console.print_json(jsonlib.dumps(response.as_dict(), default=str))
        return

    lat = response.latency_ms
    console.print()
    header = Text(q, style="bold")
    header.append(f"   {lat.get('total', 0):.0f} ms", style="dim")
    console.print(header, no_wrap=True, overflow="ellipsis")

    facts = Text()
    facts.append(response.mode, style="cyan")
    facts.append(" · ")
    facts.append("split" if response.split else "single", style="cyan")
    facts.append(" · ")
    facts.append(response.scoring, style="cyan")
    facts.append(f" · {response.candidate_count} candidates", style="dim")
    console.print(facts)

    timing = Text(f"retrieval {lat.get('retrieval', 0):.0f} ms", style="dim")
    if lat.get("model", 0) > 40:
        timing.append(f" · model {lat['model']:.0f} ms", style="dim")
    timing.append(f" · rerank {lat.get('rerank', 0):.0f} ms", style="dim")
    timing.append(f" · {response.domains_used} domains", style="dim")
    if synced_at:
        timing.append(f" · synced {_short_time(synced_at)}", style="dim")
    console.print(timing, no_wrap=True, overflow="ellipsis")

    if not response.results:
        console.print()
        console.print("[yellow]No results inside your top domains.[/yellow]")
        console.print("[dim]Try --no-split, a broader query, or `psearch sync` to refresh.[/dim]")
        console.print()
        return

    for result in response.results:
        console.print()
        title = Text(f"{result.rank}. ", style="dim")
        title.append(result.candidate.title or result.candidate.url, style="bold")
        console.print(title)

        meta = Text()
        meta.append(f"   {result.candidate.domain}", style="cyan")
        meta.append(f" {result.candidate.path}", style="dim")
        console.print(meta)

        if result.candidate.excerpt:
            snippet = result.candidate.excerpt
            if len(snippet) > 300:
                snippet = snippet[:297].rstrip() + "…"
            console.print(Text(f"   {snippet}", style="dim"), overflow="fold")

        breakdown = Text()
        breakdown.append("   ")
        breakdown.append(f"{'rerank' if response.scoring == 'reranker' else 'native'} {result.rerank_score:.2f}", style="dim")
        breakdown.append(f" · prior {result.visit_prior:.2f} ({result.visits} visits)", style="dim")
        breakdown.append(f" · final {result.final_score:.3f}", style="dim")
        if result.decay < 1.0:
            breakdown.append(f" · decay x{result.decay:.2f}", style="yellow")
        console.print(breakdown)

        link = Text(f"   {result.candidate.url}", style=f"blue underline link {result.candidate.url}")
        console.print(link, no_wrap=True, overflow="ellipsis")

    for warning in response.warnings:
        console.print(f"[yellow]warning[/yellow] [dim]{warning}[/dim]")
    console.print()


@app.command()
def serve(
    host: Optional[str] = typer.Option(None, "--host", help="Bind address"),
    port: Optional[int] = typer.Option(None, "--port", "-p", help="Port"),
    open_browser: bool = typer.Option(False, "--open", help="Open the UI in your browser"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes (dev)"),
) -> None:
    """Start the local web UI."""
    import uvicorn

    from .web.app import create_app

    try:
        config = load_config()
    except ConfigError as exc:
        _fail(str(exc))

    bind_host = host or config.server.host
    bind_port = port or config.server.port
    application = create_app()
    url = f"http://{bind_host}:{bind_port}"

    console.print()
    console.print(f"[bold]psearch[/bold] [dim]serving[/dim] [cyan]{url}[/cyan]")
    console.print("[dim]ctrl-c to stop[/dim]")
    console.print()

    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(application, host=bind_host, port=bind_port, log_level="warning", reload=reload)


def main() -> None:  # pragma: no cover - console entry point
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
