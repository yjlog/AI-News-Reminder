import asyncio
import os
from datetime import datetime, timedelta
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from ai_news_reminder.config import load_config
from ai_news_reminder.models import NewsItem, SourceResult

app = typer.Typer(
    name="ai-news",
    help="AI News Reminder — fetch and digest the latest AI news",
    no_args_is_help=False,
)
console = Console()


@app.callback(invoke_without_command=True)
def main(
    days: Annotated[
        Optional[int], typer.Option("--days", "-d", help="Number of days to look back")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Fetch and list items without writing file")
    ] = False,
    incremental: Annotated[
        bool, typer.Option("--incremental", help="Skip items already included in previous digests")
    ] = False,
    output: Annotated[
        Optional[str], typer.Option("--output", "-o", help="Output file path")
    ] = None,
    config: Annotated[
        Optional[str], typer.Option("--config", "-c", help="Path to TOML config file")
    ] = None,
    detail: Annotated[
        Optional[str], typer.Option("--detail", help="Summary detail level: brief, medium, deep")
    ] = None,
    language: Annotated[
        Optional[str],
        typer.Option("--language", "-l", help="Output language for summaries (en, zh, ja, etc.)"),
    ] = None,
):
    from pathlib import Path

    config_path = Path(config) if config else None
    output_path = Path(output) if output else None

    if detail is not None and detail not in ("brief", "medium", "deep"):
        console.print(f"[red]Invalid detail level: {detail}. Must be brief, medium, or deep.[/red]")
        raise typer.Exit(1)

    try:
        cfg = load_config(
            config_path=config_path,
            days=days,
            output=output_path,
            dry_run=dry_run,
            incremental=incremental,
            detail_level=detail,
            language=language,
        )
    except Exception as e:
        console.print(f"[red]Config error: {e}[/red]")
        raise typer.Exit(1)

    if not os.getenv("GITHUB_TOKEN"):
        console.print(
            "[yellow]GitHub token not configured. Rate limit: 60/hour. "
            "Set GITHUB_TOKEN in .env for 5000/hour.[/yellow]"
        )

    asyncio.run(_run(cfg))


async def _run(cfg):
    from ai_news_reminder.sources import get_enabled_sources

    adapters = get_enabled_sources(cfg)
    if not adapters:
        console.print("[yellow]No sources enabled. Check your config.[/yellow]")
        raise typer.Exit(0)

    results: list[SourceResult] = []

    with console.status("[bold green]Fetching news from sources..."):
        tasks = [adapter.fetch(cfg) for adapter in adapters]
        results = await asyncio.gather(*tasks)

    _print_source_summary(results)

    all_items = []
    for r in results:
        all_items.extend(r.items)

    if cfg.dry_run:
        _print_dry_run(all_items, results)
    else:
        from ai_news_reminder.pipeline import run_pipeline

        result = await run_pipeline(cfg)
        console.print(f"\n[green]Digest written to: {result.output_path}[/green]")
        if result.ai_used:
            console.print(
                f"  [cyan]{result.summarized_count}[/cyan] items summarized, "
                f"~{result.total_input_tokens:,} input tokens, "
                f"~{result.total_output_tokens:,} output tokens"
            )
        else:
            console.print("  [yellow]AI processing skipped (raw output)[/yellow]")


def _print_source_summary(results: list[SourceResult]):
    table = Table(title="Source Results")
    table.add_column("Source", style="cyan")
    table.add_column("Status", justify="center")
    table.add_column("Items", justify="right")
    table.add_column("Time", justify="right")

    for r in results:
        status_color = (
            "green" if r.status == "success" else "yellow" if r.status == "partial" else "red"
        )
        status_text = r.status.capitalize()
        table.add_row(
            r.source_name,
            f"[{status_color}]{status_text}[/{status_color}]",
            str(len(r.items)),
            f"{r.fetch_time:.1f}s",
        )
        if r.errors:
            for err in r.errors:
                table.add_row("", f"[red]{err}[/red]", "", "")

    console.print(table)


def _print_dry_run(items: list[NewsItem], results: list[SourceResult]):
    if not items:
        console.print("[yellow]No items fetched.[/yellow]")
        return

    from collections import defaultdict

    grouped: dict[str, list[NewsItem]] = defaultdict(list)
    for item in items:
        grouped[item.source_name].append(item)

    for source_name, source_items in grouped.items():
        console.print(f"\n[bold cyan]{source_name}[/bold cyan] ({len(source_items)} items)")
        console.print("-" * 60)
        for item in source_items[:10]:
            title = item.title[:80] + "..." if len(item.title) > 80 else item.title
            date_str = item.published_at.strftime("%Y-%m-%d") if item.published_at else "N/A"
            console.print(f"  {title}")
            console.print(f"  [dim]{date_str} | {item.url}[/dim]")
        if len(source_items) > 10:
            console.print(f"  [dim]... and {len(source_items) - 10} more[/dim]")

    success = sum(1 for r in results if r.status == "success")
    console.print(
        f"\nFetched [green]{len(items)}[/green] items from "
        f"[cyan]{success}[/cyan]/{len(results)} sources "
        f"(dry run — no file written)"
    )
