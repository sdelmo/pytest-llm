from __future__ import annotations

import click
from rich.console import Console
from rich.table import Table
from rich import box

from pytest_llm.config import load_config
from pytest_llm.store import ResultStore


console = Console()


@click.group()
def cli() -> None:
    """pytest-llm quality reporting tools."""


@cli.command("report")
@click.option("--db", default=None, help="Path to results database.")
@click.option("--test", default=None, help="Filter to a specific test node id.")
@click.option("--history", default=None, type=int, help="Show last N runs for --test.")
def report_cmd(db: str | None, test: str | None, history: int | None) -> None:
    """Print a rich quality report table."""
    cfg = load_config()
    db_path = db or cfg.db_path

    store = ResultStore(db_path)

    if test and history:
        _show_history(store, test, history)
        return

    if test:
        rows = store.get_history(test, limit=1)
        if not rows:
            console.print(f"[yellow]No results found for {test!r}[/yellow]")
            return
        all_rows = rows
    else:
        all_rows = store.get_all_latest()

    if not all_rows:
        console.print("[yellow]No results found. Run some tests first.[/yellow]")
        return

    _print_summary_table(store, all_rows)


def _print_summary_table(store: ResultStore, latest_rows: list[dict]) -> None:
    table = Table(
        title="pytest-llm Quality Report",
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("TEST", style="dim", no_wrap=False, max_width=60)
    table.add_column("LATEST SCORE", justify="right")
    table.add_column("TREND", justify="right")
    table.add_column("RUNS", justify="right")
    table.add_column("STATUS", justify="center")

    passed_count = 0
    total_count = len(latest_rows)

    for row in latest_rows:
        node_id = row["test_node_id"]
        latest_score = row["score"]
        passed = bool(row["passed"])

        history = store.get_history(node_id, limit=20)
        runs = len(history)
        trend_str = _compute_trend(history)

        status = "[green]✓ PASS[/green]" if passed else "[red]✗ FAIL[/red]"
        score_str = f"{latest_score:.2f}"
        if passed:
            passed_count += 1

        table.add_row(node_id, score_str, trend_str, str(runs), status)

    console.print(table)
    console.print(f"\nOverall: [bold]{passed_count}/{total_count}[/bold] tests passing\n")


def _compute_trend(history: list[dict]) -> str:
    if len(history) < 2:
        return "→  0.00"

    latest = history[0]["score"]
    # Average the previous 3 runs rather than just the last one to smooth out noise
    previous = history[1:4]
    if not previous:
        return "→  0.00"

    avg_prev = sum(r["score"] for r in previous) / len(previous)
    delta = latest - avg_prev

    if delta > 0.005:
        return f"[green]↑ +{delta:.2f}[/green]"
    elif delta < -0.005:
        return f"[red]↓ -{abs(delta):.2f}[/red]"
    else:
        return f"→  {delta:+.2f}"


def _show_history(store: ResultStore, test_node_id: str, limit: int) -> None:
    rows = store.get_history(test_node_id, limit=limit)
    if not rows:
        console.print(f"[yellow]No results found for {test_node_id!r}[/yellow]")
        return

    table = Table(
        title=f"History: {test_node_id}",
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
    )
    table.add_column("RUN AT")
    table.add_column("COMMIT")
    table.add_column("SCORE", justify="right")
    table.add_column("STATUS", justify="center")

    for row in rows:
        passed = bool(row["passed"])
        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        commit = row["git_commit"] or "—"
        table.add_row(row["run_at"], commit, f"{row['score']:.2f}", status)

    console.print(table)


@cli.command("baseline")
def baseline_cmd() -> None:
    """(v0.2) Suggest baseline thresholds from accumulated results."""
    console.print(
        "Baseline calibration coming in v0.2. Run your tests first to accumulate "
        "results, then thresholds will be suggested automatically."
    )
