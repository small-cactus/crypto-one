# HARDCODED DATABASE URL - EDIT THIS TO MATCH YOUR POSTGRES CONNECTION
DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

import os
import asyncpg
import asyncio
from rich.console import Console, Group
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.align import Align
from rich.text import Text
from rich.progress import Progress, BarColumn, TextColumn, ProgressColumn
from rich.rule import Rule
from rich import box
import time

console = Console()

GOAL_SWAPS = 1_000_000

async def fetch_stats():
    try:
        conn = await asyncpg.connect(DB_URL)
        stats = {}
        stats['swaps'] = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps;")
        stats['wallets'] = await conn.fetchval("SELECT COUNT(*) FROM wallets_seen;")
        stats['tokens'] = await conn.fetchval("SELECT COUNT(*) FROM tokens_seen;")
        stats['wallet_token_links'] = await conn.fetchval("SELECT COUNT(*) FROM wallet_holds_token;")
        await conn.close()
        return stats
    except Exception as e:
        return {"error": str(e)}

def make_metrics_table(stats):
    swaps = stats['swaps']
    wallets = stats['wallets']
    tokens = stats['tokens']
    wallet_token_links = stats['wallet_token_links']
    swaps_per_wallet = swaps / wallets if wallets else 0
    tokens_per_wallet = tokens / wallets if wallets else 0
    swaps_per_token = swaps / tokens if tokens else 0
    links_per_wallet = wallet_token_links / wallets if wallets else 0
    mtable = Table(title="[bold yellow]✨ Cool Metrics ✨[/bold yellow]", box=box.ROUNDED, border_style="yellow", show_edge=True, show_header=True)
    mtable.add_column("[bold cyan]Metric[/bold cyan]", style="cyan", justify="right")
    mtable.add_column("[bold green]Value[/bold green]", style="green", justify="right")
    mtable.add_row("[magenta]Swaps per Wallet[/magenta]", f"[bold white]{swaps_per_wallet:,.2f}[/bold white]")
    mtable.add_row("[cyan]Tokens per Wallet[/cyan]", f"[bold white]{tokens_per_wallet:,.2f}[/bold white]")
    mtable.add_row("[green]Swaps per Token[/green]", f"[bold white]{swaps_per_token:,.2f}[/bold white]")
    mtable.add_row("[yellow]Links per Wallet[/yellow]", f"[bold white]{links_per_wallet:,.2f}[/bold white]")
    return mtable

def make_progress_bar(swaps):
    percent = min(swaps / GOAL_SWAPS, 1.0)
    bar = Progress(
        TextColumn("[bold blue]Progress to 1M Swaps:[/bold blue]"),
        BarColumn(bar_width=40, complete_style="bold magenta", finished_style="bold green"),
        TextColumn("[bold white]{task.percentage:>5.1f}%[/bold white]"),
        TextColumn("[green]{task.completed:,}[/green]/[yellow]{task.total:,}[/yellow]"),
        expand=True,
        transient=True
    )
    task_id = bar.add_task("swaps", total=GOAL_SWAPS, completed=swaps)
    return bar, task_id

def make_dashboard(stats, last_update=None):
    if "error" in stats:
        return Panel(f"[bold red]Error fetching stats:[/bold red]\n{stats['error']}", title="[red]DB Stats Dashboard[/red]", border_style="red", box=box.ROUNDED)
    # Big graphical header
    header = Text("""
  ██████╗██████╗ ██╗   ██╗██████╗ ████████╗ ██████╗        ██████╗ ███╗   ██╗███████╗
 ██╔════╝██╔══██╗╚██╗ ██╔╝██╔══██╗╚══██╔══╝██╔═══██╗      ██╔═══██╗████╗  ██║██╔════╝
 ██║     ██████╔╝ ╚████╔╝ ██████╔╝   ██║   ██║   ██║█████╗██║   ██║██╔██╗ ██║█████╗  
 ██║     ██╔══██╗  ╚██╔╝  ██╔═══╝    ██║   ██║   ██║╚════╝██║   ██║██║╚██╗██║██╔══╝  
 ╚██████╗██║  ██║   ██║   ██║        ██║   ╚██████╔╝      ╚██████╔╝██║ ╚████║███████╗
  ╚═════╝╚═╝  ╚═╝   ╚═╝   ╚═╝        ╚═╝    ╚═════╝        ╚═════╝ ╚═╝  ╚═══╝╚══════╝
""", style="bold blue", justify="center")
    subtitle = Text.from_markup("[bold magenta]The world's first custom AI powered crypto trade machine[/bold magenta]", justify="center")
    emoji_border = Text("💎🚀✨🦾🟣🟢🟡🟠🔵🟣🦾✨🚀💎", style="bold yellow", justify="center")
    # Fun summary line
    summary = Text.from_markup(
        f"[bold green]CRYPTO-ONE has saved [yellow]{stats['wallets']:,}[/yellow] wallets, discovered [cyan]{stats['tokens']:,}[/cyan] tokens, and tracked [magenta]{stats['swaps']:,}[/magenta] swaps![/bold green]",
        justify="center"
    )
    # Main stats table
    table = Table(title="[bold cyan]Live Solana DB Stats[/bold cyan]", box=box.ROUNDED, border_style="bright_blue")
    table.add_column("[bold magenta]Metric[/bold magenta]", style="bold magenta", justify="right")
    table.add_column("[bold green]Count[/bold green]", style="bold green", justify="right")
    table.add_row("[yellow]Total Swaps[/yellow]", f"[bold white]{stats['swaps']:,}[/bold white]")
    table.add_row("[cyan]Unique Wallets[/cyan]", f"[bold white]{stats['wallets']:,}[/bold white]")
    table.add_row("[green]Unique Tokens[/green]", f"[bold white]{stats['tokens']:,}[/bold white]")
    table.add_row("[magenta]Wallet-Token Links[/magenta]", f"[bold white]{stats['wallet_token_links']:,}[/bold white]")
    # Cool metrics
    mtable = make_metrics_table(stats)
    # Progress bar
    bar, task_id = make_progress_bar(stats['swaps'])
    # Fun footer
    footer = Text(f"Last update: {last_update}   |   Made with ❤️ by CRYPTO-ONE", style="dim") if last_update else ""
    # Compose the panel with header, subtitle, emoji border, summary, progress bar, main table, metrics, and footer
    content = Group(
        Align.center(header),
        Align.center(subtitle),
        Align.center(emoji_border),
        Align.center(summary),
        Rule(style="bright_magenta"),
        Align.center(bar.get_renderable()),
        Rule(style="bright_blue"),
        Align.center(table),
        Rule(style="yellow"),
        Align.center(mtable),
    )
    panel = Panel(content, title="[bold blue]📊 CRYPTO-ONE DB Stats Dashboard[/bold blue]", subtitle=footer, border_style="blue", box=box.ROUNDED)
    return panel

async def main():
    refresh_interval = 2  # seconds
    with Live(console=console, refresh_per_second=4) as live:
        while True:
            stats = await fetch_stats()
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            live.update(make_dashboard(stats, last_update=now))
            await asyncio.sleep(refresh_interval)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold yellow]\nExiting DB Stats Dashboard. Goodbye![/bold yellow]") 