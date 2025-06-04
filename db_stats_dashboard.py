REFRESH_INTERVAL_SECONDS = 2  # Fast updates for live dashboard
DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"
GOAL_SWAPS = 870_000  # Target for ETA calculation
MOVING_WINDOW_SECONDS = 300  # 5-minute moving average for ETA

import os
import asyncpg
import asyncio
from rich.console import Console, Group
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.align import Align
from rich.text import Text
from rich.progress import Progress, BarColumn, TextColumn
from rich.rule import Rule
from rich import box
import time
from rich.columns import Columns

console = Console()

# --- SESSION STATE ---
session_counters = {
    'labeled_swaps': 0,
    'paired_trades': 0,
    'unmatched_labeled': 0,
    'last_labeled_swaps': 0,
    'last_paired_trades': 0,
    'last_unmatched_labeled': 0,
}
start_time = time.time()
# For moving average ETA
moving_window_samples = []  # List of (timestamp, labeled_swaps)

async def fetch_stats():
    """Fetches pipeline stats for the dashboard."""
    try:
        conn = await asyncpg.connect(DB_URL)
        stats = {}
        
        # --- CORE COUNTS (Updated to reflect current system) ---
        stats['total_swaps'] = int(await conn.fetchval("SELECT COUNT(*) FROM raw_swaps;") or 0)
        # Current system metric: swaps with roi_24h labels (not old matched_trades)
        stats['labeled_swaps'] = int(await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE roi_24h IS NOT NULL;") or 0)
        stats['unlabeled_swaps'] = stats['total_swaps'] - stats['labeled_swaps']
        
        # Recent labeling activity (current system working)
        stats['labeled_last_hour'] = int(await conn.fetchval(
            "SELECT COUNT(*) FROM raw_swaps WHERE roi_24h IS NOT NULL AND last_attempt >= NOW() - INTERVAL '1 hour';"
        ) or 0)
        stats['labeled_last_10min'] = int(await conn.fetchval(
            "SELECT COUNT(*) FROM raw_swaps WHERE roi_24h IS NOT NULL AND last_attempt >= NOW() - INTERVAL '10 minutes';"
        ) or 0)
        
        # Individual buy/sell counts (the 50k+50k you mentioned)
        stats['labeled_buys'] = int(await conn.fetchval(
            "SELECT COUNT(*) FROM raw_swaps WHERE swap_type = 'buy' AND roi_24h IS NOT NULL;"
        ) or 0)
        stats['labeled_sells'] = int(await conn.fetchval(
            "SELECT COUNT(*) FROM raw_swaps WHERE swap_type = 'sell' AND roi_24h IS NOT NULL;"
        ) or 0)
        
        # Pairing gap analysis
        pairing_gap_stats = await conn.fetchrow("""
            WITH wallet_token_stats AS (
                SELECT wallet_pk, mint_out,
                       COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as buys,
                       COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as sells
                FROM raw_swaps 
                WHERE roi_24h IS NOT NULL 
                GROUP BY wallet_pk, mint_out
            )
            SELECT 
                COUNT(*) as total_wallet_token_pairs,
                COUNT(*) FILTER (WHERE buys > 0 AND sells = 0) as buy_only_pairs,
                COUNT(*) FILTER (WHERE buys = 0 AND sells > 0) as sell_only_pairs,
                COUNT(*) FILTER (WHERE buys > 0 AND sells > 0) as pairable_pairs
            FROM wallet_token_stats;
        """)
        
        stats['total_wallet_token_pairs'] = int(pairing_gap_stats['total_wallet_token_pairs'] or 0)
        stats['buy_only_pairs'] = int(pairing_gap_stats['buy_only_pairs'] or 0)
        stats['sell_only_pairs'] = int(pairing_gap_stats['sell_only_pairs'] or 0)
        stats['pairable_pairs_check'] = int(pairing_gap_stats['pairable_pairs'] or 0)  # Should match potential_pairable_pairs
        
        # Pairing potential metrics (current system readiness)
        pairing_stats = await conn.fetchrow("""
            WITH pairable_pairs AS (
                SELECT wallet_pk, mint_out,
                       COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                       COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells
                FROM raw_swaps 
                WHERE roi_24h IS NOT NULL 
                GROUP BY wallet_pk, mint_out
                HAVING COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) > 0 
                   AND COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) > 0
            )
            SELECT COUNT(*) as potential_pairable_pairs,
                   SUM(labeled_buys) as total_pairable_buys,
                   SUM(labeled_sells) as total_pairable_sells
            FROM pairable_pairs;
        """)
        
        stats['potential_pairable_pairs'] = int(pairing_stats['potential_pairable_pairs'] or 0)
        stats['total_pairable_buys'] = int(pairing_stats['total_pairable_buys'] or 0)  
        stats['total_pairable_sells'] = int(pairing_stats['total_pairable_sells'] or 0)
        
        # Legacy matched_trades count (for comparison) 
        stats['old_matched_trades'] = int(await conn.fetchval("SELECT COUNT(*) FROM matched_trades;") or 0)
        stats['old_matched_trades_latest'] = await conn.fetchval("SELECT MAX(created_at) FROM matched_trades;")
        
        # Total paired swaps from current labeled data
        stats['paired_swaps'] = int(stats['total_pairable_buys'] + stats['total_pairable_sells'])
        
        # --- CUMULATIVE SESSION ACTIVITY (Updated) ---
        current_labeled = int(stats['labeled_swaps'])
        diff_labeled = max(0, current_labeled - session_counters['last_labeled_swaps'])
        session_counters['labeled_swaps'] += diff_labeled
        session_counters['last_labeled_swaps'] = current_labeled
        
        # Track pairing potential instead of old matched_trades
        current_pairable = int(stats['potential_pairable_pairs'])
        diff_pairable = max(0, current_pairable - session_counters['last_paired_trades'])
        session_counters['paired_trades'] += diff_pairable  # Reuse counter name for pairable pairs
        session_counters['last_paired_trades'] = current_pairable
        
        current_unmatched = int(await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE roi_24h = 0.0;") or 0)
        diff_unmatched = max(0, current_unmatched - session_counters['last_unmatched_labeled'])
        session_counters['unmatched_labeled'] += diff_unmatched
        session_counters['last_unmatched_labeled'] = current_unmatched
        
        # --- SWAP TYPES (Recent activity from current system) ---
        swap_types_recent = await conn.fetch("""
            SELECT swap_type, COUNT(*) as count, AVG(price_in_sol) as avg_price
            FROM raw_swaps 
            WHERE swap_type IS NOT NULL AND last_attempt >= NOW() - INTERVAL '1 hour'
            GROUP BY swap_type
            ORDER BY count DESC
        """)
        stats['swap_types_recent'] = {}
        for row in swap_types_recent:
            avg_price = float(row['avg_price']) if row['avg_price'] else 0.0
            stats['swap_types_recent'][row['swap_type']] = {
                'count': int(row['count']),
                'avg_price': avg_price
            }
        
        # --- PRICE STATS (From current labeled swaps) ---
        price_stats_recent = await conn.fetchrow("""
            SELECT AVG(price_in_sol) as avg_price_sol, 
                   MIN(price_in_sol) as min_price_sol, 
                   MAX(price_in_sol) as max_price_sol
            FROM raw_swaps 
            WHERE price_in_sol IS NOT NULL AND roi_24h IS NOT NULL
        """)
        
        # Convert Decimal to float for price stats
        if price_stats_recent:
            stats['avg_price_sol'] = float(price_stats_recent['avg_price_sol']) if price_stats_recent['avg_price_sol'] else 0.0
            stats['min_price_sol'] = float(price_stats_recent['min_price_sol']) if price_stats_recent['min_price_sol'] else 0.0
            stats['max_price_sol'] = float(price_stats_recent['max_price_sol']) if price_stats_recent['max_price_sol'] else 0.0
        else:
            stats['avg_price_sol'] = 0.0
            stats['min_price_sol'] = 0.0
            stats['max_price_sol'] = 0.0
        
        await conn.close()
        return stats
    except Exception as e:
        console.print(f"[bold red]DB Fetch Error: {e}[/bold red]")
        return {"error": str(e)}

# --- DASHBOARD RENDERING ---
def make_summary_panel(stats, eta_str):
    """Summary panel with pipeline progress, health, and ETA."""
    total = int(stats.get('total_swaps', 0))
    labeled = int(stats.get('labeled_swaps', 0))
    paired = int(stats.get('paired_swaps', 0))
    unmatched = int(stats.get('unlabeled_swaps', 0))
    pairable_pairs = int(stats.get('potential_pairable_pairs', 0))
    labeled_hour = int(stats.get('labeled_last_hour', 0))
    labeled_10min = int(stats.get('labeled_last_10min', 0))
    
    # Individual buy/sell counts
    labeled_buys = int(stats.get('labeled_buys', 0))
    labeled_sells = int(stats.get('labeled_sells', 0))
    
    percent_labeled = (labeled / total * 100) if total else 0
    
    progress = Progress(
        TextColumn("[bold blue]ROI Labeled:[/bold blue]"),
        BarColumn(bar_width=20, complete_style="bold green", finished_style="bold green"),
        TextColumn("{task.percentage:>4.1f}%"),
        expand=True,
        transient=True
    )
    task_id = progress.add_task("labeled", total=total, completed=labeled)
    
    table = Table.grid(padding=(0,1))
    table.add_column(justify="right")
    table.add_column(justify="left")
    
    table.add_row("[bold green]Total Swaps[/bold green]", f"{total:,}")
    table.add_row("[bold blue]ROI Labeled[/bold blue]", f"{labeled:,} ({percent_labeled:.1f}%)")
    table.add_row("[bold bright_green]🟢 Buys[/bold bright_green]", f"{labeled_buys:,}")
    table.add_row("[bold bright_red]🔴 Sells[/bold bright_red]", f"{labeled_sells:,}")
    table.add_row("[bold cyan]Pairable Pairs[/bold cyan]", f"{pairable_pairs:,}")
    table.add_row("[bold magenta]Ready-to-Pair[/bold magenta]", f"{paired:,}")
    table.add_row("[bold bright_green]⚡ Last Hour[/bold bright_green]", f"{labeled_hour:,}")
    table.add_row("[bold bright_green]⚡ Last 10min[/bold bright_green]", f"{labeled_10min:,}")
    table.add_row("[bold white]ETA to 870k[/bold white]", eta_str)
    
    group = Group(
        Align.center(table),
        Align.center(progress.get_renderable()),
    )
    
    return Panel(group, title="[bold green]🚀 Pipeline Summary[/bold green]", border_style="green", box=box.ROUNDED)

def make_session_activity_table():
    table = Table(title=f"[bold yellow]⚡ Session Activity (Since Start)[/bold yellow]", box=box.ROUNDED, border_style="yellow")
    table.add_column("[bold cyan]Metric[/bold cyan]", style="cyan", justify="right")
    table.add_column("[bold green]Count[/bold green]", style="green", justify="right")
    
    table.add_row("New ROI Labeled Swaps", f"{session_counters['labeled_swaps']:,}")
    table.add_row("New Pairable Pairs", f"{session_counters['paired_trades']:,}")  # Reused counter for pairable pairs
    table.add_row("New Unmatched Labeled", f"{session_counters['unmatched_labeled']:,}")
    
    return table

def make_system_comparison_table(stats):
    """Shows comparison between old matched_trades system vs current roi_24h system."""
    table = Table(title=f"[bold blue]🔄 System Status: Old vs Current[/bold blue]", box=box.ROUNDED, border_style="blue")
    table.add_column("[bold cyan]System[/bold cyan]", style="cyan", justify="right")
    table.add_column("[bold green]Records[/bold green]", style="green", justify="right") 
    table.add_column("[bold yellow]Latest Activity[/bold yellow]", style="yellow", justify="right")
    
    old_count = stats.get('old_matched_trades', 0)
    old_latest = stats.get('old_matched_trades_latest', 'Never')
    if old_latest and old_latest != 'Never':
        try:
            # Format the timestamp
            if isinstance(old_latest, str):
                old_latest_str = old_latest[:19]  # Take first 19 chars (YYYY-MM-DD HH:MM:SS)
            else:
                old_latest_str = str(old_latest)[:19]
        except:
            old_latest_str = str(old_latest)
    else:
        old_latest_str = "Never"
        
    current_labeled = stats.get('labeled_swaps', 0)
    recent_10min = stats.get('labeled_last_10min', 0)
    
    table.add_row("📚 Old matched_trades", f"{old_count:,}", old_latest_str)
    table.add_row("🚀 Current ROI labeling", f"{current_labeled:,}", f"{recent_10min:,} in last 10min")
    
    # Status indicators
    old_status = "🔴 Stale" if old_count > 0 else "⚪ Empty"
    current_status = "🟢 Active" if recent_10min > 0 else "🟡 Idle"
    
    table.add_row("", "", "")  # Spacer
    table.add_row("Old System Status", old_status, "")
    table.add_row("Current System Status", current_status, "")
    
    return table

def make_swap_types_table(stats):
    table = Table(title=f"[bold yellow]📊 Swap Types (Recent Hour)[/bold yellow]", box=box.ROUNDED, border_style="yellow")
    table.add_column("[bold cyan]Type[/bold cyan]", style="cyan", justify="right")
    table.add_column("[bold green]Count[/bold green]", style="green", justify="right")
    table.add_column("[bold magenta]Avg Price (SOL)[/bold magenta]", style="magenta", justify="right")
    
    for swap_type, data in stats.get('swap_types_recent', {}).items():
        emoji = "🟢" if swap_type == "buy" else "🔴" if swap_type == "sell" else "⚪"
        avg_price = data.get('avg_price', 0.0) or 0.0
        price_str = f"{avg_price:.9f}" if avg_price else "N/A"
        table.add_row(f"{emoji} {swap_type.upper()}", f"{data['count']:,}", price_str)
    
    if not stats.get('swap_types_recent'):
        table.add_row("[dim]No recent activity[/dim]", "", "")
    
    return table

def make_price_stats_table(stats):
    table = Table(title=f"[bold green]💸 Price Stats (ROI Labeled)[/bold green]", box=box.ROUNDED, border_style="green")
    table.add_column("[bold cyan]Metric[/bold cyan]", style="cyan", justify="right")
    table.add_column("[bold yellow]Value[/bold yellow]", style="yellow", justify="right")
    
    avg_price = stats.get('avg_price_sol', 0.0) or 0.0
    min_price = stats.get('min_price_sol', 0.0) or 0.0
    max_price = stats.get('max_price_sol', 0.0) or 0.0
    
    table.add_row("Average Price (SOL)", f"{avg_price:.9f}")
    table.add_row("Min Price (SOL)", f"{min_price:.9f}")
    table.add_row("Max Price (SOL)", f"{max_price:.9f}")
    
    if avg_price == 0 and min_price == 0 and max_price == 0:
         table.add_row("[dim]No price data[/dim]", "")
         
    return table

def make_pairing_gap_table(stats):
    """Explains why there are many individual buys/sells but few pairable pairs."""
    table = Table(title=f"[bold yellow]🔍 Why So Few Pairs? (Gap Analysis)[/bold yellow]", box=box.ROUNDED, border_style="yellow")
    table.add_column("[bold cyan]Category[/bold cyan]", style="cyan", justify="right")
    table.add_column("[bold green]Count[/bold green]", style="green", justify="right")
    table.add_column("[bold magenta]Explanation[/bold magenta]", style="magenta", justify="left")
    
    labeled_buys = stats.get('labeled_buys', 0)
    labeled_sells = stats.get('labeled_sells', 0)
    total_individual = labeled_buys + labeled_sells
    
    total_pairs = stats.get('total_wallet_token_pairs', 0)
    buy_only = stats.get('buy_only_pairs', 0)
    sell_only = stats.get('sell_only_pairs', 0)
    pairable = stats.get('potential_pairable_pairs', 0)
    
    # Calculate percentages
    buy_only_pct = (buy_only / total_pairs * 100) if total_pairs else 0
    sell_only_pct = (sell_only / total_pairs * 100) if total_pairs else 0
    pairable_pct = (pairable / total_pairs * 100) if total_pairs else 0
    
    table.add_row("📊 Total Individual Txns", f"{total_individual:,}", "All labeled buys + sells")
    table.add_row("👥 Wallet/Token Pairs", f"{total_pairs:,}", "Unique wallet+token combinations")
    table.add_row("", "", "")  # Spacer
    
    table.add_row("🟢 Buy-Only Pairs", f"{buy_only:,} ({buy_only_pct:.1f}%)", "Wallets that only bought, never sold")
    table.add_row("🔴 Sell-Only Pairs", f"{sell_only:,} ({sell_only_pct:.1f}%)", "Wallets that only sold, never bought")
    table.add_row("✅ Pairable Pairs", f"{pairable:,} ({pairable_pct:.1f}%)", "Wallets with both buys AND sells")
    
    if pairable_pct < 50:
        table.add_row("", "", "")
        table.add_row("💡 Insight", "Low pairing %", "Most wallets trade in one direction only")
    
    return table

# --- HORIZONTAL LAYOUT ---
def make_dashboard(stats, last_update=None):
    if "error" in stats:
        return Panel(f"[bold red]Error fetching stats:[/bold red]\n{stats['error']}", title="[red]DB Stats Dashboard[/red]", border_style="red", box=box.ROUNDED)
    
    # --- Moving Average ETA Calculation ---
    labeled = stats.get('labeled_swaps', 0)
    now = time.time()
    elapsed = now - start_time
    
    # Add current sample to moving window
    moving_window_samples.append((now, labeled))
    
    # Remove samples older than MOVING_WINDOW_SECONDS
    while moving_window_samples and (now - moving_window_samples[0][0]) > MOVING_WINDOW_SECONDS:
        moving_window_samples.pop(0)
    
    eta_str = "Estimating..."
    if elapsed > 5 and len(moving_window_samples) > 1:
        earliest_time, earliest_labeled = moving_window_samples[0]
        latest_time, latest_labeled = moving_window_samples[-1]
        window_elapsed = latest_time - earliest_time
        window_labeled = latest_labeled - earliest_labeled
        
        if window_elapsed > 0 and window_labeled > 0:
            rate = window_labeled / window_elapsed
            remaining = max(0, GOAL_SWAPS - labeled)
            if rate > 0:
                eta_seconds = remaining / rate
                eta_h = int(eta_seconds // 3600)
                eta_m = int((eta_seconds % 3600) // 60)
                eta_s = int(eta_seconds % 60)
                eta_str = f"{eta_h}h {eta_m}m {eta_s}s"
            else:
                eta_str = "N/A"
        else:
            eta_str = "N/A"
    
    # Top row: summary panel, session activity, and system comparison
    top_row = Columns([
        make_summary_panel(stats, eta_str),
        make_session_activity_table(),
        make_system_comparison_table(stats)
    ], expand=True, equal=True)
    
    # Bottom row: pairing gap analysis, swap types, and price stats
    bottom_row = Columns([
        make_pairing_gap_table(stats),
        make_swap_types_table(stats),
        make_price_stats_table(stats)
    ], expand=True, equal=True)
    
    content = Group(
        top_row,
        Rule(style="bright_magenta"),
        bottom_row,
    )
    
    footer_text = f"Last DB Query: {last_update} | Current System Metrics | Live Pipeline ⚡"
    footer = Text(footer_text, style="dim") if last_update else ""
    
    return Panel(content, title="[bold blue]📊 CRYPTO-ONE Pipeline Dashboard (Current System)[/bold blue]", subtitle=footer, border_style="blue", box=box.ROUNDED)

async def main():
    with Live(console=console, refresh_per_second=2) as live:
        while True:
            stats = await fetch_stats()
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            live.update(make_dashboard(stats, last_update=now))
            await asyncio.sleep(REFRESH_INTERVAL_SECONDS)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold yellow]\nExiting DB Stats Dashboard. Goodbye![/bold yellow]") 