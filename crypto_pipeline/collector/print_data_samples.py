#!/usr/bin/env python3
"""
Print one sample from each table collected by getData.py:
- raw_swaps
- token_context
- price_history
- matched_trades
Show the structure (columns), a sample row, and explain how tables are linked.
"""
import os, asyncio, logging
import asyncpg
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from dotenv import load_dotenv

# --- ENVIRONMENT SETUP ---
load_dotenv()
DB_URL = os.getenv('DB_URL')

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("print_data_samples")
console = Console()

TABLES = [
    ("raw_swaps", "data_collection.raw_swaps"),
    ("token_context", "data_collection.token_context"),
    ("price_history", "data_collection.price_history"),
    ("matched_trades", "data_collection.matched_trades"),
]

LINKAGE = Text("""
[bold]Table Linkage:[/bold]
- [cyan]matched_trades[/cyan] links [cyan]raw_swaps[/cyan] by [yellow]buy_swap_id[/yellow] and [yellow]sell_swap_id[/yellow].
- [cyan]raw_swaps[/cyan] links to [cyan]token_context[/cyan] by [yellow]mint_out[/yellow] = [yellow]mint[/yellow].
- [cyan]price_history[/cyan] links to [cyan]token_context[/cyan] by [yellow]mint[/yellow].
- [cyan]matched_trades[/cyan] has [yellow]token_mint[/yellow] which matches [yellow]mint_out[/yellow] in [cyan]raw_swaps[/cyan].
- [cyan]raw_swaps[/cyan] is the core table for all swaps; all other tables reference it directly or indirectly.
""")

async def print_table_sample(conn, label, table):
    logger.info(f"Fetching sample from {table}...")
    # Get columns
    cols = await conn.fetch(f"""
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'data_collection' AND table_name = '{table.split('.')[-1]}'
        ORDER BY ordinal_position;
    """)
    col_names = [c['column_name'] for c in cols]
    col_types = [c['data_type'] for c in cols]
    # Get one sample row
    row = await conn.fetchrow(f"SELECT * FROM {table} LIMIT 1;")
    # Print structure
    struct_table = Table(title=f"{label} Table Structure", show_lines=True)
    struct_table.add_column("Column", style="cyan")
    struct_table.add_column("Type", style="magenta")
    for n, t in zip(col_names, col_types):
        struct_table.add_row(n, t)
    console.print(Panel(struct_table, title=f"[bold blue]{label} Table Columns[/bold blue]", border_style="blue"))
    # Print sample row
    if row:
        sample_table = Table(title=f"Sample Row from {label}", show_lines=True)
        for n in col_names:
            sample_table.add_column(n, style="yellow")
        sample_table.add_row(*[str(row[n]) for n in col_names])
        console.print(Panel(sample_table, title=f"[bold green]{label} Sample Row[/bold green]", border_style="green"))
    else:
        console.print(Panel(f"[red]No data found in {label}[/red]", title=f"[bold red]{label} Sample Row[/bold red]", border_style="red"))

async def print_unmatched_swaps(conn):
    """
    Print statistics and samples of unmatched buys and sells in raw_swaps.
    Shows counts, recent examples, and possible reasons for being unmatched.
    Logs all actions and queries in detail.
    """
    logger.info("[unmatched] Counting unmatched buys and sells in raw_swaps...")
    # Count unmatched buys
    unmatched_buys = await conn.fetchval("""
        SELECT COUNT(*) FROM data_collection.raw_swaps
         WHERE swap_type = 'buy' AND label_3cls IS NULL
    """)
    logger.info(f"[unmatched] Unmatched buys: {unmatched_buys}")
    # Count unmatched sells
    unmatched_sells = await conn.fetchval("""
        SELECT COUNT(*) FROM data_collection.raw_swaps
         WHERE swap_type = 'sell' AND label_3cls IS NULL
    """)
    logger.info(f"[unmatched] Unmatched sells: {unmatched_sells}")
    # Show 5 recent unmatched buys
    logger.info("[unmatched] Fetching 5 recent unmatched buys...")
    recent_buys = await conn.fetch("""
        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
          FROM data_collection.raw_swaps
         WHERE swap_type = 'buy' AND label_3cls IS NULL
         ORDER BY block_time DESC LIMIT 5
    """)
    # Show 5 recent unmatched sells
    logger.info("[unmatched] Fetching 5 recent unmatched sells...")
    recent_sells = await conn.fetch("""
        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
          FROM data_collection.raw_swaps
         WHERE swap_type = 'sell' AND label_3cls IS NULL
         ORDER BY block_time DESC LIMIT 5
    """)
    # Print tables
    if recent_buys:
        buy_table = Table(title="Recent Unmatched Buys", show_lines=True)
        for col in recent_buys[0].keys():
            buy_table.add_column(col, style="yellow")
        for row in recent_buys:
            buy_table.add_row(*[str(row[c]) for c in row.keys()])
        console.print(Panel(buy_table, title="[bold red]Recent Unmatched Buys[/bold red]", border_style="red"))
    else:
        console.print(Panel("[green]No unmatched buys found![/green]", title="[bold red]Recent Unmatched Buys[/bold red]", border_style="red"))
    if recent_sells:
        sell_table = Table(title="Recent Unmatched Sells", show_lines=True)
        for col in recent_sells[0].keys():
            sell_table.add_column(col, style="yellow")
        for row in recent_sells:
            sell_table.add_row(*[str(row[c]) for c in row.keys()])
        console.print(Panel(sell_table, title="[bold blue]Recent Unmatched Sells[/bold blue]", border_style="blue"))
    else:
        console.print(Panel("[green]No unmatched sells found![/green]", title="[bold blue]Recent Unmatched Sells[/bold blue]", border_style="blue"))
    # Try to explain why: show how many unique wallet/mint pairs have only buys or only sells
    logger.info("[unmatched] Analyzing wallet/mint pairs with only buys or only sells...")
    only_buys = await conn.fetchval("""
        SELECT COUNT(*) FROM (
            SELECT wallet_pk, mint_out
              FROM data_collection.raw_swaps
             WHERE swap_type = 'buy' AND label_3cls IS NULL
             GROUP BY wallet_pk, mint_out
             HAVING COUNT(*) > 0 AND NOT EXISTS (
                 SELECT 1 FROM data_collection.raw_swaps s2
                  WHERE s2.wallet_pk = raw_swaps.wallet_pk
                    AND s2.mint_out = raw_swaps.mint_out
                    AND s2.swap_type = 'sell' AND s2.label_3cls IS NULL
             )
        ) q
    """)
    only_sells = await conn.fetchval("""
        SELECT COUNT(*) FROM (
            SELECT wallet_pk, mint_out
              FROM data_collection.raw_swaps
             WHERE swap_type = 'sell' AND label_3cls IS NULL
             GROUP BY wallet_pk, mint_out
             HAVING COUNT(*) > 0 AND NOT EXISTS (
                 SELECT 1 FROM data_collection.raw_swaps s2
                  WHERE s2.wallet_pk = raw_swaps.wallet_pk
                    AND s2.mint_out = raw_swaps.mint_out
                    AND s2.swap_type = 'buy' AND s2.label_3cls IS NULL
             )
        ) q
    """)
    logger.info(f"[unmatched] Unique wallet/mint pairs with only unmatched buys: {only_buys}")
    logger.info(f"[unmatched] Unique wallet/mint pairs with only unmatched sells: {only_sells}")
    # Print summary panel
    summary = f"""
[bold]Unmatched Swaps Summary:[/bold]
- [yellow]Unmatched buys:[/yellow] {unmatched_buys}
- [cyan]Unmatched sells:[/cyan] {unmatched_sells}
- [yellow]Wallet/mint pairs with only unmatched buys:[/yellow] {only_buys}
- [cyan]Wallet/mint pairs with only unmatched sells:[/cyan] {only_sells}
[dim]Most unmatched swaps are likely due to missing the other side of the trade for a given wallet/token.[/dim]
"""
    console.print(Panel(summary, title="[bold magenta]Unmatched Swaps Analysis[/bold magenta]", border_style="magenta"))

async def print_unmatched_buy_pairs(conn, max_pairs=5):
    """
    Print wallet/mint pairs that have unmatched buys but no corresponding sells.
    For each, show a few sample buy swaps and verify there are no sells for that pair.
    Add detailed logging and comments for transparency.
    """
    logger.info(f"[unmatched_pairs] Finding up to {max_pairs} wallet/mint pairs with only unmatched buys...")
    # Find wallet/mint pairs with only unmatched buys (no sells at all, unmatched or matched)
    pairs = await conn.fetch(f"""
        SELECT wallet_pk, mint_out, COUNT(*) as buy_count
          FROM data_collection.raw_swaps b
         WHERE b.swap_type = 'buy' AND b.label_3cls IS NULL
         GROUP BY wallet_pk, mint_out
         HAVING COUNT(*) > 0 AND NOT EXISTS (
             SELECT 1 FROM data_collection.raw_swaps s
              WHERE s.wallet_pk = b.wallet_pk
                AND s.mint_out = b.mint_out
                AND s.swap_type = 'sell'
         )
         ORDER BY buy_count DESC
         LIMIT {max_pairs}
    """)
    logger.info(f"[unmatched_pairs] Found {len(pairs)} wallet/mint pairs with only unmatched buys.")
    for pair in pairs:
        wallet = pair['wallet_pk']
        mint = pair['mint_out']
        logger.info(f"[unmatched_pairs] Wallet: {wallet}, Mint: {mint}, Unmatched buys: {pair['buy_count']}")
        # Show up to 3 sample buy swaps for this pair
        buys = await conn.fetch(
            """
            SELECT id, tx_sig, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE wallet_pk = $1 AND mint_out = $2 AND swap_type = 'buy' AND label_3cls IS NULL
             ORDER BY block_time DESC LIMIT 3
            """, wallet, mint)
        buy_table = Table(title=f"Sample Unmatched Buys for {wallet[:6]}.../{mint[:6]}...", show_lines=True)
        for col in buys[0].keys() if buys else ["id", "tx_sig", "price_in_sol", "block_time"]:
            buy_table.add_column(col, style="yellow")
        for row in buys:
            buy_table.add_row(*[str(row[c]) for c in row.keys()])
        console.print(Panel(buy_table, title=f"[bold red]Sample Unmatched Buys[/bold red]", border_style="red"))
        # Check for any sells for this pair (should be zero)
        sell_count = await conn.fetchval(
            """
            SELECT COUNT(*) FROM data_collection.raw_swaps
             WHERE wallet_pk = $1 AND mint_out = $2 AND swap_type = 'sell'
            """, wallet, mint)
        logger.info(f"[unmatched_pairs] Sells found for this pair: {sell_count}")
        if sell_count == 0:
            console.print(Panel(f"[green]No sells found for wallet {wallet[:8]}... and mint {mint[:8]}...[/green]", title="[bold green]Sell Check[/bold green]", border_style="green"))
        else:
            # If this ever triggers, it's a bug in the query logic
            console.print(Panel(f"[red]BUG: Sells found for wallet {wallet[:8]}... and mint {mint[:8]}...![/red]", title="[bold red]Sell Check[/bold red]", border_style="red"))
    if not pairs:
        console.print(Panel("[green]No wallet/mint pairs with only unmatched buys found![/green]", title="[bold green]Unmatched Buy Pairs[/bold green]", border_style="green"))

async def print_possible_cross_wallet_matches(conn, max_examples=5):
    """
    For each unmatched buy (or sell), search for a possible corresponding sell (or buy)
    for the same mint_out, regardless of wallet_pk. Print a few examples to see if the
    other side exists in the DB for other wallets. Add detailed logging and comments.
    """
    logger.info(f"[cross_wallet] Checking for possible cross-wallet matches for unmatched buys...")
    # Get a few unmatched buys
    unmatched_buys = await conn.fetch(
        f"""
        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
          FROM data_collection.raw_swaps
         WHERE swap_type = 'buy' AND label_3cls IS NULL
         ORDER BY block_time DESC LIMIT {max_examples}
        """)
    for buy in unmatched_buys:
        wallet = buy['wallet_pk']
        mint = buy['mint_out']
        logger.info(f"[cross_wallet] Unmatched buy: id={buy['id']}, wallet={wallet}, mint={mint}")
        # Look for any sells for this mint (any wallet)
        sells = await conn.fetch(
            """
            SELECT id, wallet_pk, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE mint_out = $1 AND swap_type = 'sell'
             ORDER BY block_time ASC LIMIT 3
            """, mint)
        if sells:
            sell_table = Table(title=f"Possible Sells for Mint {mint[:6]}... (any wallet)", show_lines=True)
            for col in sells[0].keys():
                sell_table.add_column(col, style="cyan")
            for row in sells:
                sell_table.add_row(*[str(row[c]) for c in row.keys()])
            console.print(Panel(sell_table, title=f"[bold blue]Possible Sells for Mint {mint[:8]}...[/bold blue]", border_style="blue"))
        else:
            console.print(Panel(f"[yellow]No sells found for mint {mint[:8]}... in any wallet.[/yellow]", title="[bold yellow]No Sells Found[/bold yellow]", border_style="yellow"))
    if not unmatched_buys:
        console.print(Panel("[green]No unmatched buys found to check for cross-wallet matches![/green]", title="[bold green]Cross-Wallet Match Check[/bold green]", border_style="green"))

async def print_possible_cross_wallet_matches_for_sells(conn, max_examples=5):
    """
    For each unmatched sell, search for a possible corresponding buy for the same mint_out, regardless of wallet_pk.
    Print a few examples to see if the other side exists in the DB for other wallets.
    NOTE: In real DEXs, a buy and a sell from different wallets are not a direct match; both interact with the pool, not each other.
    Add detailed logging and comments.
    """
    logger.info(f"[cross_wallet] Checking for possible cross-wallet matches for unmatched sells...")
    # Get a few unmatched sells
    unmatched_sells = await conn.fetch(
        f"""
        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
          FROM data_collection.raw_swaps
         WHERE swap_type = 'sell' AND label_3cls IS NULL
         ORDER BY block_time DESC LIMIT {max_examples}
        """)
    for sell in unmatched_sells:
        wallet = sell['wallet_pk']
        mint = sell['mint_out']
        logger.info(f"[cross_wallet] Unmatched sell: id={sell['id']}, wallet={wallet}, mint={mint}")
        # Look for any buys for this mint (any wallet)
        buys = await conn.fetch(
            """
            SELECT id, wallet_pk, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE mint_out = $1 AND swap_type = 'buy'
             ORDER BY block_time ASC LIMIT 3
            """, mint)
        if buys:
            buy_table = Table(title=f"Possible Buys for Mint {mint[:6]}... (any wallet)", show_lines=True)
            for col in buys[0].keys():
                buy_table.add_column(col, style="cyan")
            for row in buys:
                buy_table.add_row(*[str(row[c]) for c in row.keys()])
            console.print(Panel(buy_table, title=f"[bold green]Possible Buys for Mint {mint[:8]}...[/bold green]", border_style="green"))
        else:
            console.print(Panel(f"[yellow]No buys found for mint {mint[:8]}... in any wallet.[/yellow]", title="[bold yellow]No Buys Found[/bold yellow]", border_style="yellow"))
    if not unmatched_sells:
        console.print(Panel("[green]No unmatched sells found to check for cross-wallet matches![/green]", title="[bold green]Cross-Wallet Match Check (Sells)[/bold green]", border_style="green"))

async def print_augmented_cross_wallet_pairs(conn, max_examples=5, max_time_diff_minutes=5):
    """
    For each unmatched buy, find the closest-in-time sell from another wallet for the same mint,
    but only if the sell occurs after the buy (no negative hold time).
    For each unmatched sell, find the closest-in-time buy from another wallet for the same mint,
    but only if the buy occurs before the sell.
    Use a 5 minute window. Add detailed logging and comments.
    """
    from datetime import timedelta
    logger.info(f"[augmented_pairs] Finding augmented cross-wallet buy/sell pairs (max {max_examples} each, time window ±{max_time_diff_minutes}min, correct order)...")
    # --- Unmatched Buys ---
    unmatched_buys = await conn.fetch(
        f"""
        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
          FROM data_collection.raw_swaps
         WHERE swap_type = 'buy' AND label_3cls IS NULL
         ORDER BY block_time DESC LIMIT {max_examples}
        """)
    for buy in unmatched_buys:
        wallet = buy['wallet_pk']
        mint = buy['mint_out']
        buy_time = buy['block_time']
        logger.info(f"[augmented_pairs] Unmatched buy: id={buy['id']}, wallet={wallet}, mint={mint}, time={buy_time}")
        # Find closest-in-time sell for same mint, different wallet, sell must be after buy
        sell = await conn.fetchrow(
            """
            SELECT id, wallet_pk, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE mint_out = $1 AND swap_type = 'sell' AND wallet_pk != $2
               AND block_time > $3
               AND EXTRACT(EPOCH FROM (block_time - $3)) <= $4
             ORDER BY EXTRACT(EPOCH FROM (block_time - $3)) ASC
             LIMIT 1
            """, mint, wallet, buy_time, max_time_diff_minutes*60)
        if sell:
            roi = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] if buy['price_in_sol'] else None
            logger.info(f"[augmented_pairs] Found cross-wallet sell: id={sell['id']}, wallet={sell['wallet_pk']}, time={sell['block_time']}, ROI={roi}")
            table = Table(title=f"Augmented Buy/Sell Pair for Mint {mint[:8]}...", show_lines=True)
            table.add_column("Type", style="cyan")
            table.add_column("id", style="yellow")
            table.add_column("wallet_pk", style="magenta")
            table.add_column("price_in_sol", style="green")
            table.add_column("block_time", style="blue")
            table.add_row("BUY", str(buy['id']), wallet[:8]+"...", str(buy['price_in_sol']), str(buy_time))
            table.add_row("SELL", str(sell['id']), sell['wallet_pk'][:8]+"...", str(sell['price_in_sol']), str(sell['block_time']))
            table.add_row("ROI", "", "", f"{roi:.4f}" if roi is not None else "N/A", "")
            console.print(Panel(table, title=f"[bold magenta]Augmented Buy/Sell Pair[/bold magenta]", border_style="magenta"))
        else:
            logger.info(f"[augmented_pairs] No cross-wallet sell found for buy id={buy['id']} (mint={mint}) within {max_time_diff_minutes}min after buy.")
            console.print(Panel(f"[yellow]No cross-wallet sell found for buy id={buy['id']} (mint={mint[:8]}...) within {max_time_diff_minutes}min after buy.[/yellow]", title="[bold yellow]No Cross-Wallet Sell[/bold yellow]", border_style="yellow"))
    # --- Unmatched Sells ---
    unmatched_sells = await conn.fetch(
        f"""
        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
          FROM data_collection.raw_swaps
         WHERE swap_type = 'sell' AND label_3cls IS NULL
         ORDER BY block_time DESC LIMIT {max_examples}
        """)
    for sell in unmatched_sells:
        wallet = sell['wallet_pk']
        mint = sell['mint_out']
        sell_time = sell['block_time']
        logger.info(f"[augmented_pairs] Unmatched sell: id={sell['id']}, wallet={wallet}, mint={mint}, time={sell_time}")
        # Find closest-in-time buy for same mint, different wallet, buy must be before sell
        buy = await conn.fetchrow(
            """
            SELECT id, wallet_pk, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE mint_out = $1 AND swap_type = 'buy' AND wallet_pk != $2
               AND block_time < $3
               AND EXTRACT(EPOCH FROM ($3 - block_time)) <= $4
             ORDER BY EXTRACT(EPOCH FROM ($3 - block_time)) ASC
             LIMIT 1
            """, mint, wallet, sell_time, max_time_diff_minutes*60)
        if buy:
            roi = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] if buy['price_in_sol'] else None
            logger.info(f"[augmented_pairs] Found cross-wallet buy: id={buy['id']}, wallet={buy['wallet_pk']}, time={buy['block_time']}, ROI={roi}")
            table = Table(title=f"Augmented Buy/Sell Pair for Mint {mint[:8]}...", show_lines=True)
            table.add_column("Type", style="cyan")
            table.add_column("id", style="yellow")
            table.add_column("wallet_pk", style="magenta")
            table.add_column("price_in_sol", style="green")
            table.add_column("block_time", style="blue")
            table.add_row("BUY", str(buy['id']), buy['wallet_pk'][:8]+"...", str(buy['price_in_sol']), str(buy['block_time']))
            table.add_row("SELL", str(sell['id']), wallet[:8]+"...", str(sell['price_in_sol']), str(sell_time))
            table.add_row("ROI", "", "", f"{roi:.4f}" if roi is not None else "N/A", "")
            console.print(Panel(table, title=f"[bold magenta]Augmented Buy/Sell Pair[/bold magenta]", border_style="magenta"))
        else:
            logger.info(f"[augmented_pairs] No cross-wallet buy found for sell id={sell['id']} (mint={mint}) within {max_time_diff_minutes}min before sell.")
            console.print(Panel(f"[yellow]No cross-wallet buy found for sell id={sell['id']} (mint={mint[:8]}...) within {max_time_diff_minutes}min before sell.[/yellow]", title="[bold yellow]No Cross-Wallet Buy[/bold yellow]", border_style="yellow"))

async def main():
    if not DB_URL:
        logger.critical('DB_URL not set in environment!')
        return
    logger.info("Connecting to database...")
    conn = await asyncpg.connect(DB_URL)
    logger.info("Connected.")
    for label, table in TABLES:
        await print_table_sample(conn, label, table)
    # --- NEW: Print unmatched swaps analysis ---
    await print_unmatched_swaps(conn)
    # --- NEW: Print unmatched buy pairs and verify no sells ---
    await print_unmatched_buy_pairs(conn, max_pairs=5)
    # --- NEW: Print possible cross-wallet matches for unmatched buys ---
    await print_possible_cross_wallet_matches(conn, max_examples=5)
    # --- NEW: Print possible cross-wallet matches for unmatched sells ---
    await print_possible_cross_wallet_matches_for_sells(conn, max_examples=5)
    # --- NEW: Print augmented cross-wallet buy/sell pairs ---
    await print_augmented_cross_wallet_pairs(conn, max_examples=5, max_time_diff_minutes=5)
    console.print(Panel(LINKAGE, title="[bold magenta]Table Linkage & Relationships[/bold magenta]", border_style="magenta"))
    await conn.close()
    logger.info("Done.")

if __name__ == "__main__":
    asyncio.run(main()) 