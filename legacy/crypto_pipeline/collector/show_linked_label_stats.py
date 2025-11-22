#!/usr/bin/env python3
"""
Show statistics for linked (matched) trades in the dataset:
- Total number of linked trades (matched_trades)
- How many are profit, neutral, loss (label_3cls)
- Print with rich formatting and detailed logging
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
logger = logging.getLogger("linked_label_stats")
console = Console()

async def main():
    if not DB_URL:
        logger.critical('DB_URL not set in environment!')
        return
    logger.info("Connecting to database...")
    conn = await asyncpg.connect(DB_URL)
    logger.info("Connected.")

    # Count total linked trades
    total = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades;")
    logger.info(f"Total linked (matched) trades: {total}")

    # Count by label (old logic, for reference)
    # profit = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades WHERE label_3cls = 1;")
    # neutral = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades WHERE label_3cls = 0;")
    # loss = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades WHERE label_3cls = -1;")

    # New logic: classify neutral as |roi_pct| < 0.012 (1.2%)
    profit = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades WHERE roi_pct >= 0.012;")
    neutral = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades WHERE roi_pct > -0.012 AND roi_pct < 0.012;")
    loss = await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades WHERE roi_pct <= -0.012;")
    logger.info(f"Profit trades (roi_pct >= 1.2%): {profit}")
    logger.info(f"Neutral trades (|roi_pct| < 1.2%): {neutral}")
    logger.info(f"Loss trades (roi_pct <= -1.2%): {loss}")

    # Table output
    table = Table(title="Linked (Matched) Trade Label Stats (Neutral = |ROI| < 1.2%)", show_lines=True)
    table.add_column("Label", style="cyan", justify="right")
    table.add_column("Count", style="yellow", justify="right")
    table.add_column("% of Linked", style="magenta", justify="right")
    def pct(n):
        return f"{(n/total*100):.2f}%" if total else "0.00%"
    table.add_row("Profit (ROI ≥ 1.2%)", f"{profit:,}", pct(profit))
    table.add_row("Neutral (|ROI| < 1.2%)", f"{neutral:,}", pct(neutral))
    table.add_row("Loss (ROI ≤ -1.2%)", f"{loss:,}", pct(loss))
    table.add_row("[bold]Total Linked[/bold]", f"{total:,}", "100.00%")

    console.print(Panel(table, title="[bold green]Linked Trade Label Distribution[/bold green]", border_style="green"))
    await conn.close()
    logger.info("Done.")

if __name__ == "__main__":
    asyncio.run(main()) 