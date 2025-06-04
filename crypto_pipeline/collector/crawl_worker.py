import asyncio, os, asyncpg, aiohttp, time, random, argparse
from crypto_pipeline.utils.helpers import helius_get_txs, extract_swaps, helius_get_holders 
import logging
from solana.rpc.async_api import AsyncClient
from crypto_pipeline.utils.rich_logger import RichLogger, console, Panel, Table, ROUNDED, Dashboard

# New imports for coordinator integration
import sys
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Set, Tuple, Any
import json

"""
PERFORMANCE OPTIMIZED CRAWLER WITH COORDINATOR SUPPORT
-----------------------------------------------------
This crawler has been performance-optimized based on benchmarking results.
Key findings:
1. The bottleneck is primarily Helius API call latency (~1.3s per call), not rate limiting
2. Chunk-based processing with chunk size of 15 yields the best throughput (6.89 wallets/sec)
3. Database operations are fast (microseconds) and not a bottleneck
4. A modest connection pool (20-100) is sufficient

The crawler can run in two modes:
1. Normal mode: Processes both wallets and tokens (DEFAULT)
2. Wallet-only mode: Focuses only on processing wallets, ignoring tokens

Chunk-based processing can be enabled/disabled (recommended enabled)

NEW FEATURES:
- Coordinator integration for distributed processing
- Automatic heartbeat to coordinator
- Work directly with assigned wallets/tokens
- Improved error handling and resilience
- Adaptive connection pool sizing

BENCHMARK RESULTS
----------------
| Chunk Size | Wallets/sec | API Avg Time (s) | Peak Rate |
|------------|-------------|------------------|-----------|
| 15         | 6.89        | 1.26             | 15/s      |
| 12         | 5.21        | 1.26             | 12/s      |
| 10         | 4.69        | 1.28             | 10/s      |
| 8          | 3.58        | 1.39             | 8/s       |
| 20         | 1.39        | 2.51             | 20/s      |
| 30         | 1.38        | 5.65             | 30/s      |
| 25         | 1.38        | 2.07             | 25/s      |
| 5          | 1.16        | 3.38             | 5/s       |
"""

# DEBUG IMPORTS - Print import debugging info to verify rich_logger is being imported
import sys
print("=" * 50)
print("PYTHON PATH:", sys.path)
print("CURRENT DIRECTORY:", os.getcwd())
try:
    from crypto_pipeline.utils.rich_logger import RichLogger, console, Panel, Table, ROUNDED
    print("RICH LOGGER IMPORTED SUCCESSFULLY!")
    console.print("[bold green]Rich logger is working correctly![/bold green]")
except Exception as e:
    print("ERROR IMPORTING RICH LOGGER:", str(e))
    print("MODULES AVAILABLE:", dir())
print("=" * 50)

# === RICH TERMINAL OUTPUT SETUP ===
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.text import Text
from rich import box
import threading
from rich.layout import Layout

# === CONFIGURATION ===
# Set to True to focus only on crawling wallets, ignoring token processing and discovery
WALLET_ONLY_MODE = True # WALLET ONLY MODE IS ENABLED BY DEFAULT
# Chunk-based processing configuration
USE_CHUNKED_PROCESSING = True
CHUNK_SIZE = 15  # Optimal chunk size from benchmarking (15 gives 6.89 wallets/sec throughput)
# Set to False to disable chunk-based processing (less efficient)

# Coordinator Integration
USE_COORDINATOR = os.getenv("USE_COORDINATOR", "false").lower() in ("true", "1", "yes")
COORDINATOR_HEARTBEAT_INTERVAL = 10  # seconds between heartbeats to coordinator
INSTANCE_ID = 0  # Will be set from command line args

# Create a rich logger instance for this module
rich_log = RichLogger("crawl_worker")

dashboard = Dashboard(stats_obj=None)  # Will set stats_obj after Stats is defined

# === COORDINATOR INTEGRATION ===
class CoordinatorClient:
    """Client for interacting with the crawler coordinator"""
    
    def __init__(self, instance_id: int, pool: asyncpg.Pool):
        self.instance_id = instance_id
        self.pool = pool
        self.running = True
        self.heartbeat_task = None
        self.assigned_wallets: Set[str] = set()
        self.assigned_tokens: Set[str] = set()
        rich_log.info(f"Coordinator client initialized for instance {instance_id}")
    
    async def register(self) -> bool:
        """Register this instance with the coordinator"""
        try:
            rich_log.info(f"Registering instance {self.instance_id} with coordinator")
            async with self.pool.acquire() as conn:
                result = await conn.execute("""
                    INSERT INTO crawler_instances(instance_id, status)
                    VALUES($1, 'idle')
                    ON CONFLICT (instance_id) 
                    DO UPDATE SET last_heartbeat = NOW(), status = 'idle'
                    RETURNING instance_id
                """, self.instance_id)
                rich_log.info(f"Registration result: {result}")
                return True
        except Exception as e:
            rich_log.error(f"Failed to register with coordinator: {e}")
            return False
    
    async def heartbeat(self, status: str = 'active') -> bool:
        """Send heartbeat to coordinator"""
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    UPDATE crawler_instances 
                    SET last_heartbeat = NOW(), status = $2
                    WHERE instance_id = $1
                """, self.instance_id, status)
                return True
        except Exception as e:
            rich_log.error(f"Failed to send heartbeat: {e}")
            return False
    
    async def _heartbeat_loop(self):
        """Background task to send periodic heartbeats"""
        try:
            while self.running:
                await self.heartbeat()
                await asyncio.sleep(COORDINATOR_HEARTBEAT_INTERVAL)
        except asyncio.CancelledError:
            rich_log.info("Heartbeat task cancelled")
        except Exception as e:
            rich_log.error(f"Error in heartbeat loop: {e}")
    
    def start_heartbeat(self):
        """Start the heartbeat background task"""
        if not self.heartbeat_task:
            self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            rich_log.info(f"Started heartbeat task for instance {self.instance_id}")
    
    def stop_heartbeat(self):
        """Stop the heartbeat background task"""
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            self.heartbeat_task = None
            rich_log.info(f"Stopped heartbeat task for instance {self.instance_id}")
    
    async def get_assigned_wallets(self) -> List[str]:
        """Get wallets assigned to this instance"""
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT wallet_pk FROM wallet_assignments
                    WHERE instance_id = $1
                """, self.instance_id)
                wallets = [row["wallet_pk"] for row in rows]
                self.assigned_wallets = set(wallets)
                return wallets
        except Exception as e:
            rich_log.error(f"Failed to get assigned wallets: {e}")
            return []
    
    async def get_assigned_tokens(self) -> List[str]:
        """Get tokens assigned to this instance"""
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT mint FROM token_assignments
                    WHERE instance_id = $1
                """, self.instance_id)
                tokens = [row["mint"] for row in rows]
                self.assigned_tokens = set(tokens)
                return tokens
        except Exception as e:
            rich_log.error(f"Failed to get assigned tokens: {e}")
            return []
    
    async def complete_wallet(self, wallet_pk: str, swaps_found: int = 0) -> bool:
        """Mark a wallet as completed"""
        try:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    # Remove from assignments
                    await conn.execute("""
                        DELETE FROM wallet_assignments
                        WHERE wallet_pk = $1 AND instance_id = $2
                    """, wallet_pk, self.instance_id)
                    
                    # Remove from queue
                    await conn.execute("""
                        DELETE FROM wallet_queue
                        WHERE wallet_pk = $1
                    """, wallet_pk)
                    
                    # Update instance counts
                    await conn.execute("""
                        UPDATE crawler_instances 
                        SET assigned_wallets = assigned_wallets - 1,
                            swaps_found = swaps_found + $3
                        WHERE instance_id = $1
                    """, self.instance_id, swaps_found)
                    
                    # Remove from local set
                    if wallet_pk in self.assigned_wallets:
                        self.assigned_wallets.remove(wallet_pk)
                    
                    rich_log.info(f"Completed wallet {wallet_pk} with {swaps_found} swaps")
                    return True
        except Exception as e:
            rich_log.error(f"Failed to complete wallet {wallet_pk}: {e}")
            return False
    
    async def complete_token(self, mint: str, wallets_found: int = 0) -> bool:
        """Mark a token as completed"""
        try:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    # Remove from assignments
                    await conn.execute("""
                        DELETE FROM token_assignments
                        WHERE mint = $1 AND instance_id = $2
                    """, mint, self.instance_id)
                    
                    # Remove from queue
                    await conn.execute("""
                        DELETE FROM token_queue
                        WHERE mint = $1
                    """, mint)
                    
                    # Update instance counts
                    await conn.execute("""
                        UPDATE crawler_instances 
                        SET assigned_tokens = assigned_tokens - 1
                        WHERE instance_id = $1
                    """, self.instance_id)
                    
                    # Remove from local set
                    if mint in self.assigned_tokens:
                        self.assigned_tokens.remove(mint)
                    
                    rich_log.info(f"Completed token {mint} with {wallets_found} wallets")
                    return True
        except Exception as e:
            rich_log.error(f"Failed to complete token {mint}: {e}")
            return False

# Global coordinator client - will be initialized in main if USE_COORDINATOR=true
coordinator_client = None

# === STATS TRACKING ===
# Global stats tracker for interactive output
class Stats:
    def __init__(self):
        self.total_wallets_crawled = 0
        self.total_tokens_processed = 0
        self.total_new_wallets_found = 0
        self.total_new_tokens_found = 0
        self.total_swaps_found = 0
        self.status_message = "[yellow]Starting...[/yellow]"
        self.status_color = "yellow"
        self.errors = []  # List of error messages to show in dashboard
        self.lock = threading.Lock()  # For thread safety if needed

    def inc(self, attr, n=1):
        with self.lock:
            setattr(self, attr, getattr(self, attr) + n)

    def get(self, attr):
        with self.lock:
            return getattr(self, attr)

    def set_status(self, message, color="yellow"):
        with self.lock:
            self.status_message = message
            self.status_color = color
        dashboard.set_status(message, color)
        dashboard.add_action(f"Status: {message}", style=color)

    def add_error(self, message):
        with self.lock:
            self.errors.append(message)
            if len(self.errors) > 3:
                self.errors = self.errors[-3:]
        dashboard.add_error(message)
        dashboard.add_action(f"Error: {message}", style="red")

    def summary_table(self):
        table = Table(title="Crawler Stats", box=box.ROUNDED, style="bold cyan")
        table.add_column("Metric", style="bold yellow")
        table.add_column("Count", style="bold white")
        table.add_row("Wallets Crawled", str(self.total_wallets_crawled))
        table.add_row("Tokens Processed", str(self.total_tokens_processed))
        table.add_row("New Wallets Found", str(self.total_new_wallets_found))
        table.add_row("New Tokens Found", str(self.total_new_tokens_found))
        table.add_row("Swaps Found", str(self.total_swaps_found))
        return table

    def status_panel(self):
        return Panel(Text.from_markup(self.status_message), title="Status", style=f"bold {self.status_color}")

    def error_panel(self):
        if not self.errors:
            return Panel("[green]No recent errors[/green]", title="Errors", style="bold green")
        error_text = "\n".join(f"[red]{e}[/red]" for e in self.errors)
        return Panel(Text.from_markup(error_text), title="Errors", style="bold red")

stats = Stats()
dashboard.stats = stats  # Link dashboard to stats

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__) # Use a module-specific logger

DB = os.getenv("DB_URL")
# API_KEY = os.getenv("HELIUS_API_KEY") # API_KEY is now primarily used within helpers.py by helius_rest
HELIUS_RPC_URL = os.getenv("HELIUS_RPC_URL") # For Solana JSON-RPC calls

# Log the DB_URL (with password masked) to verify the connection
if DB:
    db_parts = DB.split(":")
    # Basic masking, improve if there are edge cases with : in username/password before @
    masked_db = f"{db_parts[0]}:{db_parts[1]}:{'*' * len(db_parts[2].split('@')[0])}@{DB.split('@')[1]}" if '@' in DB and len(db_parts) > 2 and '@' in db_parts[2] else DB
    rich_log.info(f"Database URL: {masked_db}")
else:
    rich_log.critical("CRITICAL: DB_URL is not set! Crawler cannot connect to the database.")

if not HELIUS_RPC_URL:
    rich_log.warning("WARNING: HELIUS_RPC_URL is not set. Direct Solana RPC calls will fail.")

# Note: HELIUS_API_KEY and HELIUS_REST_URL are primarily used and checked within crypto_pipeline.utils.helpers now.

# Initial wallets to seed if queue is empty
FALLBACK_WALLETS = [
    '7uGJYhLqd5Y5SdcsoLGQzkHmdLmr9tBq3wt9Q1PjzGzE',
    '9s3pXP8oY2ksa4hgxC1F6uQm5QdK3kqjUTU4qP5z5rrv',
    'FMsYRTZsEr9qYPKRvPDuTNxcdv6thjSD5pnmRDPNkWde',
    'CNEc5oRKr1yQuwF6z1MaFyAF3DZ3zKnP5cyd63SySU8E',
    '78yHJ7PKhf97Rk9t6qNgBKmZ8k5bcxpf6EQzYFWksf1d'
]

# Initial tokens to seed if queue is empty (USDC and SOL)
FALLBACK_TOKENS = [
    'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v',  # USDC
    'So11111111111111111111111111111111111111112'    # SOL
]

# For Solana JSON-RPC calls (e.g., getLogs, getBalance, submitting transactions)
# This client should be used with a semaphore if making many concurrent calls.
# Example: rpc_semaphore = asyncio.Semaphore(30) # Up to 30-50 concurrent RPC calls
# async with rpc_semaphore:
#   balance = await solana_client.get_balance(PublicKey(wallet_pk))
# solana_client = AsyncClient(HELIUS_RPC_URL, timeout=10) if HELIUS_RPC_URL else None
# if not solana_client:
#    logger.warning("Solana AsyncClient could not be initialized as HELIUS_RPC_URL is not set.")

def rows_affected(status: str) -> int:
    """
    Return the number of rows affected from asyncpg status string.
    Works for INSERT / UPDATE / DELETE.
    
    Args:
        status (str): The status string returned by asyncpg execute()
        
    Returns:
        int: The number of rows affected, or 0 if the status couldn't be parsed
    """
    try:
        if not status or not isinstance(status, str):
            return 0
        return int(status.split()[-1])
    except (AttributeError, ValueError, IndexError):
        return 0

async def insert_trades(conn, rows):
    """Inserts trade records into the raw_swaps table using copy_records_to_table.
    Ensures all wallet_pk values exist in the wallets table before inserting swaps (FK constraint).
    Also ensures all mint values exist in the tokens table before inserting swaps (FK constraint).
    Filters out transactions that already exist in the database.
    """
    if not rows:
        rich_log.info("insert_trades: No rows to insert.")
        dashboard.add_action("No trades to insert.", style="yellow")
        return
    timer = rich_log.start_timer("insert_trades")
    rich_log.info(f"insert_trades: Attempting to insert {len(rows)} trade records into raw_swaps.")
    
    # --- PATCH: Filter out transactions that already exist in the database ---
    # Extract all tx_sigs from the rows
    tx_sigs = [row[6] for row in rows if row[6]]  # tx_sig is at index 6
    
    # If we have signatures to check
    if tx_sigs:
        # Check which signatures already exist
        existing_sigs_query = """
        SELECT tx_sig FROM raw_swaps 
        WHERE tx_sig = ANY($1::text[])
        """
        existing_sigs = set([r['tx_sig'] for r in await conn.fetch(existing_sigs_query, tx_sigs)])
        
        # Filter out rows with existing signatures
        filtered_rows = [row for row in rows if row[6] not in existing_sigs]
        
        # Log the filtering
        skipped_count = len(rows) - len(filtered_rows)
        if skipped_count > 0:
            rich_log.info(f"insert_trades: Filtered out {skipped_count} existing transactions.")
            dashboard.add_action(f"Skipped {skipped_count} already existing transactions", style="yellow")
        
        # Use the filtered rows
        rows = filtered_rows
        
        # If all transactions were filtered out, return early
        if not rows:
            elapsed = rich_log.stop_timer("insert_trades")
            rich_log.info(f"insert_trades: No new trades to insert after filtering (all {skipped_count} already exist).")
            dashboard.add_action("No new trades to insert after filtering", style="yellow")
            return
    # --- END PATCH ---
    
    # --- PATCH: Ensure all wallet_pk exist in wallets table before inserting swaps ---
    wallet_pks = set(row[1] for row in rows if row[1])
    for wallet_pk in wallet_pks:
        result = await conn.execute(
            "INSERT INTO wallets(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
            wallet_pk
        )
        if rows_affected(result) > 0:
            rich_log.info(f"insert_trades: Inserted missing wallet {wallet_pk} into wallets table.")
    
    # --- PATCH: Ensure all mint values exist in tokens table before inserting swaps ---
    # Collect all unique mint values (mint_in and mint_out)
    mint_values = set()
    for row in rows:
        if row[2]:  # mint_in
            mint_values.add(row[2])
        if row[3]:  # mint_out
            mint_values.add(row[3])
    
    # Ensure each mint exists in the tokens table
    for mint in mint_values:
        result = await conn.execute(
            "INSERT INTO tokens(mint) VALUES($1) ON CONFLICT DO NOTHING",
            mint
        )
        if rows_affected(result) > 0:
            rich_log.info(f"insert_trades: Inserted missing token {mint} into tokens table.")
    # --- END PATCH ---
    
    try:
        await conn.copy_records_to_table(
            "raw_swaps",
            records=rows,
            columns=("block_time", "wallet_pk", "mint_in", "mint_out", "qty_in", "qty_out", "tx_sig"),
            timeout=60 
        )
        elapsed = rich_log.stop_timer("insert_trades")
        dashboard.add_action(f"Inserted {len(rows)} trades in {elapsed:.2f}s ({len(rows)/elapsed:.1f} trades/sec)", style="green")
        rich_log.info(f"insert_trades: Successfully inserted {len(rows)} trade records in {elapsed:.3f}s.")
    except Exception as e:
        if "insert_trades" in rich_log.timers:
            rich_log.stop_timer("insert_trades")
        rich_log.error(f"insert_trades: Database error during copy_records_to_table: {e}", exc_info=True)
        dashboard.add_error(f"Database error inserting trades: {e}")
        raise

async def safe_insert_trades(conn, rows, wallet_pk):
    """Safely insert trades and re-enqueue the wallet on failure."""
    if not rows:
        rich_log.info(f"safe_insert_trades: No rows to insert for wallet {wallet_pk}.")
        dashboard.add_action(f"No trades to insert for wallet {wallet_pk}.", style="yellow")
        return
    try:
        await insert_trades(conn, rows)
        rich_log.info(f"safe_insert_trades: Successfully inserted trades for wallet {wallet_pk}.")
    except Exception as e:
        rich_log.error(f"safe_insert_trades: insert_trades failed for {wallet_pk} – re-enqueuing. Error: {e}")
        try:
            timer_reenqueue = rich_log.start_timer(f"reenqueue_{wallet_pk}")
            await conn.execute(
                "INSERT INTO wallet_queue(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                wallet_pk
            )
            elapsed = rich_log.stop_timer(f"reenqueue_{wallet_pk}")
            rich_log.info(f"safe_insert_trades: Re-enqueued wallet {wallet_pk} due to insertion failure.")
            dashboard.add_action(f"Wallet {wallet_pk} re-enqueued after insert failure in {elapsed:.2f}s", style="yellow")
        except Exception as db_err:
            rich_log.error(f"safe_insert_trades: Failed to re-enqueue wallet {wallet_pk} after insertion error: {db_err}", exc_info=True)
            dashboard.add_error(f"Failed to re-enqueue wallet {wallet_pk}: {db_err}")
        raise

async def record_tokens_from_swaps(conn, rows):
    """
    Record tokens seen in swaps and add to token_queue.
    """
    if not rows:
        return 0
    timer = rich_log.start_timer("record_tokens")
    new_tokens_added = 0
    unique_mints = set()
    for row in rows:
        mint_in, mint_out = row[2], row[3]
        if mint_in and len(mint_in) > 0:
            unique_mints.add(mint_in)
        if mint_out and len(mint_out) > 0:  
            unique_mints.add(mint_out)
    rich_log.info(f"record_tokens_from_swaps: Found {len(unique_mints)} unique mints in swaps")
    token_table = None
    if unique_mints:
        token_table = Table(title=f"Tokens Found in Swaps", box=ROUNDED, border_style="blue")
        token_table.add_column("Token", style="cyan")
        token_table.add_column("Status", style="yellow")
    for mint in unique_mints:
        try:
            result = await conn.execute("""
                INSERT INTO tokens_seen(mint) 
                VALUES($1) 
                ON CONFLICT (mint) DO NOTHING
                """, mint)
            status = "Already Known"
            if rows_affected(result) > 0:
                if not WALLET_ONLY_MODE:
                    await conn.execute("""
                        INSERT INTO token_queue(mint) 
                        VALUES($1) 
                        ON CONFLICT DO NOTHING
                        """, mint)
                    new_tokens_added += 1
                    status = "Added to Queue ✓"
                    rich_log.info(f"record_tokens_from_swaps: Added new token {mint} to token_queue")
                else:
                    status = "Seen (Wallet-Only Mode)"
                    rich_log.info(f"record_tokens_from_swaps: Recorded new token {mint} in tokens_seen (WALLET_ONLY_MODE active, not added to queue)")
            if token_table:
                token_table.add_row(rich_log.token_name(mint), status)
        except Exception as e:
            rich_log.error(f"record_tokens_from_swaps: Error processing token {mint}: {e}", exc_info=True)
            if token_table:
                token_table.add_row(rich_log.token_name(mint), f"[red]Error: {str(e)[:30]}...[/red]")
    elapsed = rich_log.stop_timer("record_tokens")
    if token_table and new_tokens_added > 0:
        dashboard.add_action(f"Tokens found in swaps: {len(unique_mints)}. New tokens added to queue: {new_tokens_added}", style="green")
    if new_tokens_added > 0:
        dashboard.add_action(f"Token discovery complete: {new_tokens_added} new tokens queued in {elapsed:.2f}s", style="green")
    if WALLET_ONLY_MODE:
        rich_log.info(f"record_tokens_from_swaps: Recorded {len(unique_mints) - (len(unique_mints) - rows_affected(result))} new tokens in tokens_seen (queueing disabled) in {elapsed:.3f}s")
    else:
        rich_log.info(f"record_tokens_from_swaps: Added {new_tokens_added} new tokens to token_queue in {elapsed:.3f}s")
    return new_tokens_added

async def process_token(pool, session, mint):
    """
    Fetch holders for a token and enqueue their wallets into wallet_queue.
    Relies on helius_get_holders from helpers for Helius API call, rate limiting, and retries.
    """
    timer = rich_log.start_timer(f"process_token_{mint}")
    rich_log.info(f"process_token: Starting to process token {mint}")
    rich_log.print_token_header(mint)
    # Call helius_get_holders. Now returns (holders, error_message)
    holders, error_message = await helius_get_holders(session, mint, 
                                       status_update=lambda msg, color=None: stats.set_status(msg, color or "magenta"),
                                       top_n=250)
    if error_message:
        # Print the full error in the dashboard error panel and as an action
        dashboard.add_error(f"Token {mint}: {error_message}")
        dashboard.add_action(f"Token {mint}: {error_message}", style="red")
        rich_log.warning(f"process_token: Error for token {mint}: {error_message}")
        stats.set_status(f"[red]Error processing token {mint}: {error_message}[/red]", "red")
        stats.add_error(f"Token {mint}: {error_message}")
        stats.inc('total_tokens_processed', 1)
        rich_log.stop_timer(f"process_token_{mint}")
        return
    if not holders:
        rich_log.warning(f"process_token: No holders found for token {mint} by helius_get_holders (top_n=250).")
        stats.set_status(f"[red]No holders processed for token {mint} (empty list from helper)[/red]", "red")
        stats.add_error(f"Token {mint}: No holders found (empty list from helper)")
        stats.inc('total_tokens_processed', 1)
        rich_log.stop_timer(f"process_token_{mint}")
        return

    rich_log.info(f"process_token: Found {len(holders)} holder wallets for token {mint}. Preparing to enqueue.")
    
    # When updating status, use the stats object directly rather than Progress bars to avoid nested Live contexts
    stats.set_status(f"[magenta]Processing {len(holders)} holders for token {mint}...[/magenta]", "magenta")
    
    new_wallets_actually_added = 0
    wallets_already_in_queue = 0
    failed_wallet_count = 0
    
    try:
        # Process in batches to avoid too many database operations
        batch_size = 100
        total_batches = (len(holders) + batch_size - 1) // batch_size
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(holders))
            batch = holders[start_idx:end_idx]
            
            # Update processing status
            stats.set_status(f"[magenta]Processing token {mint} - batch {batch_idx+1}/{total_batches} ({start_idx+1}-{end_idx}/{len(holders)})[/magenta]", "magenta")
            
            async with pool.acquire() as conn:
                # Record wallet-token relationships for this batch
                for wallet_pk in batch:
                    try:
                        # First, ensure the wallet is in wallets_seen table
                        await conn.execute("""
                            INSERT INTO wallets_seen(wallet_pk) 
                            VALUES($1) 
                            ON CONFLICT (wallet_pk) DO NOTHING
                            """, wallet_pk)
                            
                        # Record the wallet-token relationship
                        await conn.execute("""
                            INSERT INTO wallet_holds_token(wallet_pk, mint) 
                            VALUES($1, $2) 
                            ON CONFLICT (wallet_pk, mint) DO NOTHING
                            """, wallet_pk, mint)
                            
                        # Check if wallet already exists in the queue
                        exists = await conn.fetchval(
                            "SELECT 1 FROM wallet_queue WHERE wallet_pk = $1", wallet_pk
                        )
                        
                        # If not in queue, add it
                        if not exists:
                            await conn.execute(
                                "INSERT INTO wallet_queue(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                                wallet_pk
                            )
                            new_wallets_actually_added += 1
                        else:
                            wallets_already_in_queue += 1
                            
                    except Exception as e:
                        rich_log.error(f"process_token: Error processing holder {wallet_pk} for token {mint}: {e}", exc_info=True)
                        stats.add_error(f"Token {mint}: Error processing holder {wallet_pk[:8]}...")
                        failed_wallet_count += 1
                        # Continue with next holder
            
        stats.inc('total_new_wallets_found', new_wallets_actually_added)
        stats.inc('total_tokens_processed', 1)
        
        # Stop timer and calculate elapsed time
        elapsed = rich_log.stop_timer(f"process_token_{mint}")
        
        # Print a summary 
        wallet_summary = Table(title=f"Token Holder Processing Summary: {rich_log.token_name(mint)}", box=ROUNDED)
        wallet_summary.add_column("Metric", style="cyan")
        wallet_summary.add_column("Count", style="yellow")
        
        wallet_summary.add_row("Total Holders", str(len(holders)))
        wallet_summary.add_row("New Wallets Added", str(new_wallets_actually_added))
        wallet_summary.add_row("Already in Queue", str(wallets_already_in_queue))
        wallet_summary.add_row("Failed", str(failed_wallet_count))
        wallet_summary.add_row("Processing Time", f"{elapsed:.2f}s")
        
        dashboard.add_action(f"Processed {len(holders)} holders for token {mint}. New wallets found: {new_wallets_actually_added}", style="green")
        stats.set_status(f"[green]Processed token {mint}.[/green] [cyan]New wallets found:[/cyan] [bold yellow]{new_wallets_actually_added}[/bold yellow]", "green")
    
    except Exception as e:
        rich_log.error(f"process_token: Database error while processing token {mint}: {e}", exc_info=True)
        stats.set_status(f"[red]DB error processing token {mint}: {e}[/red]", "red")
        stats.add_error(f"Token {mint}: DB error {e}")
        
        # Stop timer if still running
        if f"process_token_{mint}" in rich_log.timers:
            rich_log.stop_timer(f"process_token_{mint}")
            
        # Print error message
        rich_log.print_error("Token Processing", f"Database error processing token {mint}", str(e))

async def crawl_wallet(pool, wallet_pk: str):
    """Crawls a single wallet for its transactions, extracts swaps, and stores them.
    Relies on helius_get_txs from helpers for Helius API calls, rate limiting, and retries.
    Args:
        pool: An asyncpg connection pool.
        wallet_pk (str): The public key of the wallet to crawl.
    """
    # Start wallet crawl timer
    timer_crawl = rich_log.start_timer(f"crawl_wallet_{wallet_pk}")
    
    # Print wallet crawl header
    rich_log.print_wallet_header(wallet_pk)
    
    async with aiohttp.ClientSession() as session:
        last_sig = None
        total_ops_for_wallet = 0
        fetch_pass = 0
        MAX_FETCH_PASSES = 100
        swaps_this_wallet = 0
        new_tokens_found = 0
        tokens_seen = set()
        
        # Record wallet in wallets_seen table
        try:
            async with pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO wallets_seen(wallet_pk) 
                    VALUES($1) 
                    ON CONFLICT (wallet_pk) DO NOTHING
                    """, wallet_pk)
                    
                # Check if this was a new wallet
                result = await conn.fetchval("""
                    SELECT first_seen_at 
                    FROM wallets_seen 
                    WHERE wallet_pk = $1
                    """, wallet_pk)
                
                if result:
                    first_seen_at = result
                    dashboard.add_action(f"Wallet {wallet_pk} first seen at {first_seen_at.strftime('%Y-%m-%d %H:%M:%S')}", style="cyan")
                    
        except Exception as e:
            rich_log.error(f"Error recording wallet {wallet_pk} in wallets_seen: {e}", exc_info=True)
            rich_log.print_error("Database Operation", f"Error recording wallet {wallet_pk}", str(e))
            # Continue with the crawl despite this error
        
        # Track fetch timing and results
        fetches = []
        
        # When processing wallets, we'll log results inline rather than using a separate progress context
        # This prevents nested Live display errors
        
        # Process each transaction batch
        while fetch_pass < MAX_FETCH_PASSES:
            fetch_pass += 1
            
            # Update status directly via stats
            stats.set_status(f"[cyan]Crawling wallet:[/cyan] [bold]{wallet_pk}[/bold] [dim]pass {fetch_pass}/{MAX_FETCH_PASSES}[/dim]", "cyan")
                
            # Track this fetch operation
            fetch_timer = rich_log.start_timer(f"fetch_pass_{fetch_pass}_{wallet_pk}")
            
            try:
                txs = await helius_get_txs(session, wallet_pk, before=last_sig, status_update=lambda msg, color=None: stats.set_status(msg, color or "cyan"))
            except Exception as e:
                rich_log.error(f"Wallet {wallet_pk}, pass {fetch_pass}: Unhandled exception from helius_get_txs: {e}", exc_info=True)
                stats.set_status(f"[red]Error fetching transactions for wallet {wallet_pk}[/red]", "red")
                stats.add_error(f"Wallet {wallet_pk}: {e}")
                
                # Stop fetch timer
                if f"fetch_pass_{fetch_pass}_{wallet_pk}" in rich_log.timers:
                    rich_log.stop_timer(f"fetch_pass_{fetch_pass}_{wallet_pk}")
                
                rich_log.print_error("Transaction Fetch", f"Error fetching transactions for {wallet_pk}", str(e))
                break
                
            # Record fetch time
            fetch_elapsed = rich_log.stop_timer(f"fetch_pass_{fetch_pass}_{wallet_pk}")
            
            # Handle empty results
            if txs is None or not txs:
                rich_log.info(f"No transactions returned for wallet {wallet_pk} (pass {fetch_pass}, before: {last_sig}). Ending crawl.")
                
                # Add to fetch stats
                fetches.append({
                    "pass": fetch_pass,
                    "time": fetch_elapsed,
                    "tx_count": 0,
                    "status": "No transactions"
                })
                break
            
            # Add to fetch stats
            fetches.append({
                "pass": fetch_pass,
                "time": fetch_elapsed,
                "tx_count": len(txs),
                "status": "Success"
            })
            
            # Start timer for extraction
            extract_timer = rich_log.start_timer(f"extract_pass_{fetch_pass}_{wallet_pk}")
            
            # Update status
            stats.set_status(f"[cyan]Extracting swaps for wallet:[/cyan] [bold]{wallet_pk}[/bold] [dim]pass {fetch_pass}/{MAX_FETCH_PASSES}[/dim]", "cyan")
            
            try:
                ops_rows, new_last_sig = extract_swaps(txs, wallet_pk)
                if new_last_sig:
                    last_sig = new_last_sig
            except Exception as e:
                rich_log.error(f"Wallet {wallet_pk}, pass {fetch_pass}: Error calling extract_swaps: {e}", exc_info=True)
                stats.set_status(f"[red]Error extracting swaps for wallet {wallet_pk}[/red]", "red")
                stats.add_error(f"Wallet {wallet_pk}: {e}")
                
                # Stop extract timer
                if f"extract_pass_{fetch_pass}_{wallet_pk}" in rich_log.timers:
                    rich_log.stop_timer(f"extract_pass_{fetch_pass}_{wallet_pk}")
                    
                rich_log.print_error("Swap Extraction", f"Error extracting swaps for {wallet_pk}", str(e))
                break
                
            # Record extraction time
            extract_elapsed = rich_log.stop_timer(f"extract_pass_{fetch_pass}_{wallet_pk}")
            
            # Update status with results 
            if ops_rows:
                stats.set_status(f"[green]Found {len(ops_rows)} swaps for wallet:[/green] [bold]{wallet_pk}[/bold] [dim]pass {fetch_pass}/{MAX_FETCH_PASSES}[/dim]", "green")
            else:
                stats.set_status(f"[yellow]No swaps found for wallet:[/yellow] [bold]{wallet_pk}[/bold] [dim]pass {fetch_pass}/{MAX_FETCH_PASSES}[/dim]", "yellow")
            
            if ops_rows:
                # Start timer for database operations
                db_timer = rich_log.start_timer(f"db_pass_{fetch_pass}_{wallet_pk}")
                
                try:
                    async with pool.acquire() as conn:
                        await safe_insert_trades(conn, ops_rows, wallet_pk)
                        # Record and enqueue new tokens from these swaps
                        tokens_added = await record_tokens_from_swaps(conn, ops_rows)
                        new_tokens_found += tokens_added
                        if tokens_added > 0:
                            stats.inc('total_new_tokens_found', tokens_added)
                            
                    total_ops_for_wallet += len(ops_rows)
                    swaps_this_wallet += len(ops_rows)
                    stats.inc('total_swaps_found', len(ops_rows))
                    
                    # Collect token information
                    for row in ops_rows:
                        mint_in, mint_out = row[2], row[3]
                        if mint_in:
                            tokens_seen.add(mint_in)
                        if mint_out:
                            tokens_seen.add(mint_out)
                            
                except Exception as e:
                    rich_log.error(f"Wallet {wallet_pk}, pass {fetch_pass}: DB insertion failed: {e}", exc_info=True)
                    stats.set_status(f"[red]DB error for wallet {wallet_pk}[/red]", "red")
                    stats.add_error(f"Wallet {wallet_pk}: {e}")
                    
                    # Stop db timer
                    if f"db_pass_{fetch_pass}_{wallet_pk}" in rich_log.timers:
                        rich_log.stop_timer(f"db_pass_{fetch_pass}_{wallet_pk}")
                        
                    rich_log.print_error("Database Operation", f"Error inserting swaps for {wallet_pk}", str(e))
                    break
                    
                # Record database time if timer was started
                if f"db_pass_{fetch_pass}_{wallet_pk}" in rich_log.timers:
                    db_elapsed = rich_log.stop_timer(f"db_pass_{fetch_pass}_{wallet_pk}")
            
            # Check if we reached the end of the transaction history
            if len(txs) < 100:
                rich_log.info(f"Fetched less than 100 transactions ({len(txs)}) for wallet {wallet_pk}. Assuming end of history.")
                break
                
            # Check for missing last_sig
            if not last_sig:
                rich_log.warning(f"last_sig became None for wallet {wallet_pk} unexpectedly. Breaking.")
                break
                
        # Increment stats
        stats.inc('total_wallets_crawled', 1)
        
        # Stop the overall timer
        total_elapsed = rich_log.stop_timer(f"crawl_wallet_{wallet_pk}")
        
        # Create fetch summary table
        if fetches:
            fetch_table = Table(title="Transaction Fetch Summary", box=ROUNDED, border_style="blue")
            fetch_table.add_column("Pass", style="cyan")
            fetch_table.add_column("Tx Count", style="yellow")
            fetch_table.add_column("Time", style="green")
            fetch_table.add_column("Status", style="magenta")
            
            for fetch in fetches:
                fetch_table.add_row(
                    str(fetch["pass"]),
                    str(fetch["tx_count"]),
                    f"{fetch['time']:.3f}s",
                    fetch["status"]
                )
                
            dashboard.add_action(f"Transaction fetch summary: {sum(f['tx_count'] for f in fetches)} transactions in {total_elapsed/60:.2f} min", style="cyan")
        
        # Create token summary table if tokens found
        if tokens_seen:
            # Only show up to 10 tokens to avoid overwhelming output
            display_tokens = list(tokens_seen)[:10]
            token_table = Table(title="Tokens in Swaps", box=ROUNDED, border_style="green")
            token_table.add_column("Token", style="cyan")
            token_table.add_column("Mint", style="yellow")
            
            for token in display_tokens:
                token_table.add_row(rich_log.token_name(token), token)
                
            if len(tokens_seen) > 10:
                token_table.add_row(f"... {len(tokens_seen) - 10} more ...", "")
                
            dashboard.add_action(f"Tokens found in swaps: {len(tokens_seen)}. New tokens added: {new_tokens_found}", style="green")
        
        # Print wallet crawl summary
        dashboard.add_action(f"Wallet {wallet_pk} crawl complete. Transactions processed: {sum(f['tx_count'] for f in fetches)}. Swaps found: {swaps_this_wallet}. New tokens discovered: {new_tokens_found}", style="green")
        
        # Update status message
        if new_tokens_found > 0:
            stats.set_status(f"[green]Crawled wallet {wallet_pk}[/green] [cyan]Swaps:[/cyan] [bold yellow]{swaps_this_wallet}[/bold yellow] [cyan]New tokens:[/cyan] [bold yellow]{new_tokens_found}[/bold yellow]", "green")
        else:
            stats.set_status(f"[green]Crawled wallet {wallet_pk}[/green] [cyan]Swaps found:[/cyan] [bold yellow]{swaps_this_wallet}[/bold yellow]", "green")

async def seed_wallet_queue_with_conn(conn):
    """Seed the wallet_queue table with fallback wallets using a provided connection."""
    rich_log.info(f"Seeding wallet_queue with {len(FALLBACK_WALLETS)} wallets")
    
    # Start timer
    timer = rich_log.start_timer("seed_wallets")
    
    # Track successful vs failed seeds
    success_count = 0
    failure_count = 0
    
    # Operations within this function are part of the caller's transaction if conn is already in a transaction.
    # Or, if conn is not in a transaction, each execute will be auto-committed if not in a transaction block.
    for wallet in FALLBACK_WALLETS:
        try:
            # First record in wallets_seen
            await conn.execute(
                "INSERT INTO wallets_seen(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                wallet
            )
            
            # Then add to the queue
            await conn.execute(
                "INSERT INTO wallet_queue(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                wallet
            )
            success_count += 1
            rich_log.info(f"Added/Ensured wallet {wallet} in queue.")
        except Exception as e:
            # Log error but continue trying to seed other wallets.
            failure_count += 1
            rich_log.error(f"Error adding/ensuring wallet {wallet}: {e}")
            
    # Stop timer
    elapsed = rich_log.stop_timer("seed_wallets")
    
    # Print summary
    dashboard.add_action(f"Success: {success_count} wallets seeded. Failed: {failure_count} wallets not seeded. Time: {elapsed:.3f}s", style="green")

async def seed_token_queue_with_conn(conn):
    """Seed the token_queue table with fallback tokens using a provided connection."""
    rich_log.info(f"Seeding token_queue with {len(FALLBACK_TOKENS)} tokens")
    
    # Start timer
    timer = rich_log.start_timer("seed_tokens")
    
    # Track successful vs failed seeds
    success_count = 0
    failure_count = 0
    errors = []
    
    for token in FALLBACK_TOKENS:
        try:
            # First record in tokens_seen
            await conn.execute(
                "INSERT INTO tokens_seen(mint) VALUES($1) ON CONFLICT DO NOTHING",
                token
            )
            
            # Then add to the queue
            await conn.execute(
                "INSERT INTO token_queue(mint) VALUES($1) ON CONFLICT DO NOTHING",
                token
            )
            success_count += 1
            rich_log.info(f"Added/Ensured token {token} in queue.")
        except Exception as e:
            failure_count += 1
            errors.append(f"{rich_log.token_name(token)}: {str(e)[:50]}")
            rich_log.error(f"Error adding/ensuring token {token}: {e}")
            
    # Stop timer
    elapsed = rich_log.stop_timer("seed_tokens")
    
    # Print summary
    if failure_count == 0:
        dashboard.add_action(f"Success: {success_count} tokens seeded. Time: {elapsed:.3f}s", style="green")
    else:
        error_list = "\n".join(f"[red]• {err}[/red]" for err in errors)
        dashboard.add_error(f"Success: {success_count} tokens seeded. Failed: {failure_count} tokens not seeded. Time: {elapsed:.3f}s\n\n{error_list}")

async def reseed_if_needed(pool):
    """Check if both queues are empty and reseed them if necessary."""
    rich_log.info("Checking if queues need reseeding")
    
    # Start timer
    timer = rich_log.start_timer("check_reseed")
    
    async with pool.acquire() as conn:
        wcnt = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
        tcnt = await conn.fetchval("SELECT COUNT(*) FROM token_queue") if not WALLET_ONLY_MODE else 0 # Skip token count if wallet only
        
        # Print queue status
        if WALLET_ONLY_MODE:
            dashboard.add_action(f"Wallet Queue: {wcnt} entries. (Token Queue disabled in WALLET_ONLY_MODE)", style="cyan")
        else:
            dashboard.add_action(f"Wallet Queue: {wcnt} entries. Token Queue: {tcnt} entries", style="cyan")
        
        if wcnt == 0 and (tcnt == 0 or WALLET_ONLY_MODE): # If wallet queue is empty, and either token queue is empty or we are in wallet-only mode
            rich_log.info("Wallet queue empty, reseeding wallets...")
            if not WALLET_ONLY_MODE and tcnt == 0:
                 rich_log.info("Token queue also empty, reseeding tokens...")
            
            # Print reseeding notice
            if WALLET_ONLY_MODE:
                dashboard.add_action("Wallet queue is empty. Initiating wallet reseeding procedure...", style="yellow")
            else:
                dashboard.add_action("Both queues are empty. Initiating reseeding procedure...", style="yellow")
            
            # Start reseeding timer
            reseed_timer = rich_log.start_timer("reseed_operation")
            
            # Seed wallets
            await conn.executemany(
                "INSERT INTO wallets_seen(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                [(w,) for w in FALLBACK_WALLETS]
            )
            await conn.executemany(
                "INSERT INTO wallet_queue(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                [(w,) for w in FALLBACK_WALLETS]
            )
            # Seed tokens only if not in WALLET_ONLY_MODE
            if not WALLET_ONLY_MODE:
                await conn.executemany(
                    "INSERT INTO tokens_seen(mint) VALUES($1) ON CONFLICT DO NOTHING",
                    [(t,) for t in FALLBACK_TOKENS]
                )
                await conn.executemany(
                    "INSERT INTO token_queue(mint) VALUES($1) ON CONFLICT DO NOTHING",
                    [(t,) for t in FALLBACK_TOKENS]
                )
            
            # Stop reseeding timer
            reseed_elapsed = rich_log.stop_timer("reseed_operation")
            
            if WALLET_ONLY_MODE:
                rich_log.info(f"Wallet queue empty → reseeded {len(FALLBACK_WALLETS)} wallets in {reseed_elapsed:.3f}s")
                dashboard.add_action(f"Wallets reseeded: {len(FALLBACK_WALLETS)}. Time: {reseed_elapsed:.3f}s", style="green")
            else:
                rich_log.info(f"Both queues empty → reseeded {len(FALLBACK_WALLETS)} wallets, {len(FALLBACK_TOKENS)} tokens in {reseed_elapsed:.3f}s")
                dashboard.add_action(f"Wallets reseeded: {len(FALLBACK_WALLETS)}. Tokens reseeded: {len(FALLBACK_TOKENS)}. Time: {reseed_elapsed:.3f}s", style="green")
        
    # Stop check timer
    rich_log.stop_timer("check_reseed")

async def pop_wallet(pool):
    """Pop from wallet_queue using primary key (wallet_pk). Uses FETCH FIRST instead of LIMIT."""
    # Start timer
    timer = rich_log.start_timer("pop_wallet")
    
    rich_log.info("Attempting to pop a wallet from wallet_queue")
    async with pool.acquire() as conn:
        try:
            rich_log.debug("Fetching one wallet_pk")
            # Use FETCH FIRST 1 ROWS ONLY instead of LIMIT for compatibility
            row = await conn.fetchrow("SELECT wallet_pk FROM wallet_queue ORDER BY wallet_pk FETCH FIRST 1 ROWS ONLY")
            if not row:
                rich_log.info("No wallet found in wallet_queue")
                
                # Stop timer
                rich_log.stop_timer("pop_wallet")
                return None
                
            pk = row["wallet_pk"]
            rich_log.info(f"Found wallet_pk: {pk}. Attempting to delete.")
            
            # Separate delete operation after finding the PK
            await conn.execute("DELETE FROM wallet_queue WHERE wallet_pk = $1", pk)
            
            # Stop timer
            elapsed = rich_log.stop_timer("pop_wallet")
            
            rich_log.info(f"Successfully popped wallet: {pk} in {elapsed:.3f}s")
            
            # Print pop success (optional if too verbose)
            dashboard.add_action(f"Wallet {pk} popped from queue in {elapsed:.3f}s", style="green")
            
            return pk
        except Exception as e:
            rich_log.error(f"Error popping wallet: {e}", exc_info=True)
            rich_log.print_error("Queue Operation", "Failed to pop wallet from queue", str(e))
            
            # Stop timer if still running
            if "pop_wallet" in rich_log.timers:
                rich_log.stop_timer("pop_wallet")
                
            return None

async def pop_token(pool):
    """Pop from token_queue using primary key (mint). Uses FETCH FIRST instead of LIMIT."""
    # Start timer
    timer = rich_log.start_timer("pop_token")
    
    rich_log.info("Attempting to pop a token from token_queue")
    async with pool.acquire() as conn:
        try:
            rich_log.debug("Fetching one mint")
            # Use FETCH FIRST 1 ROWS ONLY instead of LIMIT
            row = await conn.fetchrow("SELECT mint FROM token_queue ORDER BY mint FETCH FIRST 1 ROWS ONLY")
            if not row:
                rich_log.info("No token found in token_queue")
                
                # Stop timer
                rich_log.stop_timer("pop_token")
                return None
                
            mint = row["mint"]
            rich_log.info(f"Found mint: {mint}. Attempting to delete.")
            
            # Separate delete operation
            await conn.execute("DELETE FROM token_queue WHERE mint = $1", mint)
            
            # Stop timer
            elapsed = rich_log.stop_timer("pop_token")
            
            rich_log.info(f"Successfully popped token: {mint} in {elapsed:.3f}s")
            
            # Print pop success (optional if too verbose)
            dashboard.add_action(f"Token {rich_log.token_name(mint)} ({mint}) popped from queue in {elapsed:.3f}s", style="green")
            
            return mint
        except Exception as e:
            rich_log.error(f"Error popping token: {e}", exc_info=True)
            rich_log.print_error("Queue Operation", "Failed to pop token from queue", str(e))
            
            # Stop timer if still running
            if "pop_token" in rich_log.timers:
                rich_log.stop_timer("pop_token")
                
            return None

async def create_schema(pool):
    """Create the necessary database schema tables if they don't exist."""
    # Start timer
    timer = rich_log.start_timer("create_schema")
    
    rich_log.info("Creating or ensuring schema tables exist")
    
    # Print schema creation header
    dashboard.add_action("Creating or ensuring all required database tables exist...", style="cyan")
    
    # Define tables to create with descriptions
    tables = [
        ("wallet_queue", "Queue of wallets to process"),
        ("token_queue", "Queue of tokens to process"),
        ("tokens_seen", "Registry of all discovered tokens"),
        ("wallets_seen", "Registry of all discovered wallets"),
        ("wallet_holds_token", "Mapping of wallet-to-token relationships"),
    ]
    
    # Create a progress display
    progress = rich_log.create_progress("Creating database schema")
    task_id = progress.add_task("Creating tables...", total=len(tables))
    
    try:
        with progress:
            async with pool.acquire() as conn:
                # Create queue tables
                progress.update(task_id, description="Creating wallet_queue table...", completed=0)
                await conn.execute("""
                CREATE TABLE IF NOT EXISTS wallet_queue (
                    wallet_pk TEXT PRIMARY KEY
                )
                """)
                
                progress.update(task_id, description="Creating token_queue table...", completed=1)
                await conn.execute("""
                CREATE TABLE IF NOT EXISTS token_queue (
                    mint TEXT PRIMARY KEY
                )
                """)
                
                # Create tracking tables
                progress.update(task_id, description="Creating tokens_seen table...", completed=2)
                await conn.execute("""
                CREATE TABLE IF NOT EXISTS tokens_seen (
                    mint TEXT PRIMARY KEY,
                    first_seen_at TIMESTAMPTZ DEFAULT NOW()
                )
                """)
                
                progress.update(task_id, description="Creating wallets_seen table...", completed=3)
                await conn.execute("""
                CREATE TABLE IF NOT EXISTS wallets_seen (
                    wallet_pk TEXT PRIMARY KEY,
                    first_seen_at TIMESTAMPTZ DEFAULT NOW()
                )
                """)
                
                # Create relationship table
                progress.update(task_id, description="Creating wallet_holds_token table...", completed=4)
                await conn.execute("""
                CREATE TABLE IF NOT EXISTS wallet_holds_token (
                    wallet_pk TEXT REFERENCES wallets_seen(wallet_pk),
                    mint TEXT REFERENCES tokens_seen(mint),
                    qty_ui DOUBLE PRECISION DEFAULT 0,
                    recorded_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (wallet_pk, mint)
                )
                """)
                
                progress.update(task_id, completed=len(tables), description="All tables created!")
        
        # Stop timer and get elapsed time
        elapsed = rich_log.stop_timer("create_schema")
        
        # Print success message with table list
        table = Table(title="Database Schema Created", box=ROUNDED, border_style="green")
        table.add_column("Table", style="cyan")
        table.add_column("Description", style="yellow")
        
        for table_name, description in tables:
            table.add_row(table_name, description)
            
        dashboard.add_action("Schema tables created or verified", style="green")
        
    except Exception as e:
        rich_log.critical(f"Failed to create or verify schema tables: {e}", exc_info=True)
        
        # Stop timer if still running
        if "create_schema" in rich_log.timers:
            rich_log.stop_timer("create_schema")
            
        # Print error message
        rich_log.print_error("Schema Creation", "Failed to create database schema", str(e))
        raise

async def process_wallet_chunk(pool, wallets, semaphore):
    """Process a chunk of wallets concurrently.
    
    Args:
        pool: The database connection pool.
        wallets: A list of wallet public keys to process.
        semaphore: The semaphore to limit concurrent processing.
        
    Returns:
        A dictionary mapping wallet keys to processing results including:
        - success: Boolean indicating if the processing was successful
        - swaps_found: Number of swaps found for the wallet
        - error: Error message if processing failed
    """
    chunk_timer = rich_log.start_timer(f"chunk_{len(wallets)}_wallets")
    rich_log.info(f"Processing chunk of {len(wallets)} wallets")
    dashboard.add_action(f"Starting chunk of {len(wallets)} wallets", style="cyan")
    
    # Create a detailed progress table for this chunk
    chunk_table = Table(title=f"Wallet Chunk ({len(wallets)} wallets)", box=ROUNDED, border_style="blue")
    chunk_table.add_column("Wallet", style="cyan")
    chunk_table.add_column("Status", style="yellow")
    chunk_table.add_column("Swaps", style="green")
    chunk_table.add_column("Time (s)", style="blue")
    chunk_table.add_column("Error", style="red")
    
    # Results dictionary with detailed info per wallet
    results = {}
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        wallet_timers = {}
        
        for wallet_pk in wallets:
            # Start timer for this wallet
            wallet_timers[wallet_pk] = rich_log.start_timer(f"wallet_{wallet_pk}")
            
            # Use the semaphore to limit concurrency within the chunk
            task = asyncio.create_task(
                _process_wallet_with_semaphore(pool, session, wallet_pk, semaphore)
            )
            tasks.append((wallet_pk, task))
        
        # Process all tasks in the chunk
        for wallet_pk, task in tasks:
            try:
                # Wait for this specific task to complete
                swaps_found, new_wallets_found = await task
                
                # Record success in results
                results[wallet_pk] = {
                    "success": True,
                    "swaps_found": swaps_found,
                    "new_wallets_found": new_wallets_found,
                    "error": None
                }
                
                # Record processing time
                elapsed = rich_log.stop_timer(f"wallet_{wallet_pk}")
                results[wallet_pk]["time"] = elapsed
                
                # Add to summary table
                chunk_table.add_row(
                    wallet_pk[:12] + "...",
                    "[green]Success[/green]",
                    str(swaps_found),
                    f"{elapsed:.2f}",
                    ""
                )
                
                rich_log.info(f"Successfully processed wallet {wallet_pk} in {elapsed:.2f}s. Found {swaps_found} swaps.")
                
            except Exception as e:
                # Record error in results
                results[wallet_pk] = {
                    "success": False,
                    "swaps_found": 0,
                    "new_wallets_found": 0,
                    "error": str(e)
                }
                
                # Record processing time if timer exists
                if f"wallet_{wallet_pk}" in rich_log.timers:
                    elapsed = rich_log.stop_timer(f"wallet_{wallet_pk}")
                    results[wallet_pk]["time"] = elapsed
                else:
                    results[wallet_pk]["time"] = 0.0
                    
                # Add to summary table
                chunk_table.add_row(
                    wallet_pk[:12] + "...",
                    "[red]Failed[/red]",
                    "0",
                    f"{results[wallet_pk]['time']:.2f}",
                    str(e)[:30] + "..." if len(str(e)) > 30 else str(e)
                )
                
                rich_log.error(f"Error processing wallet {wallet_pk}: {e}")
                stats.add_error(f"Error processing wallet {wallet_pk}: {e}")
                dashboard.set_status(f"[red]Error processing wallet {wallet_pk}[/red]", color="red")
    
    # Calculate chunk success rate
    success_count = sum(1 for r in results.values() if r["success"])
    total_swaps = sum(r["swaps_found"] for r in results.values())
    total_new_wallets = sum(r["new_wallets_found"] for r in results.values())
    
    # Stop the overall chunk timer
    chunk_elapsed = rich_log.stop_timer(f"chunk_{len(wallets)}_wallets")
    
    # Log performance metrics
    wallets_per_second = len(wallets) / chunk_elapsed if chunk_elapsed > 0 else 0
    swaps_per_second = total_swaps / chunk_elapsed if chunk_elapsed > 0 else 0
    
    rich_log.info(f"Completed chunk of {len(wallets)} wallets in {chunk_elapsed:.2f}s: {success_count} successes, {len(wallets) - success_count} failures")
    rich_log.info(f"Performance: {wallets_per_second:.2f} wallets/sec, {swaps_per_second:.2f} swaps/sec")
    
    # Display chunk summary in dashboard
    dashboard.add_action(f"Completed chunk: {success_count}/{len(wallets)} wallets successful, {total_swaps} swaps found, {wallets_per_second:.2f} wallets/sec", style="green")
    
    # Return the detailed results dictionary
    return results

async def _process_wallet_with_semaphore(pool, session, wallet_pk, semaphore):
    """Helper function to process a wallet with semaphore control.
    Returns tuple of (swaps_found, new_wallets_found)
    """
    async with semaphore:
        try:
            # Get initial stats to calculate differences
            swaps_before = stats.total_swaps_found
            wallets_before = stats.total_new_wallets_found
            
            # Process the wallet
            await crawl_wallet(pool, wallet_pk)
            
            # Calculate stats differences
            swaps_found = stats.total_swaps_found - swaps_before
            new_wallets_found = stats.total_new_wallets_found - wallets_before
            
            return swaps_found, new_wallets_found
        except Exception as e:
            # Log the error but allow it to be caught by the caller
            rich_log.error(f"Error in _process_wallet_with_semaphore for {wallet_pk}: {e}", exc_info=True)
            raise

async def main():
    """Main loop for the crawler. Fetches wallets from a queue and crawls them."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Solana Token-Centric Crawler")
    parser.add_argument("--instance-id", type=int, default=0, help="Instance ID for running multiple crawlers")
    parser.add_argument("--coordinator", action="store_true", help="Enable coordinator integration")
    parser.add_argument("--wallet-only", action="store_true", help="Enable wallet-only mode") # Added wallet-only arg
    parser.add_argument("--total-instances", type=int, default=1, help="Total number of crawler instances being run") # Added total-instances
    args = parser.parse_args()
    
    # Override environment variables with command line args
    global USE_COORDINATOR, INSTANCE_ID, WALLET_ONLY_MODE
    USE_COORDINATOR = args.coordinator or USE_COORDINATOR
    INSTANCE_ID = args.instance_id
    WALLET_ONLY_MODE = args.wallet_only or WALLET_ONLY_MODE # Apply wallet-only mode from arg
    TOTAL_INSTANCES = args.total_instances # Get total instances
    
    # Use the instance ID in dashboard and logs
    instance_suffix = f" (Instance #{INSTANCE_ID})" if INSTANCE_ID > 0 else ""
    
    # Print startup header with instance ID and coordinator mode
    dashboard.add_action(f"Startup: Solana Token-Centric Crawler{instance_suffix} {' (Coordinator Mode)' if USE_COORDINATOR else ''}", style="magenta")
    dashboard.set_status("[yellow]Starting up...[/yellow]", color="yellow")

    # Start main timer for session
    session_timer = rich_log.start_timer("main_session")

    if not DB:
        rich_log.critical(f"DB_URL not set{instance_suffix}. Crawler cannot start. Please set the DB_URL environment variable.")
        dashboard.set_status("[red]Database connection string (DB_URL) is not set![/red]", color="red")
        dashboard.add_error("DB_URL is not set!")
        with Live(dashboard.render(), refresh_per_second=4, console=console):
            await asyncio.sleep(3)
        return

    try:
        # Create connection pool
        pool_timer = rich_log.start_timer("create_pool")
        rich_log.info(f"Creating database connection pool{instance_suffix}")
        dashboard.set_status("[cyan]Connecting to database...[/cyan]", color="cyan")
        
        # Dynamically adjust pool size based on total instances
        # Aim for a collective max_size of ~150-200 and min_size of ~20-50 for all crawlers
        # Ensure individual instance minimums don't go too low (e.g., at least 2-3)
        
        # Calculate base pool sizes per instance
        # Example: 10 instances, target total max 150 -> 15 per instance
        # Example: 1 instance, target total max 100 (capped) -> 100 for this instance
        
        target_total_max_pool = 150
        target_total_min_pool = 30

        # Individual instance max pool size
        # If only 1 instance, it can take a larger pool, up to a cap (e.g., 100)
        # If multiple instances, divide the total target by the number of instances.
        if TOTAL_INSTANCES <= 1:
            max_pool_size_per_instance = min(target_total_max_pool, 100) # Cap for single instance
        else:
            max_pool_size_per_instance = max(5, target_total_max_pool // TOTAL_INSTANCES)
        
        # Individual instance min pool size
        # Similar logic, but ensure it's at least a small number (e.g., 2)
        if TOTAL_INSTANCES <= 1:
            min_pool_size_per_instance = min(target_total_min_pool, 20) # Cap for single instance
        else:
            min_pool_size_per_instance = max(2, target_total_min_pool // TOTAL_INSTANCES)
            
        # Ensure min is not greater than max
        min_pool_size_per_instance = min(min_pool_size_per_instance, max_pool_size_per_instance -1)
        min_pool_size_per_instance = max(1, min_pool_size_per_instance) # Absolute minimum of 1
        max_pool_size_per_instance = max(min_pool_size_per_instance +1, max_pool_size_per_instance) # Ensure max is at least min+1

        # If using coordinator, slightly increase min pool size for responsiveness, if possible
        if USE_COORDINATOR:
            min_pool_size_per_instance = max(min_pool_size_per_instance, 5) # Ensure at least 5 for coordinator if possible
            min_pool_size_per_instance = min(min_pool_size_per_instance, max_pool_size_per_instance -1)
            min_pool_size_per_instance = max(1, min_pool_size_per_instance) # Re-check absolute minimum
            max_pool_size_per_instance = max(min_pool_size_per_instance +1, max_pool_size_per_instance) # Re-check max

        rich_log.info(f"Instance {INSTANCE_ID}/{TOTAL_INSTANCES}: Calculated DB pool min={min_pool_size_per_instance}, max={max_pool_size_per_instance}")
        dashboard.add_action(f"Instance {INSTANCE_ID}: DB Pool Min={min_pool_size_per_instance}, Max={max_pool_size_per_instance}", style="blue")

        pool = await asyncpg.create_pool(
            DB,
            min_size=min_pool_size_per_instance,
            max_size=max_pool_size_per_instance,
            command_timeout=60
        )
        
        pool_elapsed = rich_log.stop_timer("create_pool")
        rich_log.info(f"Database pool created in {pool_elapsed:.3f}s{instance_suffix} (min={min_pool_size_per_instance}, max={max_pool_size_per_instance})")
        dashboard.add_action(f"Database connected in {pool_elapsed:.2f}s (pool: {min_pool_size_per_instance}-{max_pool_size_per_instance})", style="green")
        dashboard.set_status("[green]Database connected![/green]", color="green")
    except Exception as e:
        rich_log.critical(f"Failed to create database pool: {e}")
        dashboard.set_status("[red]Failed to create connection pool![/red]", color="red")
        dashboard.add_error(f"Failed to create connection pool: {e}")
        with Live(dashboard.render(), refresh_per_second=4, console=console):
            await asyncio.sleep(1)
        return

    # Create necessary schema tables
    try:
        dashboard.set_status("[cyan]Creating/ensuring schema tables...[/cyan]", color="cyan")
        await create_schema(pool)
        dashboard.add_action("Schema tables created/verified", style="green")
        dashboard.set_status("[green]Schema ready![/green]", color="green")
    except Exception as e:
        rich_log.critical(f"Failed to initialize schema: {e}")
        dashboard.set_status("[red]Failed to create required tables![/red]", color="red")
        dashboard.add_error(f"Failed to create required tables: {e}")
        with Live(dashboard.render(), refresh_per_second=4, console=console):
            await asyncio.sleep(3)
        return
    
    # Initialize coordinator client if enabled
    global coordinator_client
    if USE_COORDINATOR:
        try:
            dashboard.set_status("[cyan]Initializing coordinator integration...[/cyan]", color="cyan")
            coordinator_client = CoordinatorClient(INSTANCE_ID, pool)
            registration_success = await coordinator_client.register()
            
            if registration_success:
                coordinator_client.start_heartbeat()
                dashboard.add_action(f"Coordinator integration active for instance {INSTANCE_ID}", style="green")
                dashboard.set_status("[green]Coordinator integration ready![/green]", color="green")
            else:
                rich_log.warning("Failed to register with coordinator. Continuing in standalone mode.")
                dashboard.add_action("Failed to register with coordinator. Continuing in standalone mode.", style="yellow")
                dashboard.set_status("[yellow]Coordinator registration failed. Using standalone mode.[/yellow]", color="yellow")
                USE_COORDINATOR = False
                coordinator_client = None
        except Exception as e:
            rich_log.error(f"Error initializing coordinator: {e}")
            dashboard.add_error(f"Coordinator initialization error: {e}")
            dashboard.set_status("[yellow]Coordinator initialization failed. Using standalone mode.[/yellow]", color="yellow")
            USE_COORDINATOR = False
            coordinator_client = None

    # Determine semaphore counts based on mode
    if WALLET_ONLY_MODE:
        rich_log.info("WALLET_ONLY_MODE Activated: Adjusting concurrency for wallet-focused crawling.")
        if USE_CHUNKED_PROCESSING:
            # With chunking, we set wallet_semaphore_count to CHUNK_SIZE
            # The actual concurrency will be handled by the chunk processor
            wallet_semaphore_count = CHUNK_SIZE
            token_semaphore_count = 1     # Token processing is skipped, set to nominal value
            dashboard.add_action(f"WALLET_ONLY_MODE: Using chunked processing with chunk size {CHUNK_SIZE}. Token processing disabled.", style="yellow")
        else:
            # Traditional high-concurrency approach without chunking
            wallet_semaphore_count = 150  # 10x the optimal chunk size as recommended
            token_semaphore_count = 1     # Token processing is skipped, set to nominal value
            dashboard.add_action(f"WALLET_ONLY_MODE: Wallet workers increased to {wallet_semaphore_count}. Token processing disabled.", style="yellow")
    else:
        wallet_semaphore_count = 150 # Default wallet workers
        token_semaphore_count = 75  # Default token processors

    wallet_semaphore = asyncio.Semaphore(wallet_semaphore_count)
    token_semaphore = asyncio.Semaphore(token_semaphore_count) # Will be used if not WALLET_ONLY_MODE
    rich_log.info(f"Concurrency Settings: Wallet Workers = {wallet_semaphore_count}, Token Processors = {token_semaphore_count}")
    dashboard.add_action(f"Concurrency: {wallet_semaphore_count} wallet workers, {token_semaphore_count} token processors.", style="cyan")

    async with aiohttp.ClientSession() as session:
        start_time = time.time()
        try:
            with Live(dashboard.render(), refresh_per_second=4, console=console) as live:
                while True:
                    # Always update the dashboard
                    live.update(dashboard.render())
                    # Print current stats as an action
                    dashboard.add_action(f"Stats: {stats.total_wallets_crawled} wallets, {stats.total_tokens_processed} tokens, {stats.total_swaps_found} swaps", style="cyan")
                    
                    # Check if we should use the coordinator or direct queue access
                    if USE_COORDINATOR and coordinator_client:
                        # Coordinator mode
                        
                        # Process wallets first (prioritize)
                        assigned_wallets = await coordinator_client.get_assigned_wallets()
                        
                        if assigned_wallets:
                            dashboard.set_status(f"[cyan]Processing {len(assigned_wallets)} assigned wallets from coordinator[/cyan]", color="cyan")
                            dashboard.add_action(f"Processing {len(assigned_wallets)} wallets assigned by coordinator", style="cyan")
                            
                            if WALLET_ONLY_MODE and USE_CHUNKED_PROCESSING:
                                # Process assigned wallets in chunks
                                for i in range(0, len(assigned_wallets), CHUNK_SIZE):
                                    wallet_chunk = assigned_wallets[i:i+CHUNK_SIZE]
                                    dashboard.set_status(f"[cyan]Processing chunk of {len(wallet_chunk)} wallets[/cyan]", color="cyan")
                                    try:
                                        # Process the chunk
                                        results = await process_wallet_chunk(pool, wallet_chunk, wallet_semaphore)
                                        
                                        # Mark wallets as completed in coordinator
                                        for wallet_pk in wallet_chunk:
                                            # Get swaps found for this wallet if available
                                            swaps_found = 0  # Default if not tracked
                                            await coordinator_client.complete_wallet(wallet_pk, swaps_found)
                                            
                                        dashboard.set_status(f"[green]Finished processing chunk of {len(wallet_chunk)} wallets[/green]", color="green")
                                    except Exception as e:
                                        rich_log.error(f"Error during chunk processing: {e}", exc_info=True)
                                        stats.add_error(f"Chunk processing error: {e}")
                                        dashboard.set_status(f"[red]Error during chunk processing[/red]", color="red")
                            else:
                                # Process assigned wallets one by one
                                for wallet_pk in assigned_wallets:
                                    dashboard.set_status(f"[cyan]Crawling wallet:[/cyan] [bold]{wallet_pk}[/bold]", color="cyan")
                                    dashboard.add_action(f"Crawling wallet: {wallet_pk}", style="cyan")
                                    try:
                                        async with wallet_semaphore:
                                            # Track swaps found for this wallet
                                            swaps_found_before = stats.total_swaps_found
                                            await crawl_wallet(pool, wallet_pk)
                                            swaps_found = stats.total_swaps_found - swaps_found_before
                                            
                                            # Mark wallet as completed in coordinator
                                            await coordinator_client.complete_wallet(wallet_pk, swaps_found)
                                            
                                        dashboard.add_action(f"Finished crawling wallet: {wallet_pk}", style="green")
                                        dashboard.set_status(f"[green]Finished crawling wallet:[/green] [bold]{wallet_pk}[/bold]", color="green")
                                    except Exception as e:
                                        rich_log.error(f"Error during crawl_wallet for {wallet_pk}: {e}", exc_info=True)
                                        stats.add_error(f"Error processing wallet {wallet_pk}: {e}")
                                        dashboard.set_status(f"[red]Error processing wallet {wallet_pk}[/red]", color="red")
                        
                        # Process tokens if not in wallet-only mode
                        if not WALLET_ONLY_MODE:
                            assigned_tokens = await coordinator_client.get_assigned_tokens()
                            
                            if assigned_tokens:
                                dashboard.set_status(f"[magenta]Processing {len(assigned_tokens)} assigned tokens from coordinator[/magenta]", color="magenta")
                                dashboard.add_action(f"Processing {len(assigned_tokens)} tokens assigned by coordinator", style="magenta")
                                
                                for mint in assigned_tokens:
                                    dashboard.set_status(f"[magenta]Processing token:[/magenta] [bold]{mint}[/bold]", color="magenta")
                                    dashboard.add_action(f"Processing token: {mint}", style="magenta")
                                    try:
                                        async with token_semaphore:
                                            # Track wallets found
                                            wallets_found_before = stats.total_new_wallets_found
                                            await process_token(pool, session, mint)
                                            wallets_found = stats.total_new_wallets_found - wallets_found_before
                                            
                                            # Mark token as completed in coordinator
                                            await coordinator_client.complete_token(mint, wallets_found)
                                            
                                        dashboard.add_action(f"Finished processing token: {mint}", style="green")
                                        dashboard.set_status(f"[green]Finished processing token:[/green] [bold]{mint}[/bold]", color="green")
                                    except Exception as e:
                                        rich_log.error(f"Error processing token {mint}: {e}", exc_info=True)
                                        stats.add_error(f"Error processing token {mint}: {e}")
                                        dashboard.set_status(f"[red]Error processing token {mint}[/red]", color="red")
                        
                        # If nothing to do, wait for coordinator to assign work
                        if not assigned_wallets and (WALLET_ONLY_MODE or not assigned_tokens):
                            dashboard.set_status("[yellow]Waiting for coordinator to assign work...[/yellow]", color="yellow")
                            dashboard.add_action("Waiting for coordinator to assign work...", style="yellow")
                            await asyncio.sleep(1.0)  # Longer sleep in coordinator mode to reduce polling
                    
                    else:
                        # Traditional queue mode (no coordinator)
                        
                        # Check queue status
                        await reseed_if_needed(pool)
                        live.update(dashboard.render())
                        
                        # Process wallets based on mode and chunking settings
                        if WALLET_ONLY_MODE and USE_CHUNKED_PROCESSING:
                            # Chunked processing for wallet-only mode
                            # Get a batch of wallets from the queue
                            wallets_to_process = []
                            for _ in range(CHUNK_SIZE):
                                wallet_to_crawl = await pop_wallet(pool)
                                if wallet_to_crawl:
                                    wallets_to_process.append(wallet_to_crawl)
                                else:
                                    break
                            
                            if wallets_to_process:
                                dashboard.set_status(f"[cyan]Processing chunk of {len(wallets_to_process)} wallets[/cyan]", color="cyan")
                                try:
                                    # Process the chunk
                                    await process_wallet_chunk(pool, wallets_to_process, wallet_semaphore)
                                    dashboard.set_status(f"[green]Finished processing chunk of {len(wallets_to_process)} wallets[/green]", color="green")
                                except Exception as e:
                                    rich_log.error(f"Error during chunk processing: {e}", exc_info=True)
                                    stats.add_error(f"Chunk processing error: {e}")
                                    dashboard.set_status(f"[red]Error during chunk processing[/red]", color="red")
                            else:
                                # No wallets available in the queue
                                dashboard.set_status("[yellow]No wallets available in WALLET_ONLY_MODE. Sleeping...[/yellow]", color="yellow")
                                dashboard.add_action("No wallets available in WALLET_ONLY_MODE. Sleeping...", style="yellow")
                                await asyncio.sleep(0.05)
                        else:
                            # Original processing logic (non-chunked)
                            # Process wallets first (prioritize)
                            wallet_to_crawl = await pop_wallet(pool)
                            if wallet_to_crawl:
                                dashboard.set_status(f"[cyan]Crawling wallet:[/cyan] [bold]{wallet_to_crawl}[/bold]", color="cyan")
                                dashboard.add_action(f"Crawling wallet: {wallet_to_crawl}", style="cyan")
                                try:
                                    async with wallet_semaphore:
                                        await crawl_wallet(pool, wallet_to_crawl)
                                    dashboard.add_action(f"Finished crawling wallet: {wallet_to_crawl}", style="green")
                                    dashboard.set_status(f"[green]Finished crawling wallet:[/green] [bold]{wallet_to_crawl}[/bold]", color="green")
                                except Exception as e:
                                    rich_log.error(f"Error during crawl_wallet for {wallet_to_crawl}: {e}", exc_info=True)
                                    stats.add_error(f"Error processing wallet {wallet_to_crawl}: {e}")
                                    dashboard.set_status(f"[red]Error processing wallet {wallet_to_crawl}[/red]", color="red")
                            
                            # If no wallets, process tokens (now also runs if a wallet was just processed)
                            if not WALLET_ONLY_MODE: # Only process tokens if not in wallet-only mode
                                mint_to_process = await pop_token(pool)
                                if mint_to_process:
                                    dashboard.set_status(f"[magenta]Processing token:[/magenta] [bold]{mint_to_process}[/bold]", color="magenta")
                                    dashboard.add_action(f"Processing token: {mint_to_process}", style="magenta")
                                    try:
                                        async with token_semaphore:
                                            await process_token(pool, session, mint_to_process)
                                        dashboard.add_action(f"Finished processing token: {mint_to_process}", style="green")
                                        dashboard.set_status(f"[green]Finished processing token:[/green] [bold]{mint_to_process}[/bold]", color="green")
                                    except Exception as e:
                                        rich_log.error(f"Error processing token {mint_to_process}: {e}", exc_info=True)
                                        stats.add_error(f"Error processing token {mint_to_process}: {e}")
                                        dashboard.set_status(f"[red]Error processing token {mint_to_process}[/red]", color="red")
                                elif not wallet_to_crawl: # Only sleep if no wallet was processed AND no token was processed
                                    dashboard.set_status("[yellow]No wallets or tokens available. Sleeping...[/yellow]", color="yellow")
                                    dashboard.add_action("No wallets or tokens available. Sleeping...", style="yellow")
                                    await asyncio.sleep(0.05)
                            elif not wallet_to_crawl: # In WALLET_ONLY_MODE and no wallet was processed
                                dashboard.set_status("[yellow]No wallets available in WALLET_ONLY_MODE. Sleeping...[/yellow]", color="yellow")
                                dashboard.add_action("No wallets available in WALLET_ONLY_MODE. Sleeping...", style="yellow")
                                await asyncio.sleep(0.05)
                    
                    # Print periodic summary
                    current_time = time.time()
                    if current_time - start_time > 30:
                        elapsed_min = (current_time - start_time) / 60
                        dashboard.add_action(f"Session running for {elapsed_min:.1f} min", style="cyan")
                        start_time = current_time
                        live.update(dashboard.render())
        except asyncio.CancelledError:
            dashboard.set_status("[yellow]Crawler task cancelled, shutting down...[/yellow]", color="yellow")
            dashboard.add_action("Crawler task cancelled, shutting down...", style="yellow")
        except Exception as e:
            rich_log.error(f"Unexpected critical error in main loop: {e}", exc_info=True)
            dashboard.add_error(f"Unexpected critical error: {e}")
            dashboard.set_status("[red]Unexpected critical error![/red]", color="red")
            with Live(dashboard.render(), refresh_per_second=4, console=console):
                await asyncio.sleep(3)
    
    # Stop coordinator heartbeat if active
    if coordinator_client:
        coordinator_client.stop_heartbeat()
        
    session_duration = rich_log.stop_timer("main_session")
    dashboard.add_action(f"Session complete. Duration: {session_duration/60:.1f} min", style="green")
    dashboard.set_status("[green]Session complete![/green]", color="green")
    with Live(dashboard.render(), refresh_per_second=4, console=console):
        await asyncio.sleep(5)

if __name__ == "__main__":
    rich_log.info("Starting crawl_worker.py script...")
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Solana Token-Centric Crawler")
    parser.add_argument("--instance-id", type=int, default=0, help="Instance ID for running multiple crawlers")
    parser.add_argument("--coordinator", action="store_true", help="Enable coordinator integration")
    parser.add_argument("--wallet-only", action="store_true", help="Enable wallet-only mode") # Added wallet-only arg
    parser.add_argument("--total-instances", type=int, default=1, help="Total number of crawler instances being run") # Added total-instances
    args = parser.parse_args()
    
    # Use the instance ID in log messages to differentiate multiple instances
    instance_suffix = f" (Instance #{args.instance_id})" if args.instance_id > 0 else ""
    rich_log.info(f"Starting crawler{instance_suffix}")
    
    # Basic check for environment variables at start
    if not DB or not HELIUS_RPC_URL:
        rich_log.critical(f"CRITICAL{instance_suffix}: DB_URL or HELIUS_RPC_URL environment variables are not set. Exiting crawl_worker.")
        
        # Print error message
        console.print(Panel(
            "[bold red]Missing required environment variables:[/bold red]\n"
            f"• DB_URL: {'[green]Set[/green]' if DB else '[red]Missing[/red]'}\n" 
            f"• HELIUS_RPC_URL: {'[green]Set[/green]' if HELIUS_RPC_URL else '[red]Missing[/red]'}\n" 
            f"• HELIUS_API_KEY: {'[green]Set[/green]' if os.getenv('HELIUS_API_KEY') else '[red]Missing[/red]'}\n" 
            f"• HELIUS_REST_URL: {'[green]Set[/green]' if os.getenv('HELIUS_REST_URL') else '[red]Missing[/red]'}\n\n" 
            "[yellow]Please set all required environment variables and restart.[/yellow]",
            title=f"[bold red]Configuration Error{instance_suffix}[/bold red]",
            border_style="red",
            expand=False
        ))
    else:
        # Print a startup panel
        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            rich_log.info(f"Received keyboard interrupt{instance_suffix}. Shutting down gracefully.")
            console.print(Panel(
                "[bold yellow]Received keyboard interrupt. Shutting down...[/bold yellow]",
                title=f"[bold yellow]Graceful Shutdown{instance_suffix}[/bold yellow]",
                border_style="yellow",
                expand=False
            ))
        except Exception as e:
            rich_log.critical(f"Unhandled exception in main{instance_suffix}: {e}", exc_info=True)
            console.print(Panel(
                f"[bold red]Unhandled exception:[/bold red]\n{str(e)}",
                title=f"[bold red]Fatal Error{instance_suffix}[/bold red]",
                border_style="red",
                expand=False
            ))
    rich_log.info(f"crawl_worker.py script finished or exited{instance_suffix}.") 