import asyncio, os, asyncpg, aiohttp, time, random # Added random for potential future use, though current jitter is in helpers
from crypto_pipeline.utils.helpers import helius_get_txs, extract_swaps, helius_get_holders # helius_rest is used by these helpers
import logging
from solana.rpc.async_api import AsyncClient # For potential direct RPC calls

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

# Create a rich logger instance for this module
rich_log = RichLogger("crawl_worker")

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

    def add_error(self, message):
        with self.lock:
            self.errors.append(message)
            if len(self.errors) > 3:
                self.errors = self.errors[-3:]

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
    '4XgfE3W7g4qH1i2ZdqiJ6uJ78qsMXJ9D9MxkAvVHtB1Z',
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

async def insert_trades(conn, rows):
    """Inserts trade records into the raw_swaps table using copy_records_to_table.
    Args:
        conn: An active asyncpg database connection.
        rows (list): A list of tuples, where each tuple represents a trade record.
    """
    if not rows:
        rich_log.info("insert_trades: No rows to insert.")
        return
        
    # Start timer for the insertion operation
    timer = rich_log.start_timer("insert_trades")
    
    rich_log.info(f"insert_trades: Attempting to insert {len(rows)} trade records into raw_swaps.")
    try:
        # Ensure column names match the table definition precisely.
        # Table definition (example): 
        # CREATE TABLE raw_swaps ( id SERIAL PRIMARY KEY, block_time TIMESTAMPTZ NOT NULL, 
        # wallet_pk TEXT NOT NULL, mint_in TEXT, mint_out TEXT, qty_in DOUBLE PRECISION, 
        # qty_out DOUBLE PRECISION, tx_sig TEXT NOT NULL UNIQUE );
        await conn.copy_records_to_table(
            "raw_swaps",
            records=rows,
            columns=("block_time", "wallet_pk", "mint_in", "mint_out", "qty_in", "qty_out", "tx_sig"),
            timeout=60 
        )
        
        # Stop timer and record elapsed time
        elapsed = rich_log.stop_timer("insert_trades")
        
        # Print success message with timing info
        console.print(Panel(
            f"[bold cyan]Records:[/bold cyan] [yellow]{len(rows)}[/yellow] trades\n"
            f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow] ({len(rows)/elapsed:.1f} trades/sec)",
            title="[bold green]Database Insert Successful[/bold green]",
            border_style="green",
            expand=False
        ))
        
        rich_log.info(f"insert_trades: Successfully inserted {len(rows)} trade records in {elapsed:.3f}s.")
    except Exception as e:
        # Stop timer if still running
        if "insert_trades" in rich_log.timers:
            rich_log.stop_timer("insert_trades")
            
        rich_log.error(f"insert_trades: Database error during copy_records_to_table: {e}", exc_info=True)
        
        # Print error message
        rich_log.print_error("Database Insert", f"Error inserting {len(rows)} trades", str(e))
        
        # Re-raise for caller handling
        raise 

async def safe_insert_trades(conn, rows, wallet_pk):
    """Safely insert trades and re-enqueue the wallet on failure.
    Args:
        conn: An active asyncpg database connection.
        rows (list): A list of tuples, where each tuple represents a trade record.
        wallet_pk (str): The wallet public key being processed.
    """
    if not rows:
        rich_log.info(f"safe_insert_trades: No rows to insert for wallet {wallet_pk}.")
        return
        
    try:
        await insert_trades(conn, rows)
        rich_log.info(f"safe_insert_trades: Successfully inserted trades for wallet {wallet_pk}.")
    except Exception as e:
        # Error is already logged by insert_trades, this adds context of re-enqueue.
        rich_log.error(f"safe_insert_trades: insert_trades failed for {wallet_pk} – re-enqueuing. Error: {e}")
        
        try:
            # Start timer for re-enqueue operation
            timer_reenqueue = rich_log.start_timer(f"reenqueue_{wallet_pk}")
            
            # Re-enqueue the wallet
            await conn.execute(
                "INSERT INTO wallet_queue(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                wallet_pk
            )
            
            # Stop timer and get elapsed time
            elapsed = rich_log.stop_timer(f"reenqueue_{wallet_pk}")
            
            rich_log.info(f"safe_insert_trades: Re-enqueued wallet {wallet_pk} due to insertion failure.")
            
            # Print re-enqueue success message
            console.print(Panel(
                f"[bold cyan]Wallet:[/bold cyan] [yellow]{wallet_pk}[/yellow]\n"
                f"[bold cyan]Reason:[/bold cyan] Insert failure\n"
                f"[bold cyan]Status:[/bold cyan] Re-enqueued for later processing",
                title="[bold yellow]Wallet Re-enqueued[/bold yellow]",
                border_style="yellow",
                expand=False
            ))
            
        except Exception as db_err:
            rich_log.error(f"safe_insert_trades: Failed to re-enqueue wallet {wallet_pk} after insertion error: {db_err}", exc_info=True)
            rich_log.print_error("Re-enqueue Failed", f"Could not re-enqueue wallet {wallet_pk}", str(db_err))
            
        raise # Re-raise original error to signal failure to the caller (crawl_wallet)

async def record_tokens_from_swaps(conn, rows):
    """
    Record tokens seen in swaps and add to token_queue.
    Args:
        conn: An active asyncpg database connection
        rows: List of swap row tuples (block_time, wallet_pk, mint_in, mint_out, qty_in, qty_out, tx_sig)
    Returns:
        int: Number of new tokens added to the queue
    """
    if not rows:
        return 0
    
    # Start timer for token processing
    timer = rich_log.start_timer("record_tokens")
    
    new_tokens_added = 0
    
    # Extract unique mints from the rows (both mint_in and mint_out)
    unique_mints = set()
    for row in rows:
        mint_in, mint_out = row[2], row[3]  # Based on the tuple structure
        if mint_in and len(mint_in) > 0:
            unique_mints.add(mint_in)
        if mint_out and len(mint_out) > 0:  
            unique_mints.add(mint_out)
    
    rich_log.info(f"record_tokens_from_swaps: Found {len(unique_mints)} unique mints in swaps")
    
    # Create table for token tracking if there are mints
    if unique_mints:
        token_table = Table(title=f"Tokens Found in Swaps", box=ROUNDED, border_style="blue")
        token_table.add_column("Token", style="cyan")
        token_table.add_column("Status", style="yellow")
        
    # Record each mint and add to token_queue if not already seen
    for mint in unique_mints:
        try:
            # First, record in tokens_seen if not already there
            result = await conn.execute("""
                INSERT INTO tokens_seen(mint) 
                VALUES($1) 
                ON CONFLICT (mint) DO NOTHING
                """, mint)
                
            status = "Already Known"
                
            # Check if a new record was added to tokens_seen
            if result and "INSERT" in result and int(result.split()[1]) > 0:
                # If this is a new token, add it to token_queue for processing
                await conn.execute("""
                    INSERT INTO token_queue(mint) 
                    VALUES($1) 
                    ON CONFLICT DO NOTHING
                    """, mint)
                    
                new_tokens_added += 1
                status = "Added to Queue ✓"
                rich_log.info(f"record_tokens_from_swaps: Added new token {mint} to token_queue")
                
            # Add row to table if we created it
            if 'token_table' in locals():
                token_table.add_row(rich_log.token_name(mint), status)
                
        except Exception as e:
            rich_log.error(f"record_tokens_from_swaps: Error processing token {mint}: {e}", exc_info=True)
            
            # Add error row to table if we created it
            if 'token_table' in locals():
                token_table.add_row(rich_log.token_name(mint), f"[red]Error: {str(e)[:30]}...[/red]")
    
    # Stop timer and get elapsed time        
    elapsed = rich_log.stop_timer("record_tokens")
    
    # Print token table if we created it
    if 'token_table' in locals() and new_tokens_added > 0:
        console.print(token_table)
    
    # Print summary
    if new_tokens_added > 0:
        console.print(Panel(
            f"[bold cyan]New Tokens:[/bold cyan] [yellow]{new_tokens_added}[/yellow] of {len(unique_mints)} discovered\n"
            f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow]",
            title="[bold green]Token Discovery Complete[/bold green]",
            border_style="green",
            expand=False
        ))
            
    rich_log.info(f"record_tokens_from_swaps: Added {new_tokens_added} new tokens to token_queue in {elapsed:.3f}s")
    return new_tokens_added

async def process_token(pool, session, mint):
    """
    Fetch holders for a token and enqueue their wallets into wallet_queue.
    Relies on helius_get_holders from helpers for Helius API call, rate limiting, and retries.
    Args:
        pool: asyncpg pool
        session: aiohttp session
        mint: token mint address
    """
    # Start process timer
    timer = rich_log.start_timer(f"process_token_{mint}")
    
    rich_log.info(f"process_token: Starting to process token {mint}")
    
    # Call helius_get_holders. It now returns a list of owner strings.
    # The status_update lambda will pass messages to the stats object.
    holders = await helius_get_holders(session, mint, 
                                       status_update=lambda msg, color=None: stats.set_status(msg, color or "magenta"),
                                       top_n=250 # Process up to 250 largest token accounts
                                       )
    
    if not holders:
        rich_log.warning(f"process_token: No holders found for token {mint} by helius_get_holders (top_n=250).")
        stats.set_status(f"[red]No holders processed for token {mint} (empty list from helper)[/red]", "red")
        stats.add_error(f"Token {mint}: No holders found (empty list from helper)")
        stats.inc('total_tokens_processed', 1) # Increment even if no holders, as we attempted to process it.
        
        # Stop timer
        rich_log.stop_timer(f"process_token_{mint}")
        return

    rich_log.info(f"process_token: Found {len(holders)} holder wallets for token {mint}. Preparing to enqueue.")
    
    # Create progress display for wallet operations
    if len(holders) > 10:
        progress = rich_log.create_progress(f"Processing {len(holders)} holders for {rich_log.token_name(mint)}")
        task_id = progress.add_task("Adding wallets to queue...", total=len(holders))
    else:
        progress = None
    
    new_wallets_actually_added = 0
    wallets_already_in_queue = 0
    
    try:
        with progress if progress else rich_log.console:
            async with pool.acquire() as conn:
                # Record wallet-token relationships
                for i, wallet_pk in enumerate(holders):
                    if progress:
                        progress.update(task_id, completed=i)
                        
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
                        # Continue with next holder
                        
                if progress:
                    # Complete the progress bar
                    progress.update(task_id, completed=len(holders), description="Holders processed!")
            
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
        wallet_summary.add_row("Failed", str(len(holders) - new_wallets_actually_added - wallets_already_in_queue))
        wallet_summary.add_row("Processing Time", f"{elapsed:.2f}s")
        
        console.print(wallet_summary)
        
        rich_log.info(f"process_token: Successfully processed token {mint}. Added {new_wallets_actually_added} new wallets to the queue out of {len(holders)} holders in {elapsed:.2f}s.")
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
        MAX_FETCH_PASSES = 20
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
                    console.print(Panel(
                        f"[bold cyan]Wallet:[/bold cyan] [yellow]{wallet_pk}[/yellow]\n"
                        f"[bold cyan]First seen:[/bold cyan] [yellow]{first_seen_at.strftime('%Y-%m-%d %H:%M:%S')}[/yellow]",
                        title="[bold blue]Crawling Wallet History[/bold blue]",
                        border_style="blue",
                        expand=False
                    ))
                    
        except Exception as e:
            rich_log.error(f"Error recording wallet {wallet_pk} in wallets_seen: {e}", exc_info=True)
            rich_log.print_error("Database Operation", f"Error recording wallet {wallet_pk}", str(e))
            # Continue with the crawl despite this error
        
        # Create progress display for multi-pass fetching
        if MAX_FETCH_PASSES > 3:
            progress = rich_log.create_progress(f"Crawling wallet {wallet_pk}")
            task_id = progress.add_task(f"Fetching transactions (max {MAX_FETCH_PASSES} passes)", total=MAX_FETCH_PASSES)
        else:
            progress = None
        
        # Track fetch timing and results
        fetches = []
        
        with progress if progress else rich_log.console:
            while fetch_pass < MAX_FETCH_PASSES:
                fetch_pass += 1
                
                if progress:
                    progress.update(task_id, completed=fetch_pass-1, description=f"Pass {fetch_pass}/{MAX_FETCH_PASSES}: {'With signature ' + last_sig[:8] + '...' if last_sig else 'Initial fetch'}")
                
                stats.set_status(f"[cyan]Crawling wallet:[/cyan] [bold]{wallet_pk}[/bold] [dim]pass {fetch_pass}[/dim]", "cyan")
                
                if fetch_pass > 1:
                    await asyncio.sleep(1.0)
                    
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
                        
                    # Update progress if using it
                    if progress:
                        progress.update(task_id, description=f"Pass {fetch_pass}: Error fetching transactions")
                    
                    rich_log.print_error("Transaction Fetch", f"Error fetching transactions for {wallet_pk}", str(e))
                    break
                    
                # Record fetch time
                fetch_elapsed = rich_log.stop_timer(f"fetch_pass_{fetch_pass}_{wallet_pk}")
                
                # Handle empty results
                if txs is None or not txs:
                    rich_log.info(f"No transactions returned for wallet {wallet_pk} (pass {fetch_pass}, before: {last_sig}). Ending crawl.")
                    
                    # Update progress if using it
                    if progress:
                        progress.update(task_id, description=f"Pass {fetch_pass}: No more transactions")
                    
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
                
                # Added sleep after successful helius_get_txs call as per user suggestion
                await asyncio.sleep(0.15)

                # Start timer for extraction
                extract_timer = rich_log.start_timer(f"extract_pass_{fetch_pass}_{wallet_pk}")
                
                # Update progress if using it
                if progress:
                    progress.update(task_id, description=f"Pass {fetch_pass}: Extracting swaps from {len(txs)} transactions...")
                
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
                        
                    # Update progress if using it
                    if progress:
                        progress.update(task_id, description=f"Pass {fetch_pass}: Error extracting swaps")
                        
                    rich_log.print_error("Swap Extraction", f"Error extracting swaps for {wallet_pk}", str(e))
                    break
                    
                # Record extraction time
                extract_elapsed = rich_log.stop_timer(f"extract_pass_{fetch_pass}_{wallet_pk}")
                
                # Update progress if using it
                if progress and ops_rows:
                    progress.update(task_id, description=f"Pass {fetch_pass}: Found {len(ops_rows)} swaps")
                elif progress:
                    progress.update(task_id, description=f"Pass {fetch_pass}: No swaps in these transactions")
                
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
                            
                        # Update progress if using it
                        if progress:
                            progress.update(task_id, description=f"Pass {fetch_pass}: Database error")
                            
                        rich_log.print_error("Database Operation", f"Error inserting swaps for {wallet_pk}", str(e))
                        break
                        
                    # Record database time if timer was started
                    if f"db_pass_{fetch_pass}_{wallet_pk}" in rich_log.timers:
                        db_elapsed = rich_log.stop_timer(f"db_pass_{fetch_pass}_{wallet_pk}")
                
                # Check if we reached the end of the transaction history
                if len(txs) < 100:
                    rich_log.info(f"Fetched less than 100 transactions ({len(txs)}) for wallet {wallet_pk}. Assuming end of history.")
                    
                    # Update progress if using it
                    if progress:
                        progress.update(task_id, completed=fetch_pass, description=f"Pass {fetch_pass}: Reached end of history ({len(txs)} txs)")
                        
                    break
                    
                # Check for missing last_sig
                if not last_sig:
                    rich_log.warning(f"last_sig became None for wallet {wallet_pk} unexpectedly. Breaking.")
                    
                    # Update progress if using it
                    if progress:
                        progress.update(task_id, description=f"Pass {fetch_pass}: Missing pagination signature")
                        
                    break
                
            # Complete the progress
            if progress:
                progress.update(task_id, completed=MAX_FETCH_PASSES, description=f"Wallet crawl complete: {swaps_this_wallet} swaps found")
                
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
                
            console.print(fetch_table)
        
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
                
            console.print(token_table)
        
        # Print wallet crawl summary
        console.print(Panel(
            f"[bold cyan]Wallet:[/bold cyan] [yellow]{wallet_pk}[/yellow]\n"
            f"[bold cyan]Transactions processed:[/bold cyan] [yellow]{sum(f['tx_count'] for f in fetches)}[/yellow]\n"
            f"[bold cyan]Swaps found:[/bold cyan] [yellow]{swaps_this_wallet}[/yellow]\n"
            f"[bold cyan]Tokens involved:[/bold cyan] [yellow]{len(tokens_seen)}[/yellow]\n"
            f"[bold cyan]New tokens discovered:[/bold cyan] [yellow]{new_tokens_found}[/yellow]\n"
            f"[bold cyan]Total time:[/bold cyan] [yellow]{total_elapsed:.2f}s[/yellow]",
            title="[bold green]Wallet Crawl Complete[/bold green]",
            border_style="green",
            expand=False
        ))
        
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
    console.print(Panel(
        f"[bold cyan]Success:[/bold cyan] [green]{success_count}[/green] wallets\n"
        f"[bold cyan]Failed:[/bold cyan] [red]{failure_count}[/red] wallets\n"
        f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow]",
        title="[bold green]Wallet Queue Seeded[/bold green]",
        border_style="green",
        expand=False
    ))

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
        console.print(Panel(
            f"[bold cyan]Success:[/bold cyan] [green]{success_count}[/green] tokens\n"
            f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow]",
            title="[bold green]Token Queue Seeded[/bold green]",
            border_style="green",
            expand=False
        ))
    else:
        error_list = "\n".join(f"[red]• {err}[/red]" for err in errors)
        console.print(Panel(
            f"[bold cyan]Success:[/bold cyan] [green]{success_count}[/green] tokens\n"
            f"[bold cyan]Failed:[/bold cyan] [red]{failure_count}[/red] tokens\n"
            f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow]\n\n"
            f"{error_list}",
            title="[bold yellow]Token Queue Seeding Partial[/bold yellow]",
            border_style="yellow",
            expand=False
        ))

async def reseed_if_needed(pool):
    """Check if both queues are empty and reseed them if necessary."""
    rich_log.info("Checking if queues need reseeding")
    
    # Start timer
    timer = rich_log.start_timer("check_reseed")
    
    async with pool.acquire() as conn:
        wcnt = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
        tcnt = await conn.fetchval("SELECT COUNT(*) FROM token_queue")
        
        # Print queue status
        console.print(Panel(
            f"[bold cyan]Wallet Queue:[/bold cyan] [yellow]{wcnt}[/yellow] entries\n"
            f"[bold cyan]Token Queue:[/bold cyan] [yellow]{tcnt}[/yellow] entries",
            title="[bold blue]Queue Status[/bold blue]",
            border_style="blue",
            expand=False
        ))
        
        if wcnt == 0 and tcnt == 0:
            rich_log.info("Both queues empty, reseeding...")
            
            # Print reseeding notice
            console.print(Panel(
                "[bold yellow]Both queues are empty. Initiating reseeding procedure...[/bold yellow]",
                title="[bold yellow]Reseeding Required[/bold yellow]",
                border_style="yellow",
                expand=False
            ))
            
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
            # Seed tokens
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
            
            rich_log.info(f"Both queues empty → reseeded {len(FALLBACK_WALLETS)} wallets, {len(FALLBACK_TOKENS)} tokens in {reseed_elapsed:.3f}s")
            
            # Print reseeding success
            console.print(Panel(
                f"[bold cyan]Wallets reseeded:[/bold cyan] [yellow]{len(FALLBACK_WALLETS)}[/yellow]\n"
                f"[bold cyan]Tokens reseeded:[/bold cyan] [yellow]{len(FALLBACK_TOKENS)}[/yellow]\n"
                f"[bold cyan]Time:[/bold cyan] [yellow]{reseed_elapsed:.3f}s[/yellow]",
                title="[bold green]Reseeding Complete[/bold green]",
                border_style="green",
                expand=False
            ))
        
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
            console.print(Panel(
                f"[bold cyan]Wallet:[/bold cyan] [yellow]{pk}[/yellow]\n"
                f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow]",
                title="[bold green]Wallet Popped from Queue[/bold green]",
                border_style="green",
                expand=False
            ))
            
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
            console.print(Panel(
                f"[bold cyan]Token:[/bold cyan] [yellow]{rich_log.token_name(mint)}[/yellow] [dim]({mint})[/dim]\n"
                f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.3f}s[/yellow]",
                title="[bold green]Token Popped from Queue[/bold green]",
                border_style="green",
                expand=False
            ))
            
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
    console.print(Panel(
        "[bold cyan]Creating or ensuring all required database tables exist...[/bold cyan]",
        title="[bold blue]Schema Initialization[/bold blue]",
        border_style="blue",
        expand=False
    ))
    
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
            
        console.print(table)
        
        rich_log.info(f"Schema tables created or verified in {elapsed:.3f}s")
        
    except Exception as e:
        rich_log.critical(f"Failed to create or verify schema tables: {e}", exc_info=True)
        
        # Stop timer if still running
        if "create_schema" in rich_log.timers:
            rich_log.stop_timer("create_schema")
            
        # Print error message
        rich_log.print_error("Schema Creation", "Failed to create database schema", str(e))
        raise

async def main():
    """Main loop for the crawler. Fetches wallets from a queue and crawls them."""
    # Print startup header
    console.print(Panel(
        "[bold cyan]Solana Token-Centric Crawler[/bold cyan]\n"
        "[yellow]Discovering tokens and wallets across the Solana ecosystem[/yellow]",
        title="[bold magenta]Crypto Pipeline[/bold magenta]",
        border_style="magenta", 
        expand=False
    ))
    
    # Start main timer for session
    session_timer = rich_log.start_timer("main_session")
    
    if not DB:
        rich_log.critical("DB_URL not set. Crawler cannot start. Please set the DB_URL environment variable.")
        
        # Print error message
        console.print(Panel(
            "[bold red]Database connection string (DB_URL) is not set![/bold red]\n"
            "Please set the DB_URL environment variable and restart the crawler.",
            title="[bold red]Critical Error[/bold red]",
            border_style="red",
            expand=False
        ))
        return
        
    try:
        # Create connection pool
        pool_timer = rich_log.start_timer("create_pool")
        rich_log.info("Creating database connection pool")
        
        pool = await asyncpg.create_pool(DB, min_size=4, max_size=16, command_timeout=60)
        
        # Stop pool timer
        pool_elapsed = rich_log.stop_timer("create_pool")
        rich_log.info(f"Database pool created in {pool_elapsed:.3f}s")
        
        # Print connection success
        console.print(Panel(
            f"[bold cyan]Database:[/bold cyan] [yellow]PostgreSQL[/yellow]\n"
            f"[bold cyan]Pool size:[/bold cyan] [yellow]4-16 connections[/yellow]\n"
            f"[bold cyan]Connection time:[/bold cyan] [yellow]{pool_elapsed:.3f}s[/yellow]",
            title="[bold green]Database Connected[/bold green]",
            border_style="green",
            expand=False
        ))
        
    except Exception as e:
        rich_log.critical(f"Failed to create database pool: {e}")
        
        # Print error message
        rich_log.print_error("Database Connection", "Failed to create connection pool", str(e))
        return
        
    # Create necessary schema tables
    try:
        await create_schema(pool)
    except Exception as e:
        rich_log.critical(f"Failed to initialize schema: {e}")
        
        # Print error message
        rich_log.print_error("Schema Initialization", "Failed to create required tables", str(e))
        return
        
    # Live dashboard: stats table + status panel
    layout = Layout()
    layout.split_column(
        Layout(name="upper", ratio=2),
        Layout(name="middle", ratio=1),
        Layout(name="lower", ratio=1)
    )
    layout["upper"].update(stats.summary_table())
    layout["middle"].update(stats.status_panel())
    layout["lower"].update(stats.error_panel())
    
    # Create two separate worker pools
    wallet_semaphore = asyncio.Semaphore(3)  # Limit REST API calls when processing wallets
    token_semaphore = asyncio.Semaphore(5)   # Limit RPC calls when processing tokens
    
    with Live(layout, refresh_per_second=4, console=console, transient=True) as live:
        async with aiohttp.ClientSession() as session:
            while True:
                try:
                    stats.set_status("[yellow]Checking queues and reseeding if needed...[/yellow]", "yellow")
                    layout["middle"].update(stats.status_panel())
                    layout["lower"].update(stats.error_panel())
                    live.update(layout)
                    await reseed_if_needed(pool)
                    
                    # Prioritize wallet processing if there are wallets in the queue
                    wallet_to_crawl = await pop_wallet(pool)
                    if wallet_to_crawl:
                        stats.set_status(f"[cyan]Crawling wallet:[/cyan] [bold]{wallet_to_crawl}[/bold]", "cyan")
                        layout["middle"].update(stats.status_panel())
                        layout["lower"].update(stats.error_panel())
                        live.update(layout)
                        try:
                            async with wallet_semaphore:
                                await crawl_wallet(pool, wallet_to_crawl)
                            stats.set_status(f"[green]Finished wallet:[/green] [bold]{wallet_to_crawl}[/bold]", "green")
                        except Exception as e:
                            rich_log.error(f"Error during crawl_wallet for {wallet_to_crawl}: {e}", exc_info=True)
                            stats.set_status(f"[red]Error crawling wallet:[/red] [bold]{wallet_to_crawl}[/bold]", "red")
                            stats.add_error(f"Wallet {wallet_to_crawl}: {e}")
                            
                            # Print error message
                            rich_log.print_error("Wallet Crawling", f"Error processing wallet {wallet_to_crawl}", str(e))
                            
                        layout["upper"].update(stats.summary_table())
                        layout["middle"].update(stats.status_panel())
                        layout["lower"].update(stats.error_panel())
                        live.update(layout)
                        await asyncio.sleep(1.0)
                        continue
                        
                    # If no wallets, process tokens
                    mint_to_process = await pop_token(pool)
                    if mint_to_process:
                        stats.set_status(f"[magenta]Processing token:[/magenta] [bold]{mint_to_process}[/bold]", "magenta")
                        layout["middle"].update(stats.status_panel())
                        layout["lower"].update(stats.error_panel())
                        live.update(layout)
                        try:
                            async with token_semaphore:
                                await process_token(pool, session, mint_to_process)
                            stats.set_status(f"[green]Finished token:[/green] [bold]{mint_to_process}[/bold]", "green")
                        except Exception as e:
                            rich_log.error(f"Error processing token {mint_to_process}: {e}", exc_info=True)
                            stats.set_status(f"[red]Error processing token:[/red] [bold]{mint_to_process}[/bold]", "red")
                            stats.add_error(f"Token {mint_to_process}: {e}")
                            
                            # Print error message
                            rich_log.print_error("Token Processing", f"Error processing token {mint_to_process}", str(e))
                            
                        layout["upper"].update(stats.summary_table())
                        layout["middle"].update(stats.status_panel())
                        layout["lower"].update(stats.error_panel())
                        live.update(layout)
                        await asyncio.sleep(0.5)
                    else:
                        stats.set_status("[yellow]No wallets or tokens available. Sleeping...[/yellow]", "yellow")
                        layout["middle"].update(stats.status_panel())
                        layout["lower"].update(stats.error_panel())
                        live.update(layout)
                        await asyncio.sleep(2.0)
                    layout["upper"].update(stats.summary_table())
                    layout["middle"].update(stats.status_panel())
                    layout["lower"].update(stats.error_panel())
                    live.update(layout)
                except Exception as e:
                    rich_log.error(f"Unexpected critical error in main loop: {e}", exc_info=True)
                    stats.set_status(f"[red]Critical error: {e}[/red]", "red")
                    
                    # Print error message
                    rich_log.print_error("Main Loop", "Unexpected critical error", str(e))
                    
                    layout["lower"].update(stats.error_panel())
                    live.update(layout)
                    await asyncio.sleep(10.0)
                    
    # Calculate session duration
    session_duration = rich_log.stop_timer("main_session")
    
    # Print session summary
    console.print(stats.summary_table())
    
    console.print(Panel(
        f"[bold cyan]Session duration:[/bold cyan] [yellow]{session_duration/60:.1f} minutes[/yellow]\n"
        f"[bold cyan]Wallets crawled:[/bold cyan] [yellow]{stats.total_wallets_crawled}[/yellow]\n"
        f"[bold cyan]Tokens processed:[/bold cyan] [yellow]{stats.total_tokens_processed}[/yellow]\n"
        f"[bold cyan]Swaps found:[/bold cyan] [yellow]{stats.total_swaps_found}[/yellow]",
        title="[bold green]Crawler Session Complete[/bold green]",
        border_style="green",
        expand=False
    ))

if __name__ == "__main__":
    rich_log.info("Starting crawl_worker.py script...")
    # Basic check for environment variables at start
    if not DB or not HELIUS_RPC_URL:
        rich_log.critical("CRITICAL: DB_URL or HELIUS_RPC_URL environment variables are not set. Exiting crawl_worker.")
        
        # Print error message
        console.print(Panel(
            "[bold red]Missing required environment variables:[/bold red]\n"
            f"• DB_URL: {'[green]Set[/green]' if DB else '[red]Missing[/red]'}\n" 
            f"• HELIUS_RPC_URL: {'[green]Set[/green]' if HELIUS_RPC_URL else '[red]Missing[/red]'}\n" 
            f"• HELIUS_API_KEY: {'[green]Set[/green]' if os.getenv('HELIUS_API_KEY') else '[red]Missing[/red]'}\n" 
            f"• HELIUS_REST_URL: {'[green]Set[/green]' if os.getenv('HELIUS_REST_URL') else '[red]Missing[/red]'}\n\n" 
            "[yellow]Please set all required environment variables and restart.[/yellow]",
            title="[bold red]Configuration Error[/bold red]",
            border_style="red",
            expand=False
        ))
    else:
        # Print a startup panel
        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            rich_log.info("Received keyboard interrupt. Shutting down gracefully.")
            console.print(Panel(
                "[bold yellow]Received keyboard interrupt. Shutting down...[/bold yellow]",
                title="[bold yellow]Graceful Shutdown[/bold yellow]",
                border_style="yellow",
                expand=False
            ))
        except Exception as e:
            rich_log.critical(f"Unhandled exception in main: {e}", exc_info=True)
            console.print(Panel(
                f"[bold red]Unhandled exception:[/bold red]\n{str(e)}",
                title="[bold red]Fatal Error[/bold red]",
                border_style="red",
                expand=False
            ))
    rich_log.info("crawl_worker.py script finished or exited.") 