import asyncio, os, asyncpg, aiohttp, time, random # Added random for potential future use, though current jitter is in helpers
from crypto_pipeline.utils.helpers import helius_get_txs, extract_swaps, helius_get_holders # helius_rest is used by these helpers
import logging
from solana.rpc.async_api import AsyncClient # For potential direct RPC calls

# === RICH TERMINAL OUTPUT SETUP ===
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.text import Text
from rich import box
import threading
from rich.layout import Layout

console = Console()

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
    logger.info(f"Database URL: {masked_db}")
else:
    logger.critical("CRITICAL: DB_URL is not set! Crawler cannot connect to the database.")

if not HELIUS_RPC_URL:
    logger.warning("WARNING: HELIUS_RPC_URL is not set. Direct Solana RPC calls will fail.")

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
        logger.info("insert_trades: No rows to insert.")
        return
    logger.info(f"insert_trades: Attempting to insert {len(rows)} trade records into raw_swaps.")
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
        logger.info(f"insert_trades: Successfully inserted {len(rows)} trade records.")
    except Exception as e:
        logger.error(f"insert_trades: Database error during copy_records_to_table: {e}", exc_info=True)
        # Consider which errors are fatal vs. retryable. For now, re-raise.
        raise 

async def safe_insert_trades(conn, rows, wallet_pk):
    """Safely insert trades and re-enqueue the wallet on failure.
    Args:
        conn: An active asyncpg database connection.
        rows (list): A list of tuples, where each tuple represents a trade record.
        wallet_pk (str): The wallet public key being processed.
    """
    if not rows:
        logger.info(f"safe_insert_trades: No rows to insert for wallet {wallet_pk}.")
        return
    try:
        await insert_trades(conn, rows)
        logger.info(f"safe_insert_trades: Successfully inserted trades for wallet {wallet_pk}.")
    except Exception as e:
        # Error is already logged by insert_trades, this adds context of re-enqueue.
        logger.error(f"safe_insert_trades: insert_trades failed for {wallet_pk} – re-enqueuing. Error: {e}")
        try:
            await conn.execute(
                "INSERT INTO wallet_queue(wallet_pk) VALUES($1) ON CONFLICT DO NOTHING",
                wallet_pk
            )
            logger.info(f"safe_insert_trades: Re-enqueued wallet {wallet_pk} due to insertion failure.")
        except Exception as db_err:
            logger.error(f"safe_insert_trades: Failed to re-enqueue wallet {wallet_pk} after insertion error: {db_err}", exc_info=True)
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
    
    new_tokens_added = 0
    
    # Extract unique mints from the rows (both mint_in and mint_out)
    unique_mints = set()
    for row in rows:
        mint_in, mint_out = row[2], row[3]  # Based on the tuple structure
        if mint_in and len(mint_in) > 0:
            unique_mints.add(mint_in)
        if mint_out and len(mint_out) > 0:  
            unique_mints.add(mint_out)
    
    logger.info(f"record_tokens_from_swaps: Found {len(unique_mints)} unique mints in swaps")
    
    # Record each mint and add to token_queue if not already seen
    for mint in unique_mints:
        try:
            # First, record in tokens_seen if not already there
            result = await conn.execute("""
                INSERT INTO tokens_seen(mint) 
                VALUES($1) 
                ON CONFLICT (mint) DO NOTHING
                """, mint)
                
            # Check if a new record was added to tokens_seen
            if result and "INSERT" in result and int(result.split()[1]) > 0:
                # If this is a new token, add it to token_queue for processing
                await conn.execute("""
                    INSERT INTO token_queue(mint) 
                    VALUES($1) 
                    ON CONFLICT DO NOTHING
                    """, mint)
                    
                new_tokens_added += 1
                logger.info(f"record_tokens_from_swaps: Added new token {mint} to token_queue")
                
        except Exception as e:
            logger.error(f"record_tokens_from_swaps: Error processing token {mint}: {e}", exc_info=True)
            
    logger.info(f"record_tokens_from_swaps: Added {new_tokens_added} new tokens to token_queue")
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
    logger.info(f"process_token: Starting to process token {mint}")
    # Call helius_get_holders. It now returns a list of owner strings.
    # The status_update lambda will pass messages to the stats object.
    holders = await helius_get_holders(session, mint, 
                                       status_update=lambda msg, color=None: stats.set_status(msg, color or "magenta"),
                                       top_n=1000 # Process up to 1000 largest token accounts
                                       )
    
    if not holders:
        logger.warning(f"process_token: No holders found for token {mint} by helius_get_holders (top_n=1000).")
        stats.set_status(f"[red]No holders processed for token {mint} (empty list from helper)[/red]", "red")
        stats.add_error(f"Token {mint}: No holders found (empty list from helper)")
        stats.inc('total_tokens_processed', 1) # Increment even if no holders, as we attempted to process it.
        return

    logger.info(f"process_token: Found {len(holders)} holder wallets for token {mint}. Preparing to enqueue.")
    new_wallets_actually_added = 0
    
    try:
        async with pool.acquire() as conn:
            # Record wallet-token relationships
            for wallet_pk in holders:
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
                        
                except Exception as e:
                    logger.error(f"process_token: Error processing holder {wallet_pk} for token {mint}: {e}", exc_info=True)
                    # Continue with next holder
            
            stats.inc('total_new_wallets_found', new_wallets_actually_added)
            stats.inc('total_tokens_processed', 1)
            logger.info(f"process_token: Successfully processed token {mint}. Added {new_wallets_actually_added} new wallets to the queue out of {len(holders)} holders.")
            stats.set_status(f"[green]Processed token {mint}.[/green] [cyan]New wallets found:[/cyan] [bold yellow]{new_wallets_actually_added}[/bold yellow]", "green")
    
    except Exception as e:
        logger.error(f"process_token: Database error while processing token {mint}: {e}", exc_info=True)
        stats.set_status(f"[red]DB error processing token {mint}: {e}[/red]", "red")
        stats.add_error(f"Token {mint}: DB error {e}")

async def crawl_wallet(pool, wallet_pk: str):
    """Crawls a single wallet for its transactions, extracts swaps, and stores them.
    Relies on helius_get_txs from helpers for Helius API calls, rate limiting, and retries.
    Args:
        pool: An asyncpg connection pool.
        wallet_pk (str): The public key of the wallet to crawl.
    """
    async with aiohttp.ClientSession() as session:
        last_sig = None
        total_ops_for_wallet = 0
        fetch_pass = 0
        MAX_FETCH_PASSES = 20
        swaps_this_wallet = 0
        new_tokens_found = 0
        
        # Record wallet in wallets_seen table
        try:
            async with pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO wallets_seen(wallet_pk) 
                    VALUES($1) 
                    ON CONFLICT (wallet_pk) DO NOTHING
                    """, wallet_pk)
        except Exception as e:
            logger.error(f"crawl_wallet: Error recording wallet {wallet_pk} in wallets_seen: {e}", exc_info=True)
            # Continue with the crawl despite this error
        
        while fetch_pass < MAX_FETCH_PASSES:
            fetch_pass += 1
            stats.set_status(f"[cyan]Crawling wallet:[/cyan] [bold]{wallet_pk}[/bold] [dim]pass {fetch_pass}[/dim]", "cyan")
            if fetch_pass > 1:
                await asyncio.sleep(1.0)
            try:
                txs = await helius_get_txs(session, wallet_pk, before=last_sig, status_update=lambda msg, color=None: stats.set_status(msg, color or "cyan"))
            except Exception as e:
                logger.error(f"crawl_wallet: Wallet {wallet_pk}, pass {fetch_pass}. Unhandled exception from helius_get_txs: {e}", exc_info=True)
                stats.set_status(f"[red]Error fetching transactions for wallet {wallet_pk}[/red]", "red")
                stats.add_error(f"Wallet {wallet_pk}: {e}")
                break
            if txs is None or not txs:
                logger.info(f"crawl_wallet: No transactions returned for wallet {wallet_pk} (pass {fetch_pass}, before: {last_sig}). Ending crawl for this wallet.")
                break
            
            # Added sleep after successful helius_get_txs call as per user suggestion
            await asyncio.sleep(0.15)

            try:
                ops_rows, new_last_sig = extract_swaps(txs, wallet_pk)
                if new_last_sig:
                    last_sig = new_last_sig
            except Exception as e:
                logger.error(f"crawl_wallet: Wallet {wallet_pk}, pass {fetch_pass}. Error calling extract_swaps: {e}", exc_info=True)
                stats.set_status(f"[red]Error extracting swaps for wallet {wallet_pk}[/red]", "red")
                stats.add_error(f"Wallet {wallet_pk}: {e}")
                break
            if ops_rows:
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
                except Exception as e:
                    logger.error(f"crawl_wallet: Wallet {wallet_pk}, pass {fetch_pass}. DB insertion failed: {e}", exc_info=True)
                    stats.set_status(f"[red]DB error for wallet {wallet_pk}[/red]", "red")
                    stats.add_error(f"Wallet {wallet_pk}: {e}")
                    break
            if len(txs) < 100:
                logger.info(f"crawl_wallet: Fetched less than 100 transactions ({len(txs)}) for wallet {wallet_pk}. Assuming end of history.")
                break
            if not last_sig:
                logger.warning(f"crawl_wallet: last_sig became None for wallet {wallet_pk} unexpectedly. Breaking.")
                break
        stats.inc('total_wallets_crawled', 1)
        if new_tokens_found > 0:
            stats.set_status(f"[green]Crawled wallet {wallet_pk}[/green] [cyan]Swaps:[/cyan] [bold yellow]{swaps_this_wallet}[/bold yellow] [cyan]New tokens:[/cyan] [bold yellow]{new_tokens_found}[/bold yellow]", "green")
        else:
            stats.set_status(f"[green]Crawled wallet {wallet_pk}[/green] [cyan]Swaps found:[/cyan] [bold yellow]{swaps_this_wallet}[/bold yellow]", "green")

async def seed_wallet_queue_with_conn(conn):
    """Seed the wallet_queue table with fallback wallets using a provided connection."""
    logger.info(f"[seed_wallet_queue_with_conn] Seeding wallet_queue with {len(FALLBACK_WALLETS)} wallets")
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
            logger.info(f"[seed_wallet_queue_with_conn] Added/Ensured wallet {wallet} in queue.")
        except Exception as e:
            # Log error but continue trying to seed other wallets.
            logger.error(f"[seed_wallet_queue_with_conn] Error adding/ensuring wallet {wallet}: {e}")

async def seed_token_queue_with_conn(conn):
    """Seed the token_queue table with fallback tokens using a provided connection."""
    logger.info(f"[seed_token_queue_with_conn] Seeding token_queue with {len(FALLBACK_TOKENS)} tokens")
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
            logger.info(f"[seed_token_queue_with_conn] Added/Ensured token {token} in queue.")
        except Exception as e:
            logger.error(f"[seed_token_queue_with_conn] Error adding/ensuring token {token}: {e}")

async def reseed_if_needed(pool):
    """Check if both queues are empty and reseed them if necessary."""
    logger.info("[reseed_if_needed] Checking if queues need reseeding")
    async with pool.acquire() as conn:
        wcnt = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
        tcnt = await conn.fetchval("SELECT COUNT(*) FROM token_queue")
        
        if wcnt == 0 and tcnt == 0:
            logger.info("[reseed_if_needed] Both queues empty, reseeding...")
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
            logger.info(f"[reseed_if_needed] Both queues empty → reseeded {len(FALLBACK_WALLETS)} wallets, {len(FALLBACK_TOKENS)} tokens")

async def pop_wallet(pool):
    """Pop from wallet_queue using primary key (wallet_pk). Uses FETCH FIRST instead of LIMIT."""
    logger.info("[pop_wallet] Attempting to pop a wallet from wallet_queue")
    async with pool.acquire() as conn:
        try:
            logger.debug("[pop_wallet] Fetching one wallet_pk")
            # Use FETCH FIRST 1 ROWS ONLY instead of LIMIT for compatibility
            row = await conn.fetchrow("SELECT wallet_pk FROM wallet_queue ORDER BY wallet_pk FETCH FIRST 1 ROWS ONLY")
            if not row:
                logger.info("[pop_wallet] No wallet found in wallet_queue")
                return None
                
            pk = row["wallet_pk"]
            logger.info(f"[pop_wallet] Found wallet_pk: {pk}. Attempting to delete.")
            # Separate delete operation after finding the PK
            await conn.execute("DELETE FROM wallet_queue WHERE wallet_pk = $1", pk)
            logger.info(f"[pop_wallet] Successfully popped wallet: {pk}")
            return pk
        except Exception as e:
            logger.error(f"[pop_wallet] Error popping wallet: {e}", exc_info=True)
            return None

async def pop_token(pool):
    """Pop from token_queue using primary key (mint). Uses FETCH FIRST instead of LIMIT."""
    logger.info("[pop_token] Attempting to pop a token from token_queue")
    async with pool.acquire() as conn:
        try:
            logger.debug("[pop_token] Fetching one mint")
            # Use FETCH FIRST 1 ROWS ONLY instead of LIMIT
            row = await conn.fetchrow("SELECT mint FROM token_queue ORDER BY mint FETCH FIRST 1 ROWS ONLY")
            if not row:
                logger.info("[pop_token] No token found in token_queue")
                return None
                
            mint = row["mint"]
            logger.info(f"[pop_token] Found mint: {mint}. Attempting to delete.")
            # Separate delete operation
            await conn.execute("DELETE FROM token_queue WHERE mint = $1", mint)
            logger.info(f"[pop_token] Successfully popped token: {mint}")
            return mint
        except Exception as e:
            logger.error(f"[pop_token] Error popping token: {e}", exc_info=True)
            return None

async def create_schema(pool):
    """Create the necessary database schema tables if they don't exist."""
    logger.info("Creating or ensuring schema tables exist")
    async with pool.acquire() as conn:
        try:
            # Create queue tables
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS wallet_queue (
                wallet_pk TEXT PRIMARY KEY
            )
            """)
            
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS token_queue (
                mint TEXT PRIMARY KEY
            )
            """)
            
            # Create tracking tables
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS tokens_seen (
                mint TEXT PRIMARY KEY,
                first_seen_at TIMESTAMPTZ DEFAULT NOW()
            )
            """)
            
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS wallets_seen (
                wallet_pk TEXT PRIMARY KEY,
                first_seen_at TIMESTAMPTZ DEFAULT NOW()
            )
            """)
            
            # Create relationship table
            await conn.execute("""
            CREATE TABLE IF NOT EXISTS wallet_holds_token (
                wallet_pk TEXT REFERENCES wallets_seen(wallet_pk),
                mint TEXT REFERENCES tokens_seen(mint),
                qty_ui DOUBLE PRECISION DEFAULT 0,
                recorded_at TIMESTAMPTZ DEFAULT NOW(),
                PRIMARY KEY (wallet_pk, mint)
            )
            """)
            
            logger.info("Schema tables created or verified")
        except Exception as e:
            logger.critical(f"Failed to create or verify schema tables: {e}", exc_info=True)
            raise

async def main():
    """Main loop for the crawler. Fetches wallets from a queue and crawls them."""
    if not DB:
        logger.critical("DB_URL not set. Crawler cannot start. Please set the DB_URL environment variable.")
        return
    try:
        pool = await asyncpg.create_pool(DB, min_size=4, max_size=16, command_timeout=60)
    except Exception as e:
        logger.critical(f"Failed to create database pool: {e}", exc_info=True)
        return
        
    # Create necessary schema tables
    try:
        await create_schema(pool)
    except Exception as e:
        logger.critical(f"Failed to initialize schema: {e}")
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
                            logger.error(f"[main] Error during crawl_wallet for {wallet_to_crawl}: {e}", exc_info=True)
                            stats.set_status(f"[red]Error crawling wallet:[/red] [bold]{wallet_to_crawl}[/bold]", "red")
                            stats.add_error(f"Wallet {wallet_to_crawl}: {e}")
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
                            logger.error(f"[main] Error processing token {mint_to_process}: {e}", exc_info=True)
                            stats.set_status(f"[red]Error processing token:[/red] [bold]{mint_to_process}[/bold]", "red")
                            stats.add_error(f"Token {mint_to_process}: {e}")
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
                    logger.error(f"[main] Unexpected critical error in main loop: {e}", exc_info=True)
                    stats.set_status(f"[red]Critical error: {e}[/red]", "red")
                    stats.add_error(f"Critical: {e}")
                    layout["lower"].update(stats.error_panel())
                    live.update(layout)
                    await asyncio.sleep(10.0)
    console.print(stats.summary_table())

if __name__ == "__main__":
    logger.info("Starting crawl_worker.py script...")
    # Basic check for environment variables at start
    if not DB or not HELIUS_RPC_URL:
        logger.critical("CRITICAL: DB_URL or HELIUS_RPC_URL environment variables are not set. Exiting crawl_worker.")
    else:
        # Print a startup panel
        console.print(Panel("[bold green]Starting Solana Token-Centric Crawler...[/bold green]", title="[cyan]Crypto Pipeline[/cyan]", style="bold blue"))
        asyncio.run(main())
    logger.info("crawl_worker.py script finished or exited.") 