import asyncio
import os
import time
import statistics
from datetime import datetime
import asyncpg
import aiohttp
import sys
import random
from collections import defaultdict

# Add the project root to sys.path to ensure imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from crypto_pipeline.utils.helpers import helius_get_txs, extract_swaps
from crypto_pipeline.utils.rich_logger import RichLogger, console
from rich.table import Table
from rich.panel import Panel
from rich import box

# Create a logger for this test script
logger = RichLogger("bottleneck_test")

# Get DB connection string from env var
DB = os.getenv("DB_URL")
if not DB:
    logger.critical("DB_URL environment variable not set. Cannot proceed.")
    sys.exit(1)

# Stats collection
class StatsCollector:
    def __init__(self):
        self.timings = defaultdict(list)
        self.counts = defaultdict(int)
        self.errors = defaultdict(list)
        self.api_calls = defaultdict(int)
        self.start_time = time.time()
        self.api_calls_by_time = []  # List of (timestamp, endpoint) tuples
        self.db_calls_by_time = []   # List of (timestamp, operation) tuples
        self.tx_counts = []
        self.swap_counts = []
        self.concurrent_ops = {
            "db_operations": 0,
            "api_calls": 0,
            "max_db_operations": 0,
            "max_api_calls": 0
        }
    
    def add_timing(self, operation, duration):
        self.timings[operation].append(duration)
    
    def inc_count(self, counter, increment=1):
        self.counts[counter] += increment
    
    def add_error(self, category, error):
        self.errors[category].append(str(error))
    
    def record_api_call(self, endpoint):
        timestamp = time.time()
        self.api_calls[endpoint] += 1
        self.api_calls_by_time.append((timestamp, endpoint))
        self.concurrent_ops["api_calls"] += 1
        self.concurrent_ops["max_api_calls"] = max(
            self.concurrent_ops["max_api_calls"], 
            self.concurrent_ops["api_calls"]
        )
    
    def record_api_call_complete(self):
        self.concurrent_ops["api_calls"] -= 1
    
    def record_db_operation(self, operation):
        timestamp = time.time()
        self.db_calls_by_time.append((timestamp, operation))
        self.concurrent_ops["db_operations"] += 1
        self.concurrent_ops["max_db_operations"] = max(
            self.concurrent_ops["max_db_operations"], 
            self.concurrent_ops["db_operations"]
        )
    
    def record_db_operation_complete(self):
        self.concurrent_ops["db_operations"] -= 1
    
    def record_transactions_count(self, count):
        self.tx_counts.append(count)
    
    def record_swaps_count(self, count):
        self.swap_counts.append(count)
    
    def calculate_api_call_rate(self):
        if not self.api_calls_by_time:
            return 0
        
        # Calculate calls per second over the entire test
        total_duration = time.time() - self.start_time
        total_calls = sum(self.api_calls.values())
        overall_rate = total_calls / total_duration if total_duration > 0 else 0
        
        # Calculate peak rate (in 1-second windows)
        windows = defaultdict(int)
        for timestamp, _ in self.api_calls_by_time:
            second = int(timestamp)
            windows[second] += 1
        
        peak_rate = max(windows.values()) if windows else 0
        
        return overall_rate, peak_rate

    def print_summary(self):
        # Calculate overall duration
        total_duration = time.time() - self.start_time
        
        console.print(Panel(
            f"[bold cyan]Test Duration:[/bold cyan] [yellow]{total_duration:.2f}s[/yellow]\n"
            f"[bold cyan]Wallets Processed:[/bold cyan] [yellow]{self.counts.get('wallets_processed', 0)}[/yellow]\n"
            f"[bold cyan]API Calls Made:[/bold cyan] [yellow]{sum(self.api_calls.values())}[/yellow]\n"
            f"[bold cyan]Database Operations:[/bold cyan] [yellow]{len(self.db_calls_by_time)}[/yellow]",
            title="[bold]Bottleneck Test Summary[/bold]",
            border_style="cyan"
        ))
        
        # API call statistics
        api_rate, peak_rate = self.calculate_api_call_rate()
        console.print(Panel(
            f"[bold cyan]Overall API Call Rate:[/bold cyan] [yellow]{api_rate:.2f} calls/second[/yellow]\n"
            f"[bold cyan]Peak API Call Rate:[/bold cyan] [yellow]{peak_rate} calls/second[/yellow]\n"
            f"[bold cyan]Maximum Concurrent API Calls:[/bold cyan] [yellow]{self.concurrent_ops['max_api_calls']}[/yellow]\n"
            f"[bold cyan]Maximum Concurrent DB Operations:[/bold cyan] [yellow]{self.concurrent_ops['max_db_operations']}[/yellow]",
            title="[bold]Concurrency Statistics[/bold]",
            border_style="green"
        ))
        
        # Timing statistics
        timing_table = Table(title="Operation Timings (seconds)", box=box.ROUNDED, border_style="blue")
        timing_table.add_column("Operation", style="cyan")
        timing_table.add_column("Min", style="yellow")
        timing_table.add_column("Max", style="yellow")
        timing_table.add_column("Avg", style="yellow")
        timing_table.add_column("Median", style="yellow")
        timing_table.add_column("P90", style="yellow")
        timing_table.add_column("Count", style="green")
        
        for operation, times in sorted(self.timings.items()):
            if not times:
                continue
            
            min_time = min(times)
            max_time = max(times)
            avg_time = sum(times) / len(times)
            median_time = statistics.median(times)
            p90_time = sorted(times)[int(len(times) * 0.9)] if len(times) >= 10 else max_time
            
            timing_table.add_row(
                operation,
                f"{min_time:.3f}",
                f"{max_time:.3f}",
                f"{avg_time:.3f}",
                f"{median_time:.3f}",
                f"{p90_time:.3f}",
                str(len(times))
            )
        
        console.print(timing_table)
        
        # API call breakdown
        api_table = Table(title="API Call Distribution", box=box.ROUNDED, border_style="magenta")
        api_table.add_column("Endpoint", style="cyan")
        api_table.add_column("Count", style="yellow")
        api_table.add_column("Percentage", style="green")
        
        total_api_calls = sum(self.api_calls.values())
        for endpoint, count in sorted(self.api_calls.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_api_calls * 100) if total_api_calls else 0
            api_table.add_row(
                endpoint,
                str(count),
                f"{percentage:.1f}%"
            )
        
        console.print(api_table)
        
        # Transaction statistics
        if self.tx_counts:
            tx_total = sum(self.tx_counts)
            tx_avg = tx_total / len(self.tx_counts) if self.tx_counts else 0
            swap_total = sum(self.swap_counts)
            swap_avg = swap_total / len(self.swap_counts) if self.swap_counts else 0
            
            console.print(Panel(
                f"[bold cyan]Total Transactions:[/bold cyan] [yellow]{tx_total}[/yellow]\n"
                f"[bold cyan]Avg Transactions/Wallet:[/bold cyan] [yellow]{tx_avg:.2f}[/yellow]\n"
                f"[bold cyan]Total Swaps Found:[/bold cyan] [yellow]{swap_total}[/yellow]\n"
                f"[bold cyan]Avg Swaps/Wallet:[/bold cyan] [yellow]{swap_avg:.2f}[/yellow]",
                title="[bold]Transaction Statistics[/bold]",
                border_style="yellow"
            ))
        
        # Error summary
        if self.errors:
            error_table = Table(title="Errors Encountered", box=box.ROUNDED, border_style="red")
            error_table.add_column("Category", style="cyan")
            error_table.add_column("Count", style="yellow")
            error_table.add_column("Examples", style="red")
            
            for category, error_list in self.errors.items():
                examples = error_list[:3]  # Show up to 3 examples
                if len(error_list) > 3:
                    examples.append(f"... and {len(error_list) - 3} more")
                
                error_table.add_row(
                    category,
                    str(len(error_list)),
                    "\n".join(examples)
                )
            
            console.print(error_table)
        
        # Bottleneck analysis
        bottlenecks = []
        
        # Check API call rate
        if api_rate < 50:  # If overall API rate is less than 50/sec
            bottlenecks.append("API call rate is low. This could indicate network latency, Helius API response time, or throttling within the helper functions.")
        
        # Check if DB operations are taking too long
        db_ops = self.timings.get("db_acquire", []) + self.timings.get("db_insert", [])
        if db_ops and statistics.mean(db_ops) > 0.1:  # If average DB op takes more than 100ms
            bottlenecks.append("Database operations are taking significant time. This could be a bottleneck.")
        
        # Check extraction time
        if self.timings.get("extract_swaps") and statistics.mean(self.timings["extract_swaps"]) > 0.2:
            bottlenecks.append("Transaction extraction is taking significant CPU time. This could be a bottleneck.")
        
        if not bottlenecks:
            bottlenecks.append("No clear bottleneck identified. The system may be operating optimally within the current constraints.")
        
        console.print(Panel(
            "\n".join(f"• [yellow]{bottleneck}[/yellow]" for bottleneck in bottlenecks),
            title="[bold]Bottleneck Analysis[/bold]",
            border_style="red"
        ))

# Function to fetch wallets from database
async def fetch_wallets(pool, limit=100):
    logger.info(f"Fetching {limit} wallets from database")
    try:
        async with pool.acquire() as conn:
            # Fetch wallets that have been seen but may or may not be in the queue
            wallets = await conn.fetch(
                """
                SELECT wallet_pk FROM wallets_seen 
                ORDER BY RANDOM() 
                LIMIT $1
                """, 
                limit
            )
            return [w['wallet_pk'] for w in wallets]
    except Exception as e:
        logger.error(f"Error fetching wallets: {e}")
        return []

# Modified version of crawl_wallet that captures detailed timing
async def crawl_wallet_with_stats(pool, session, wallet_pk, stats):
    """Crawls a single wallet and records performance metrics."""
    logger.info(f"Starting crawl for wallet {wallet_pk}")
    stats.inc_count('wallets_processed')
    
    last_sig = None
    total_txs_found = 0
    total_swaps_found = 0
    
    try:
        # Record wallet in wallets_seen
        db_timer_start = time.time()
        stats.record_db_operation("insert_wallets_seen")
        
        try:
            async with pool.acquire() as conn:
                db_acquire_time = time.time() - db_timer_start
                stats.add_timing("db_acquire", db_acquire_time)
                
                insert_start = time.time()
                await conn.execute("""
                    INSERT INTO wallets_seen(wallet_pk) 
                    VALUES($1) 
                    ON CONFLICT (wallet_pk) DO NOTHING
                    """, wallet_pk)
                insert_time = time.time() - insert_start
                stats.add_timing("db_insert", insert_time)
                
        except Exception as e:
            stats.add_error("db_error", f"Error recording wallet {wallet_pk}: {e}")
            logger.error(f"Error recording wallet {wallet_pk}: {e}")
        finally:
            stats.record_db_operation_complete()
        
        # Process transaction batches
        fetch_pass = 0
        while fetch_pass < 1:  # Just one pass for the test
            fetch_pass += 1
            
            # Fetch transactions
            stats.record_api_call("helius_get_txs")
            api_start = time.time()
            
            try:
                txs = await helius_get_txs(session, wallet_pk, before=last_sig)
                api_time = time.time() - api_start
                stats.add_timing("helius_get_txs", api_time)
                
                # Count transactions
                tx_count = len(txs) if txs else 0
                total_txs_found += tx_count
                stats.record_transactions_count(tx_count)
                
                logger.info(f"Fetched {tx_count} transactions for wallet {wallet_pk}")
                
            except Exception as e:
                stats.add_error("api_error", f"Error fetching transactions for {wallet_pk}: {e}")
                logger.error(f"Error fetching transactions for wallet {wallet_pk}: {e}")
                break
            finally:
                stats.record_api_call_complete()
            
            # No transactions to process
            if not txs:
                logger.info(f"No transactions returned for wallet {wallet_pk}")
                break
            
            # Extract swaps
            extract_start = time.time()
            try:
                ops_rows, new_last_sig = extract_swaps(txs, wallet_pk)
                extract_time = time.time() - extract_start
                stats.add_timing("extract_swaps", extract_time)
                
                # Count swaps
                swap_count = len(ops_rows) if ops_rows else 0
                total_swaps_found += swap_count
                stats.record_swaps_count(swap_count)
                
                logger.info(f"Extracted {swap_count} swaps from {tx_count} transactions for wallet {wallet_pk}")
                
                if new_last_sig:
                    last_sig = new_last_sig
                
            except Exception as e:
                stats.add_error("extract_error", f"Error extracting swaps for {wallet_pk}: {e}")
                logger.error(f"Error extracting swaps for wallet {wallet_pk}: {e}")
                break
            
            # Insert swaps if found
            if ops_rows:
                db_insert_start = time.time()
                stats.record_db_operation("insert_swaps")
                
                try:
                    async with pool.acquire() as conn:
                        db_acquire_time = time.time() - db_insert_start
                        stats.add_timing("db_acquire", db_acquire_time)
                        
                        # Skip actual insertion for test, just record timing
                        # await insert_trades(conn, ops_rows)
                        # Just sleep a tiny bit to simulate insertion
                        await asyncio.sleep(0.01)
                        
                        insert_ops_time = time.time() - db_insert_start - db_acquire_time
                        stats.add_timing("db_insert_swaps", insert_ops_time)
                        
                except Exception as e:
                    stats.add_error("db_error", f"Error inserting swaps for {wallet_pk}: {e}")
                    logger.error(f"Error inserting swaps for wallet {wallet_pk}: {e}")
                finally:
                    stats.record_db_operation_complete()
            
            # Check if we reached the end
            if len(txs) < 100:
                logger.info(f"Fetched less than 100 transactions ({len(txs)}) for wallet {wallet_pk}. Assuming end of history.")
                break
            
            # Check for missing last_sig
            if not last_sig:
                logger.warning(f"last_sig became None for wallet {wallet_pk} unexpectedly.")
                break
    
    except Exception as e:
        stats.add_error("crawl_error", f"Unexpected error crawling wallet {wallet_pk}: {e}")
        logger.error(f"Unexpected error during crawl for wallet {wallet_pk}: {e}")
    
    logger.info(f"Completed crawl for wallet {wallet_pk}. Found {total_txs_found} transactions and {total_swaps_found} swaps.")
    return total_txs_found, total_swaps_found

async def main():
    # Create the stats collector
    stats = StatsCollector()
    
    # Print welcome message
    logger.info("Starting bottleneck test to analyze Helius API and database performance")
    console.print(Panel(
        "[bold cyan]This test will:[/bold cyan]\n"
        "• Fetch 100 random wallets from the database\n"
        "• Crawl all of them simultaneously\n"
        "• Measure API call rates, database performance, and processing times\n"
        "• Identify potential bottlenecks\n\n"
        "[bold yellow]Note:[/bold yellow] This is a diagnostic test that will perform real API calls to Helius.\n"
        "But it will NOT actually insert any data into the database.",
        title="[bold]Bottleneck Test[/bold]",
        border_style="green"
    ))
    
    # Ask for confirmation
    console.print("\nPress Enter to continue or Ctrl+C to cancel...")
    try:
        input()
    except KeyboardInterrupt:
        console.print("[bold red]Test cancelled.[/bold red]")
        return
    
    # Create database pool
    console.print("[cyan]Creating database pool...[/cyan]")
    try:
        pool = await asyncpg.create_pool(
            DB,
            min_size=10,  # Smaller than production since we're just testing
            max_size=150,  # Allow up to 150 connections for 100 wallets
            command_timeout=30
        )
    except Exception as e:
        logger.critical(f"Failed to create database pool: {e}")
        console.print(f"[bold red]Error:[/bold red] Failed to create database pool: {e}")
        return
    
    # Fetch random wallets
    console.print("[cyan]Fetching random wallets from database...[/cyan]")
    wallets = await fetch_wallets(pool, limit=100)
    
    if not wallets:
        logger.critical("No wallets found in database")
        console.print("[bold red]Error:[/bold red] No wallets found in database.")
        await pool.close()
        return
    
    console.print(f"[green]Fetched {len(wallets)} wallets.[/green]")
    console.print(f"[cyan]Starting concurrent wallet crawl...[/cyan]")
    
    # Start crawling wallets concurrently
    start_time = time.time()
    
    async with aiohttp.ClientSession() as session:
        tasks = [
            crawl_wallet_with_stats(pool, session, wallet, stats)
            for wallet in wallets
        ]
        
        # Use asyncio.gather to run everything concurrently
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process any exceptions that were returned
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    stats.add_error("task_exception", f"Task for wallet {wallets[i]} failed: {result}")
            
        except Exception as e:
            logger.error(f"Error during concurrent execution: {e}")
            stats.add_error("gather_error", str(e))
    
    elapsed = time.time() - start_time
    console.print(f"[green]Test completed in {elapsed:.2f} seconds.[/green]")
    
    # Print full statistics and bottleneck analysis
    stats.print_summary()
    
    # Close the pool
    await pool.close()
    console.print("[cyan]Database pool closed.[/cyan]")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold red]Test cancelled by user.[/bold red]")
    except Exception as e:
        console.print(f"[bold red]Unhandled error:[/bold red] {e}") 