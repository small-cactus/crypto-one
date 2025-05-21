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
from typing import Dict, List, Any, Tuple

# Add the project root to sys.path to ensure imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from crypto_pipeline.utils.helpers import helius_get_txs, extract_swaps
from crypto_pipeline.utils.rich_logger import RichLogger, console
from rich.table import Table
from rich.panel import Panel
from rich import box
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
import crypto_pipeline.utils.helpers as helpers

# Create a logger for this test script
logger = RichLogger("chunk_optimizer")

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
        self.end_time = None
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
            return 0, 0
        
        # Calculate calls per second over the entire test
        total_duration = self.end_time - self.start_time if self.end_time else time.time() - self.start_time
        total_calls = sum(self.api_calls.values())
        overall_rate = total_calls / total_duration if total_duration > 0 else 0
        
        # Calculate peak rate (in 1-second windows)
        windows = defaultdict(int)
        for timestamp, _ in self.api_calls_by_time:
            second = int(timestamp)
            windows[second] += 1
        
        peak_rate = max(windows.values()) if windows else 0
        
        return overall_rate, peak_rate

    def get_summary_dict(self):
        """Return a dictionary with key metrics for quick comparison."""
        self.end_time = time.time()
        total_duration = self.end_time - self.start_time
        
        api_rate, peak_rate = self.calculate_api_call_rate()
        
        # Calculate average times
        avg_times = {}
        for operation, times in self.timings.items():
            if times:
                avg_times[operation] = sum(times) / len(times)
                
        # Get total transactions and swaps
        tx_total = sum(self.tx_counts) if self.tx_counts else 0
        swap_total = sum(self.swap_counts) if self.swap_counts else 0
                
        return {
            "duration": total_duration,
            "wallets_processed": self.counts.get('wallets_processed', 0),
            "api_calls": sum(self.api_calls.values()),
            "api_call_rate": api_rate,
            "peak_api_rate": peak_rate,
            "max_concurrent_api": self.concurrent_ops['max_api_calls'],
            "max_concurrent_db": self.concurrent_ops['max_db_operations'],
            "avg_times": avg_times,
            "error_count": sum(len(errors) for errors in self.errors.values()),
            "transactions": tx_total,
            "swaps": swap_total,
            "wallets_per_second": self.counts.get('wallets_processed', 0) / total_duration if total_duration > 0 else 0
        }

    def print_summary(self, config_name="Default"):
        """Print detailed summary of the test results."""
        self.end_time = time.time()
        total_duration = self.end_time - self.start_time
        
        console.print(Panel(
            f"[bold cyan]Configuration:[/bold cyan] [yellow]{config_name}[/yellow]\n"
            f"[bold cyan]Test Duration:[/bold cyan] [yellow]{total_duration:.2f}s[/yellow]\n"
            f"[bold cyan]Wallets Processed:[/bold cyan] [yellow]{self.counts.get('wallets_processed', 0)}[/yellow]\n"
            f"[bold cyan]Wallets Per Second:[/bold cyan] [yellow]{self.counts.get('wallets_processed', 0) / total_duration:.2f}[/yellow]\n"
            f"[bold cyan]API Calls Made:[/bold cyan] [yellow]{sum(self.api_calls.values())}[/yellow]\n"
            f"[bold cyan]Database Operations:[/bold cyan] [yellow]{len(self.db_calls_by_time)}[/yellow]",
            title="[bold]Test Summary[/bold]",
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
            
            # We're only doing one pass for the benchmark
            break
    
    except Exception as e:
        stats.add_error("crawl_error", f"Unexpected error crawling wallet {wallet_pk}: {e}")
        logger.error(f"Unexpected error during crawl for wallet {wallet_pk}: {e}")
    
    logger.info(f"Completed crawl for wallet {wallet_pk}. Found {total_txs_found} transactions and {total_swaps_found} swaps.")
    return total_txs_found, total_swaps_found

# Function to temporarily modify tx_limiter
def set_tx_limiter(rate, period=1):
    """Temporarily modify the tx_limiter in helpers.py"""
    # Store the original limiter to restore later
    original_limiter = helpers.tx_limiter
    
    # Create and set the new limiter
    from aiolimiter import AsyncLimiter
    helpers.tx_limiter = AsyncLimiter(rate, period)
    
    return original_limiter

# Chunked wallet processing
async def process_wallets_in_chunks(wallets, chunk_size, pool, stats):
    """Process wallets in chunks instead of all at once."""
    all_results = []
    
    # Process wallets in chunks
    for i in range(0, len(wallets), chunk_size):
        chunk = wallets[i:i+chunk_size]
        logger.info(f"Processing chunk {i//chunk_size + 1} with {len(chunk)} wallets")
        
        async with aiohttp.ClientSession() as session:
            tasks = [
                crawl_wallet_with_stats(pool, session, wallet, stats)
                for wallet in chunk
            ]
            
            # Use asyncio.gather to run the chunk concurrently
            try:
                chunk_results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # Process any exceptions that were returned
                for j, result in enumerate(chunk_results):
                    if isinstance(result, Exception):
                        stats.add_error("task_exception", f"Task for wallet {chunk[j]} failed: {result}")
                    else:
                        all_results.append(result)
                
            except Exception as e:
                logger.error(f"Error during chunk execution: {e}")
                stats.add_error("gather_error", str(e))
                
    return all_results

# Run a test with specific chunk size
async def test_chunk_size(chunk_size: int, wallets: List[str]) -> Tuple[Dict[str, Any], StatsCollector]:
    """Run a test with a specific chunk size and return the results."""
    # Create a configuration name based on chunk size
    config_name = f"Chunk Size {chunk_size}"
    
    console.print(f"\n[bold cyan]Testing chunk size:[/bold cyan] [yellow]{chunk_size}[/yellow]")
    
    # Create stats collector
    stats = StatsCollector()
    
    # Set up the rate limiter to a high value (250) since we determined rate limiting isn't the bottleneck
    original_limiter = set_tx_limiter(250)
    
    try:
        # Create database pool with ample connections
        pool = await asyncpg.create_pool(
            DB,
            min_size=20,
            max_size=100,
            command_timeout=30
        )
        
        # Start the test
        start_time = time.time()
        
        # Process wallets in chunks
        await process_wallets_in_chunks(wallets, chunk_size, pool, stats)
        
        # Calculate elapsed time
        elapsed = time.time() - start_time
        console.print(f"[green]Chunk size {chunk_size} test completed in {elapsed:.2f} seconds.[/green]")
        
        # Close the pool
        await pool.close()
        
    finally:
        # Restore the original limiter
        helpers.tx_limiter = original_limiter
    
    # Get summary dict for comparison
    summary = stats.get_summary_dict()
    summary["config_name"] = config_name
    summary["chunk_size"] = chunk_size
    
    return summary, stats

async def main():
    # Welcome message
    logger.info("Starting chunk size optimizer to find the optimal concurrency")
    console.print(Panel(
        "[bold cyan]This optimizer will:[/bold cyan]\n"
        "• Fetch 100 random wallets from the database\n"
        "• Test multiple chunk sizes to find the optimal concurrency\n"
        "• Measure performance metrics for each chunk size\n"
        "• Recommend the best chunk size for your crawler\n\n"
        "[bold yellow]Note:[/bold yellow] This will perform real API calls to Helius.",
        title="[bold]Chunk Size Optimizer[/bold]",
        border_style="green"
    ))
    
    # Ask for confirmation
    console.print("\nPress Enter to continue or Ctrl+C to cancel...")
    try:
        input()
    except KeyboardInterrupt:
        console.print("[bold red]Test cancelled.[/bold red]")
        return
    
    # Create a temporary database pool for fetching wallets
    console.print("[cyan]Creating initial database pool to fetch wallets...[/cyan]")
    try:
        temp_pool = await asyncpg.create_pool(
            DB,
            min_size=5,
            max_size=10,
            command_timeout=30
        )
    except Exception as e:
        logger.critical(f"Failed to create initial database pool: {e}")
        console.print(f"[bold red]Error:[/bold red] Failed to create database pool: {e}")
        return
    
    # Fetch random wallets
    wallet_count = 100  # Use more wallets for a more comprehensive test
    console.print(f"[cyan]Fetching {wallet_count} random wallets from database...[/cyan]")
    wallets = await fetch_wallets(temp_pool, limit=wallet_count)
    await temp_pool.close()
    
    if not wallets:
        logger.critical("No wallets found in database")
        console.print("[bold red]Error:[/bold red] No wallets found in database.")
        return
    
    console.print(f"[green]Fetched {len(wallets)} wallets for testing.[/green]")
    
    # Define chunk sizes to test
    chunk_sizes = [5, 8, 10, 12, 15, 20, 25, 30]
    
    # Run all tests
    results = []
    all_stats = {}
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("[bold green]{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task("[cyan]Testing chunk sizes...", total=len(chunk_sizes))
        
        for chunk_size in chunk_sizes:
            progress.update(task, description=f"Testing chunk size: {chunk_size}")
            
            summary, stats = await test_chunk_size(chunk_size, wallets)
            results.append(summary)
            all_stats[f"Chunk Size {chunk_size}"] = stats
            
            progress.advance(task)
    
    # Rank configurations by wallets processed per second (throughput)
    ranked_results = sorted(results, key=lambda x: x["wallets_per_second"], reverse=True)
    
    # Print summary of all configurations
    console.print("\n[bold magenta]===== Chunk Size Rankings (by throughput) =====[/bold magenta]")
    
    comparison_table = Table(title="Chunk Size Comparison", box=box.ROUNDED, border_style="cyan")
    comparison_table.add_column("Rank", style="bold")
    comparison_table.add_column("Chunk Size", style="cyan")
    comparison_table.add_column("Wallets/sec", style="green")
    comparison_table.add_column("Duration (s)", style="yellow")
    comparison_table.add_column("Peak API Rate", style="green")
    comparison_table.add_column("API Avg Time (s)", style="red")
    comparison_table.add_column("Errors", style="red")
    
    for rank, result in enumerate(ranked_results, 1):
        # Format the API average time
        api_avg_time = result["avg_times"].get("helius_get_txs", 0)
        
        comparison_table.add_row(
            str(rank),
            str(result["chunk_size"]),
            f"{result['wallets_per_second']:.2f}",
            f"{result['duration']:.2f}",
            f"{result['peak_api_rate']}/s",
            f"{api_avg_time:.2f}",
            str(result["error_count"])
        )
    
    console.print(comparison_table)
    
    # Print detailed stats for the best configuration
    best_chunk_size = ranked_results[0]["chunk_size"]
    best_config = f"Chunk Size {best_chunk_size}"
    console.print(f"\n[bold green]===== Best Chunk Size: {best_chunk_size} =====[/bold green]")
    all_stats[best_config].print_summary(best_config)
    
    # Calculate the theoretical maximum throughput based on the average API call time
    best_api_avg_time = ranked_results[0]["avg_times"].get("helius_get_txs", 1.0)
    theoretical_max_per_call = 1.0 / best_api_avg_time if best_api_avg_time > 0 else 0
    theoretical_max_throughput = theoretical_max_per_call * best_chunk_size
    
    # Provide detailed analysis and recommendations
    console.print(Panel(
        "[bold cyan]Analysis and Recommendations:[/bold cyan]\n\n" +
        "\n".join([
            f"• [yellow]Best Chunk Size:[/yellow] {best_chunk_size}",
            f"• [yellow]Throughput:[/yellow] {ranked_results[0]['wallets_per_second']:.2f} wallets/second",
            f"• [yellow]Theoretical Max Throughput:[/yellow] {theoretical_max_throughput:.2f} wallets/second (with perfect parallelization)",
            f"• [yellow]API Call Average Time:[/yellow] {best_api_avg_time:.2f} seconds",
            "",
            "[bold cyan]Recommendations for Production:[/bold cyan]",
            f"• Set wallet_semaphore_count = {best_chunk_size * 10} (10x the optimal chunk size)",
            f"• Configure chunk processing with chunk_size = {best_chunk_size}",
            f"• Use a database pool with min_size=20, max_size=100",
            f"• Set tx_limiter to 250 RPS (higher than needed, but not limiting)",
            f"• Monitor for errors and adjust if needed"
        ]),
        title="[bold]Final Recommendations[/bold]",
        border_style="green"
    ))
    
    # Provide insights about the bottleneck
    console.print(Panel(
        "[bold yellow]Performance Insights:[/bold yellow]\n\n"
        f"• Your API calls to Helius take on average {best_api_avg_time:.2f} seconds each\n"
        f"• The bottleneck is API response time, not rate limits\n"
        f"• With chunk size {best_chunk_size}, you achieve {ranked_results[0]['wallets_per_second']:.2f} wallets/sec\n"
        f"• For maximum parallelism, you could run multiple instances of the crawler\n"
        f"• Consider contacting Helius about their API response times or exploring ways to reduce payload sizes",
        title="[bold]Bottleneck Analysis[/bold]",
        border_style="yellow"
    ))

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold red]Test cancelled by user.[/bold red]")
    except Exception as e:
        console.print(f"[bold red]Unhandled error:[/bold red] {e}") 