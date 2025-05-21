import asyncio
import os
import time
import statistics
from datetime import datetime
import asyncpg
import aiohttp
import sys
import random
import copy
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
logger = RichLogger("bottleneck_optimizer")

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
            "swaps": swap_total
        }

    def print_summary(self, config_name="Default"):
        """Print detailed summary of the test results."""
        self.end_time = time.time()
        total_duration = self.end_time - self.start_time
        
        console.print(Panel(
            f"[bold cyan]Configuration:[/bold cyan] [yellow]{config_name}[/yellow]\n"
            f"[bold cyan]Test Duration:[/bold cyan] [yellow]{total_duration:.2f}s[/yellow]\n"
            f"[bold cyan]Wallets Processed:[/bold cyan] [yellow]{self.counts.get('wallets_processed', 0)}[/yellow]\n"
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
async def fetch_wallets(pool, limit=50):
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

# Run a test with specific configuration
async def run_test_config(config: Dict[str, Any], wallets: List[str]) -> Tuple[Dict[str, Any], StatsCollector]:
    """Run a test with a specific configuration and return the results."""
    # Extract configuration parameters
    config_name = config["name"]
    tx_rate = config.get("tx_rate", 250)
    db_min_size = config.get("db_min_size", 10)
    db_max_size = config.get("db_max_size", 100)
    use_chunking = config.get("use_chunking", False)
    chunk_size = config.get("chunk_size", 10)
    
    console.print(f"\n[bold cyan]Starting test with configuration:[/bold cyan] [yellow]{config_name}[/yellow]")
    console.print(f"[cyan]TX Rate:[/cyan] {tx_rate}, [cyan]DB Pool:[/cyan] {db_min_size}-{db_max_size}, [cyan]Chunking:[/cyan] {use_chunking} ({chunk_size if use_chunking else 'N/A'})")
    
    # Create stats collector
    stats = StatsCollector()
    
    # Set up the rate limiter
    original_limiter = set_tx_limiter(tx_rate)
    
    try:
        # Create database pool
        pool = await asyncpg.create_pool(
            DB,
            min_size=db_min_size,
            max_size=db_max_size,
            command_timeout=30
        )
        
        # Start the test
        start_time = time.time()
        
        if use_chunking:
            # Process wallets in chunks
            await process_wallets_in_chunks(wallets, chunk_size, pool, stats)
        else:
            # Process all wallets at once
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
        
        # Calculate elapsed time
        elapsed = time.time() - start_time
        console.print(f"[green]Test '{config_name}' completed in {elapsed:.2f} seconds.[/green]")
        
        # Close the pool
        await pool.close()
        
    finally:
        # Restore the original limiter
        helpers.tx_limiter = original_limiter
    
    # Get summary dict for comparison
    summary = stats.get_summary_dict()
    summary["config_name"] = config_name
    
    return summary, stats

async def main():
    # Welcome message
    logger.info("Starting bottleneck optimizer to find the best configuration")
    console.print(Panel(
        "[bold cyan]This optimizer will:[/bold cyan]\n"
        "• Fetch 50 random wallets from the database\n"
        "• Test multiple configurations to find the optimal setup\n"
        "• Compare API call rates, database performance, and overall throughput\n"
        "• Recommend the best configuration for maximum performance\n\n"
        "[bold yellow]Note:[/bold yellow] This will perform real API calls to Helius with different rate limit settings.",
        title="[bold]Bottleneck Optimizer[/bold]",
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
    console.print("[cyan]Fetching random wallets from database...[/cyan]")
    wallets = await fetch_wallets(temp_pool, limit=50)
    await temp_pool.close()
    
    if not wallets:
        logger.critical("No wallets found in database")
        console.print("[bold red]Error:[/bold red] No wallets found in database.")
        return
    
    console.print(f"[green]Fetched {len(wallets)} wallets for testing.[/green]")
    
    # Define test configurations
    configurations = [
        {
            "name": "Default",
            "tx_rate": 100,  # Match Helius's stated 100 RPS limit
            "db_min_size": 10,
            "db_max_size": 60,
            "use_chunking": False
        },
        {
            "name": "High API Rate",
            "tx_rate": 250,  # Higher than Helius's stated limit to test if it's a bottleneck
            "db_min_size": 10,
            "db_max_size": 60,
            "use_chunking": False
        },
        {
            "name": "Maximum API Rate",
            "tx_rate": 500,  # Much higher to see if rate limiting is actually the bottleneck
            "db_min_size": 10,
            "db_max_size": 60,
            "use_chunking": False
        },
        {
            "name": "Larger DB Pool",
            "tx_rate": 100,
            "db_min_size": 20,
            "db_max_size": 100,
            "use_chunking": False
        },
        {
            "name": "Chunked Processing",
            "tx_rate": 100,
            "db_min_size": 10,
            "db_max_size": 60,
            "use_chunking": True,
            "chunk_size": 10
        },
        {
            "name": "Optimal Combined",
            "tx_rate": 250,
            "db_min_size": 20,
            "db_max_size": 100,
            "use_chunking": True,
            "chunk_size": 10
        }
    ]
    
    # Run all configurations
    results = []
    all_stats = {}
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("[bold green]{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    ) as progress:
        task = progress.add_task("[cyan]Testing configurations...", total=len(configurations))
        
        for config in configurations:
            progress.update(task, description=f"Testing: {config['name']}")
            
            summary, stats = await run_test_config(config, wallets)
            results.append(summary)
            all_stats[config["name"]] = stats
            
            progress.advance(task)
    
    # Rank configurations by performance (fastest completion time)
    ranked_results = sorted(results, key=lambda x: x["duration"])
    
    # Print summary of all configurations
    console.print("\n[bold magenta]===== Configuration Rankings (by speed) =====[/bold magenta]")
    
    comparison_table = Table(title="Configuration Comparison", box=box.ROUNDED, border_style="cyan")
    comparison_table.add_column("Rank", style="bold")
    comparison_table.add_column("Configuration", style="cyan")
    comparison_table.add_column("Duration (s)", style="yellow")
    comparison_table.add_column("API Rate", style="green")
    comparison_table.add_column("Peak Rate", style="green")
    comparison_table.add_column("API Avg Time (s)", style="red")
    comparison_table.add_column("Errors", style="red")
    
    for rank, result in enumerate(ranked_results, 1):
        # Format the API average time
        api_avg_time = result["avg_times"].get("helius_get_txs", 0)
        
        comparison_table.add_row(
            str(rank),
            result["config_name"],
            f"{result['duration']:.2f}",
            f"{result['api_call_rate']:.2f}/s",
            f"{result['peak_api_rate']}/s",
            f"{api_avg_time:.2f}",
            str(result["error_count"])
        )
    
    console.print(comparison_table)
    
    # Print detailed stats for the best configuration
    best_config = ranked_results[0]["config_name"]
    console.print(f"\n[bold green]===== Best Configuration: {best_config} =====[/bold green]")
    all_stats[best_config].print_summary(best_config)
    
    # Provide detailed analysis of the bottleneck
    console.print(Panel(
        "[bold cyan]Analysis and Recommendations:[/bold cyan]\n\n" +
        "\n".join([
            f"• [yellow]Best Configuration:[/yellow] {best_config}",
            f"• [yellow]Completion Time:[/yellow] {ranked_results[0]['duration']:.2f} seconds",
            f"• [yellow]API Call Rate:[/yellow] {ranked_results[0]['api_call_rate']:.2f} calls/second",
            f"• [yellow]Peak API Rate:[/yellow] {ranked_results[0]['peak_api_rate']} calls/second",
            "",
            "[bold cyan]Recommended Actions:[/bold cyan]",
            "• Use the settings from the best configuration in your production crawler",
            "• Consider further fine-tuning based on these results",
            "• Monitor for rate limiting errors from Helius"
        ]),
        title="[bold]Final Recommendations[/bold]",
        border_style="green"
    ))
    
    # If the best config isn't the highest API rate, suggest the bottleneck might be elsewhere
    if best_config != "Maximum API Rate" and ranked_results[0]["api_call_rate"] < 80:
        console.print(Panel(
            "[bold yellow]Note:[/bold yellow] The optimal configuration didn't use the highest API rate setting, "
            "which suggests that API rate limiting might not be the primary bottleneck. "
            "The bottleneck may be related to:\n\n"
            "• Network latency to Helius API servers\n"
            "• Helius API processing time (server-side latency)\n"
            "• Python asyncio overhead\n"
            "• Database connection management\n"
            "• JSON parsing and transaction extraction",
            title="[bold]Additional Insights[/bold]",
            border_style="yellow"
        ))

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold red]Test cancelled by user.[/bold red]")
    except Exception as e:
        console.print(f"[bold red]Unhandled error:[/bold red] {e}") 