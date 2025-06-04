#!/usr/bin/env python3

import asyncio
import os
import sys
import asyncpg
import time
from datetime import datetime, timedelta
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.progress import Progress, BarColumn, TextColumn
from rich import box
import psutil # Added for process scanning

# Add project root to path if needed
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Database connection
DB_URL = os.getenv("DB_URL")
if not DB_URL:
    print("Error: DB_URL environment variable not set")
    sys.exit(1)

# Rich console setup
console = Console()

# Global state
last_update_time = datetime.now()
start_time = datetime.now()

class PriceWorkerMonitor:
    def __init__(self):
        self.pool = None
        self.stats = {
            "swaps_analyzed": 0,
            "trades_matched": 0,
            "unanalyzed_queue_size": 0,
            "matching_queue_size": 0,
            "active_instances": 0,
            "swaps_per_hour": 0.0,
            "trades_per_hour": 0.0,
            "assigned_swaps": 0, # For coordinator mode
            "total_swaps": 0,
            "success_rate": 0.0,
        }
        self.coordinator_instances = [] # For coordinator mode instances
        self.standalone_instances = [] # For standalone mode instances
        self.recent_errors = [] # Store recent errors
        self.error_summary = {} # Track error counts by type
        self.running = True
        self.refresh_interval = 2  # seconds
        self.current_mode = "Unknown" # Can be 'Coordinator', 'Standalone', 'None Active'
        
    async def connect(self):
        """Connect to the database"""
        try:
            self.pool = await asyncpg.create_pool(
                DB_URL,
                min_size=1,
                max_size=5,
                command_timeout=10
            )
            # console.print("[green]Connected to database[/green]") # Less verbose on startup
        except Exception as e:
            console.print(f"[bold red]Failed to connect to database: {e}[/bold red]")
            console.print(f"[yellow]Ensure DB_URL is correct and PostgreSQL is running.[/yellow]")
            sys.exit(1)
        
    async def get_queue_stats(self):
        """Get statistics about the price worker queues"""
        if not self.pool: return
        try:
            async with self.pool.acquire() as conn:
                # Phase 1 queue - unanalyzed swaps
                self.stats["unanalyzed_queue_size"] = await conn.fetchval("""
                    SELECT COUNT(*) FROM raw_swaps 
                    WHERE tx_sig IS NOT NULL
                    AND price_in_sol IS NULL
                    AND (
                        (analysis_source IS NULL OR analysis_source = '')
                        OR (analysis_source LIKE 'failed: %%' AND last_attempt < NOW() - INTERVAL '4 hours')
                        OR (analysis_source = 'processing' AND last_attempt < NOW() - INTERVAL '10 minutes')
                    )
                    AND block_time < NOW() - INTERVAL '1 hour'
                """)
                
                # Phase 2 queue - ready for matching
                self.stats["matching_queue_size"] = await conn.fetchval("""
                    SELECT COUNT(DISTINCT (wallet_pk, mint_out)) FROM raw_swaps
                    WHERE price_in_sol IS NOT NULL
                    AND swap_type IS NOT NULL
                    AND tx_sig IS NOT NULL
                    AND analysis_source = 'on_chain_direct'
                """)
                
                # Coordinator-specific stats (only if coordinator table exists)
                is_coordinator_setup = await conn.fetchval("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'price_worker_instances')")
                if is_coordinator_setup:
                    self.stats["assigned_swaps"] = await conn.fetchval("SELECT COUNT(*) FROM price_swap_assignments")
                else:
                    self.stats["assigned_swaps"] = 0
        except Exception as e:
            console.print(f"[red]Error getting queue stats: {e}[/red]")

    async def get_processing_stats(self):
        """Get statistics about processing progress"""
        if not self.pool: return
        try:
            async with self.pool.acquire() as conn:
                # Total swaps analyzed (have price_in_sol)
                self.stats["swaps_analyzed"] = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE price_in_sol IS NOT NULL")
                
                # Total trades matched
                self.stats["trades_matched"] = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
                
                # Total swaps
                self.stats["total_swaps"] = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps")
                
                # Success rate
                if self.stats["total_swaps"] > 0:
                    self.stats["success_rate"] = (self.stats["swaps_analyzed"] / self.stats["total_swaps"]) * 100
                else:
                    self.stats["success_rate"] = 0.0
                
                runtime_hours = (datetime.now() - start_time).total_seconds() / 3600
                if runtime_hours > 0:
                    self.stats["swaps_per_hour"] = self.stats["swaps_analyzed"] / runtime_hours
                    self.stats["trades_per_hour"] = self.stats["trades_matched"] / runtime_hours
                else:
                    self.stats["swaps_per_hour"] = 0.0
                    self.stats["trades_per_hour"] = 0.0
        except Exception as e:
            console.print(f"[red]Error getting processing stats: {e}[/red]")
    
    async def get_recent_errors(self):
        """Get recent errors and failed analyses from the database"""
        if not self.pool: return
        try:
            async with self.pool.acquire() as conn:
                # Get recent REAL errors/failures (exclude invalid_swap as they're expected)
                recent_errors = await conn.fetch("""
                    SELECT id, tx_sig, mint_out, wallet_pk, analysis_source, last_attempt
                    FROM raw_swaps
                    WHERE (analysis_source LIKE 'failed: %' 
                           OR analysis_source LIKE 'error: %')
                    AND analysis_source != 'invalid_swap'
                    AND last_attempt > NOW() - INTERVAL '10 minutes'
                    ORDER BY last_attempt DESC
                    LIMIT 20
                """)
                
                # Get invalid swap count separately
                invalid_swap_count = await conn.fetchval("""
                    SELECT COUNT(*) FROM raw_swaps
                    WHERE analysis_source = 'invalid_swap'
                    AND last_attempt > NOW() - INTERVAL '10 minutes'
                """)
                
                self.recent_errors = []
                self.error_summary = {}
                
                for row in recent_errors:
                    error_type = row['analysis_source']
                    if error_type.startswith('failed: '):
                        error_type = error_type[8:]  # Remove 'failed: ' prefix
                    elif error_type.startswith('error: '):
                        error_type = error_type[7:]  # Remove 'error: ' prefix
                    
                    # Count error types
                    self.error_summary[error_type] = self.error_summary.get(error_type, 0) + 1
                    
                    # Store error details
                    self.recent_errors.append({
                        'id': row['id'],
                        'tx_sig': row['tx_sig'][:8] + '...' if row['tx_sig'] else 'N/A',
                        'mint': row['mint_out'][:8] + '...' if row['mint_out'] else 'N/A',
                        'wallet': row['wallet_pk'][:8] + '...' if row['wallet_pk'] else 'N/A',
                        'error': error_type,
                        'time': row['last_attempt'].strftime('%H:%M:%S') if row['last_attempt'] else 'N/A'
                    })
                
                # Get error counts by type for the last hour (excluding invalid_swap)
                error_counts = await conn.fetch("""
                    SELECT analysis_source, COUNT(*) as count
                    FROM raw_swaps
                    WHERE (analysis_source LIKE 'failed: %' 
                           OR analysis_source LIKE 'error: %')
                    AND analysis_source != 'invalid_swap'
                    AND last_attempt > NOW() - INTERVAL '1 hour'
                    GROUP BY analysis_source
                    ORDER BY count DESC
                """)
                
                # Store statistics
                self.stats["total_errors_hour"] = sum(row['count'] for row in error_counts)
                self.stats["invalid_swaps_hour"] = invalid_swap_count
                
                # Get totals for better statistics
                total_invalid_swaps = await conn.fetchval("""
                    SELECT COUNT(*) FROM raw_swaps WHERE analysis_source = 'invalid_swap'
                """)
                self.stats["total_invalid_swaps"] = total_invalid_swaps
                
        except Exception as e:
            console.print(f"[red]Error getting recent errors: {e}[/red]")

    async def fetch_coordinator_instances(self):
        """Fetches and updates self.coordinator_instances from DB. Returns True if coordinator setup is detected."""
        if not self.pool: return False
        self.coordinator_instances = []
        try:
            async with self.pool.acquire() as conn:
                table_exists = await conn.fetchval("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'price_worker_instances')")
                if not table_exists:
                    return False # No coordinator setup
                
                rows = await conn.fetch("""
                    SELECT instance_id, status, last_heartbeat, assigned_swaps, swaps_analyzed, swaps_failed, trades_matched, started_at
                    FROM price_worker_instances
                    WHERE last_heartbeat > NOW() - INTERVAL '60 seconds'
                    ORDER BY instance_id
                """)
                
                for row in rows:
                    uptime = datetime.now(row["last_heartbeat"].tzinfo) - row["started_at"]
                    self.coordinator_instances.append({
                        "id": row["instance_id"],
                        "status": row["status"],
                        "last_heartbeat": row["last_heartbeat"],
                        "assigned_swaps": row["assigned_swaps"],
                        "swaps_analyzed": row["swaps_analyzed"],
                        "swaps_failed": row["swaps_failed"],
                        "trades_matched": row["trades_matched"],
                        "uptime": str(timedelta(seconds=int(uptime.total_seconds()))),
                        "type": "Coordinator"
                    })
                return True # Coordinator setup detected
        except Exception as e:
            console.print(f"[red]Error getting coordinator instance stats: {e}[/red]")
            return False # Error, assume no coordinator setup for this cycle

    def fetch_standalone_instances(self):
        """Scans for and updates self.standalone_instances using psutil."""
        self.standalone_instances = []
        current_pid = os.getpid()
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time', 'exe']):
            try:
                if proc.info['pid'] == current_pid: continue

                p_exe = proc.info.get('exe') or ""
                p_name = proc.info.get('name') or ""
                cmdline = proc.info.get('cmdline')

                is_python_process = 'python' in p_name.lower() or 'python' in os.path.basename(p_exe).lower()
                
                if is_python_process and cmdline and any('price_worker.py' in part for part in cmdline):
                    instance_id = "N/A"
                    # More robust instance_id parsing
                    try:
                        idx = cmdline.index('--instance-id')
                        if idx + 1 < len(cmdline):
                            instance_id = cmdline[idx+1]
                    except ValueError:
                        pass # --instance-id not found
                    
                    uptime_seconds = int(time.time() - proc.info['create_time'])
                    self.standalone_instances.append({
                        "id": instance_id,
                        "status": "running",
                        "pid": proc.info['pid'],
                        "uptime": str(timedelta(seconds=uptime_seconds)),
                        "type": "Standalone"
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        self.standalone_instances = sorted(self.standalone_instances, key=lambda x: str(x.get('id', '0')))
    
    def render_layout(self):
        """Render the monitoring layout with per-instance and total stats"""
        layout = Layout()
        layout.split(Layout(name="header", size=3), Layout(name="main"))
        layout["main"].split_row(Layout(name="stats", ratio=1), Layout(name="instances", ratio=2), Layout(name="errors", ratio=1))
        
        runtime = datetime.now() - start_time
        runtime_str = str(timedelta(seconds=int(runtime.total_seconds())))
        
        # Determine current processing phase
        unanalyzed = self.stats.get('unanalyzed_queue_size', 0)
        matching = self.stats.get('matching_queue_size', 0)
        
        if unanalyzed > 1000:
            phase_status = "[cyan]Phase 1: Analyzing Swaps[/cyan]"
        elif matching > 10:
            phase_status = "[yellow]Phase 2: Matching Trades[/yellow]"
        else:
            phase_status = "[green]Processing Complete[/green]"
        
        header_panel = Panel(
            f"[bold cyan]Price Worker Monitor ({self.current_mode} Mode)[/bold cyan] - [yellow]Runtime: {runtime_str}[/yellow] - [green]Update: {datetime.now().strftime('%H:%M:%S')}[/green] - {phase_status}",
            border_style="blue", title="[bold]CRYPTO-ONE PRICE WORKER MONITORING[/bold]"
        )
        layout["header"].update(header_panel)
        
        # --- SYSTEM STATISTICS PANEL ---
        stats_table = Table(box=box.ROUNDED, title="Price Worker Statistics", border_style="cyan")
        stats_table.add_column("Metric", style="bold cyan")
        stats_table.add_column("Value", style="yellow")
        stats_table.add_row("Unanalyzed Queue", f"{self.stats.get('unanalyzed_queue_size', 0):,}")
        stats_table.add_row("Matching Queue", f"{self.stats.get('matching_queue_size', 0):,}")
        if self.current_mode == "Coordinator":
            stats_table.add_row("Assigned Swaps", f"{self.stats.get('assigned_swaps', 0):,}")
        stats_table.add_row("Total Swaps", f"{self.stats.get('total_swaps', 0):,}")
        stats_table.add_row("Swaps Analyzed", f"{self.stats.get('swaps_analyzed', 0):,}")
        stats_table.add_row("Trades Matched", f"{self.stats.get('trades_matched', 0):,}")
        
        # Calculate real success rate (excluding invalid swaps)
        total_attempts = self.stats.get('swaps_analyzed', 0) + self.stats.get('total_invalid_swaps', 0)
        if total_attempts > 0:
            real_success_rate = (self.stats.get('swaps_analyzed', 0) / total_attempts) * 100
        else:
            real_success_rate = 0.0
        
        stats_table.add_row("Success Rate", f"{real_success_rate:.1f}%")
        stats_table.add_row("Invalid Swaps", f"{self.stats.get('total_invalid_swaps', 0):,}")
        stats_table.add_row("Active Instances", f"{self.stats.get('active_instances', 0)}")
        stats_table.add_row("Swaps/Hr", f"{self.stats.get('swaps_per_hour', 0):.1f}")
        stats_table.add_row("Trades/Hr", f"{self.stats.get('trades_per_hour', 0):.1f}")
        # Show real errors vs invalid swaps
        stats_table.add_row("Real Errors (1h)", f"{self.stats.get('total_errors_hour', 0):,}")
        stats_table.add_row("Invalid TXs (1h)", f"{self.stats.get('invalid_swaps_hour', 0):,}")
        layout["stats"].update(stats_table)
        
        # --- ERROR PANEL ---
        if self.recent_errors:
            error_table = Table(box=box.ROUNDED, title="Real Errors (Last 10 min)", border_style="red")
            error_table.add_column("Time", style="white", width=8)
            error_table.add_column("Error Type", style="red", width=15)
            error_table.add_column("Swap ID", style="yellow", width=8)
            error_table.add_column("Tx Sig", style="blue", width=10)
            
            # Show up to 10 most recent real errors
            for error in self.recent_errors[:10]:
                error_table.add_row(
                    error['time'],
                    f"[red]{error['error'][:13]}[/red]",
                    str(error['id']),
                    error['tx_sig']
                )
            
            # Add error summary at the bottom
            if self.error_summary:
                error_table.add_row("", "", "", "")  # Separator
                error_table.add_row("[bold]Summary:", "", "", "")
                for error_type, count in sorted(self.error_summary.items(), key=lambda x: x[1], reverse=True)[:5]:
                    error_table.add_row("", f"[red]{error_type[:13]}[/red]", f"{count}x", "")
            
            layout["errors"].update(error_table)
        else:
            invalid_count = self.stats.get('invalid_swaps_hour', 0)
            layout["errors"].update(Panel(
                f"[green]No real errors detected[/green]\n\n"
                f"[blue]Invalid TXs (10min): {invalid_count}[/blue]\n"
                f"[dim]Non-swap transactions like:\n"
                f"• Token transfers\n"
                f"• NFT trades\n" 
                f"• DeFi operations\n"
                f"• Failed transactions[/dim]\n\n"
                f"[green]This is normal![/green]",
                title="Error Status", border_style="green"
            ))
        
        # --- INSTANCE TABLE ---
        combined_instances = self.coordinator_instances + self.standalone_instances
        if self.coordinator_instances:
            # Coordinator mode: show per-instance stats and a TOTAL row
            instances_table = Table(box=box.ROUNDED, title=f"Price Worker Instances (Per-Instance & Total)", border_style="green")
            instances_table.add_column("Inst#", style="cyan")
            instances_table.add_column("Status", style="yellow")
            instances_table.add_column("Assigned", style="blue")
            instances_table.add_column("Analyzed", style="green")
            instances_table.add_column("Failed", style="red")
            instances_table.add_column("Matched", style="green")
            instances_table.add_column("Uptime", style="blue")
            instances_table.add_column("Last Heartbeat", style="white")
            
            # Totals
            total_assigned = 0
            total_analyzed = 0
            total_failed = 0
            total_matched = 0
            
            for instance in self.coordinator_instances:
                status_style = "green" if instance.get("status", "").lower() in ["active", "running"] else "yellow"
                assigned_swaps = instance.get('assigned_swaps', 0) or 0
                analyzed_swaps = instance.get('swaps_analyzed', 0) or 0
                failed_swaps = instance.get('swaps_failed', 0) or 0
                matched_trades = instance.get('trades_matched', 0) or 0
                
                total_assigned += assigned_swaps
                total_analyzed += analyzed_swaps
                total_failed += failed_swaps
                total_matched += matched_trades
                
                instances_table.add_row(
                    str(instance.get("id", "N/A")),
                    f"[{status_style}]{instance.get('status', 'N/A')}[/{status_style}]",
                    str(assigned_swaps),
                    str(analyzed_swaps),
                    str(failed_swaps),
                    str(matched_trades),
                    instance.get("uptime", "N/A"),
                    instance.get("last_heartbeat", datetime.now()).strftime('%H:%M:%S') if instance.get("last_heartbeat") else "-"
                )
            
            # Add TOTAL row
            instances_table.add_row(
                "[bold]TOTAL[/bold]",
                "-",
                f"[bold]{total_assigned}[/bold]",
                f"[bold]{total_analyzed}[/bold]",
                f"[bold]{total_failed}[/bold]",
                f"[bold]{total_matched}[/bold]",
                "-",
                "-"
            )
            layout["instances"].update(instances_table)
        elif self.standalone_instances:
            # Standalone mode: show per-process info
            instances_table = Table(box=box.ROUNDED, title=f"Standalone Price Worker Instances (Process Info)", border_style="green")
            instances_table.add_column("Inst#", style="cyan")
            instances_table.add_column("PID", style="magenta")
            instances_table.add_column("Status", style="yellow")
            instances_table.add_column("Uptime", style="blue")
            for instance in self.standalone_instances:
                status_style = "green" if instance.get("status", "").lower() in ["active", "running"] else "yellow"
                instances_table.add_row(
                    str(instance.get("id", "N/A")),
                    str(instance.get("pid", "-")),
                    f"[{status_style}]{instance.get('status', 'N/A')}[/{status_style}]",
                    instance.get("uptime", "N/A")
                )
            layout["instances"].update(instances_table)
        else:
            layout["instances"].update(Panel(
                f"[yellow]No active price worker instances detected ({self.current_mode} mode).[/yellow]\n\n"
                f"If you just started the system, please wait a few seconds for processes to initialize and be detected.",
                title="Price Worker Instances", border_style="yellow"
            ))
        return layout
    
    async def update_data_and_determine_mode(self):
        global last_update_time
        
        await self.get_queue_stats() # General stats, also checks for coordinator table for assigned counts
        await self.get_processing_stats() # General stats
        await self.get_recent_errors() # Get recent errors
        
        has_coordinator_setup = await self.fetch_coordinator_instances() # Fetches coordinator_instances
        self.fetch_standalone_instances() # Fetches standalone_instances
        
        if self.coordinator_instances: # If we found active coordinator-managed instances
            self.current_mode = "Coordinator"
            self.stats["active_instances"] = len(self.coordinator_instances)
        elif self.standalone_instances: # If no coordinator instances, but standalone ones are running
            self.current_mode = "Standalone"
            self.stats["active_instances"] = len(self.standalone_instances)
        elif has_coordinator_setup: # Coordinator table exists, but no active instances
            self.current_mode = "Coordinator (Idle)"
            self.stats["active_instances"] = 0
        else: # No coordinator table, no standalone instances found
            self.current_mode = "None Active"
            self.stats["active_instances"] = 0
            
        last_update_time = datetime.now()
    
    async def run(self):
        """Main monitoring loop"""
        await self.connect()
        
        await self.update_data_and_determine_mode()
        initial_layout = self.render_layout()

        with Live(initial_layout, refresh_per_second=1.0/self.refresh_interval, screen=True, transient=True) as live:
            while self.running:
                try:
                    await self.update_data_and_determine_mode()
                    live.update(self.render_layout())
                    await asyncio.sleep(self.refresh_interval)
                except KeyboardInterrupt:
                    self.running = False
                    console.print("[yellow]Price worker monitor interrupted by user. Exiting...[/yellow]")
                    break
                except Exception as e:
                    console.print(f"[red]Error in monitoring loop: {e}[/red]")
                    console.print_exception(show_locals=True)
                    await asyncio.sleep(5)
        
        if self.pool and not self.pool.closed:
            await self.pool.close()
            # console.print("[yellow]Database connection closed[/yellow]") # Less verbose on exit

async def main():
    console.print("[bold cyan]Starting Crypto-One Price Worker Monitor...[/bold cyan]")
    monitor = PriceWorkerMonitor()
    try:
        await monitor.run()
    except KeyboardInterrupt:
        pass 
    except Exception as e:
        console.print(f"[bold red]Unhandled error in main: {e}[/bold red]")
        console.print_exception(show_locals=True)
    finally:
        if monitor.pool and not monitor.pool.closed:
            await monitor.pool.close()
        console.print("[bold yellow]Price worker monitor stopped.[/bold yellow]")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold yellow]Price worker monitor stopped by user (main).[/bold yellow]")
    except Exception as e:
        console.print(f"[bold red]Fatal error in __main__: {e}[/bold red]")
        console.print_exception(show_locals=True) 