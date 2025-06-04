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

class CrawlerMonitor:
    def __init__(self):
        self.pool = None
        self.stats = {
            "wallets_crawled": 0,
            "tokens_processed": 0,
            "swaps_found": 0,
            "wallet_queue_size": 0,
            "token_queue_size": 0,
            "active_instances": 0,
            "wallets_per_hour": 0.0,
            "swaps_per_hour": 0.0,
            "assigned_wallets": 0, # For coordinator mode
            "assigned_tokens": 0,  # For coordinator mode
            "wallets_seen": 0,
            "tokens_seen": 0,
        }
        self.coordinator_instances = [] # For coordinator mode instances
        self.standalone_instances = [] # For standalone mode instances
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
        """Get statistics about the queues"""
        if not self.pool: return
        try:
            async with self.pool.acquire() as conn:
                self.stats["wallet_queue_size"] = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
                self.stats["token_queue_size"] = await conn.fetchval("SELECT COUNT(*) FROM token_queue")
                
                # Coordinator-specific stats (only if coordinator table exists)
                is_coordinator_setup = await conn.fetchval("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'crawler_instances')")
                if is_coordinator_setup:
                    self.stats["assigned_wallets"] = await conn.fetchval("SELECT COUNT(*) FROM wallet_assignments")
                    self.stats["assigned_tokens"] = await conn.fetchval("SELECT COUNT(*) FROM token_assignments")
                else:
                    self.stats["assigned_wallets"] = 0
                    self.stats["assigned_tokens"] = 0
        except Exception as e:
            console.print(f"[red]Error getting queue stats: {e}[/red]")

    async def get_processing_stats(self):
        """Get statistics about processing progress"""
        if not self.pool: return
        try:
            async with self.pool.acquire() as conn:
                self.stats["wallets_seen"] = await conn.fetchval("SELECT COUNT(*) FROM wallets_seen")
                self.stats["tokens_seen"] = await conn.fetchval("SELECT COUNT(*) FROM tokens_seen")
                self.stats["swaps_found"] = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps")
                
                runtime_hours = (datetime.now() - start_time).total_seconds() / 3600
                if runtime_hours > 0:
                    self.stats["wallets_per_hour"] = self.stats["wallets_seen"] / runtime_hours
                    self.stats["swaps_per_hour"] = self.stats["swaps_found"] / runtime_hours
                else:
                    self.stats["wallets_per_hour"] = 0.0
                    self.stats["swaps_per_hour"] = 0.0
        except Exception as e:
            console.print(f"[red]Error getting processing stats: {e}[/red]")
    
    async def fetch_coordinator_instances(self):
        """Fetches and updates self.coordinator_instances from DB. Returns True if coordinator setup is detected."""
        if not self.pool: return False
        self.coordinator_instances = []
        try:
            async with self.pool.acquire() as conn:
                table_exists = await conn.fetchval("SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'crawler_instances')")
                if not table_exists:
                    return False # No coordinator setup
                
                rows = await conn.fetch("""
                    SELECT instance_id, status, last_heartbeat, assigned_wallets, assigned_tokens, swaps_found, started_at
                    FROM crawler_instances
                    WHERE last_heartbeat > NOW() - INTERVAL '60 seconds'
                    ORDER BY instance_id
                """)
                
                for row in rows:
                    uptime = datetime.now(row["last_heartbeat"].tzinfo) - row["started_at"]
                    self.coordinator_instances.append({
                        "id": row["instance_id"],
                        "status": row["status"],
                        "last_heartbeat": row["last_heartbeat"],
                        "assigned_wallets": row["assigned_wallets"],
                        "assigned_tokens": row["assigned_tokens"],
                        "swaps_found": row["swaps_found"],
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
                
                if is_python_process and cmdline and any('crawl_worker.py' in part for part in cmdline):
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
        layout["main"].split_row(Layout(name="stats", ratio=1), Layout(name="instances", ratio=2))
        
        runtime = datetime.now() - start_time
        runtime_str = str(timedelta(seconds=int(runtime.total_seconds())))
        
        header_panel = Panel(
            f"[bold cyan]Solana Crawler Monitor ({self.current_mode} Mode)[/bold cyan] - [yellow]Runtime: {runtime_str}[/yellow] - [green]Update: {datetime.now().strftime('%H:%M:%S')}[/green]",
            border_style="blue", title="[bold]CRYPTO-ONE MONITORING SYSTEM[/bold]"
        )
        layout["header"].update(header_panel)
        
        # --- SYSTEM STATISTICS PANEL ---
        stats_table = Table(box=box.ROUNDED, title="System Statistics", border_style="cyan")
        stats_table.add_column("Metric", style="bold cyan")
        stats_table.add_column("Value", style="yellow")
        stats_table.add_row("Wallet Queue", f"{self.stats.get('wallet_queue_size', 0)}")
        stats_table.add_row("Token Queue", f"{self.stats.get('token_queue_size', 0)}")
        if self.current_mode == "Coordinator":
            stats_table.add_row("Wallets Assigned", f"{self.stats.get('assigned_wallets', 0)}")
            stats_table.add_row("Tokens Assigned", f"{self.stats.get('assigned_tokens', 0)}")
        stats_table.add_row("Total Wallets Seen", f"{self.stats.get('wallets_seen', 0)}")
        stats_table.add_row("Total Tokens Seen", f"{self.stats.get('tokens_seen', 0)}")
        stats_table.add_row("Total Swaps Found", f"{self.stats.get('swaps_found', 0)}")
        stats_table.add_row("Active Instances", f"{self.stats.get('active_instances', 0)}")
        stats_table.add_row("Wallets Seen/Hr", f"{self.stats.get('wallets_per_hour', 0):.1f}")
        stats_table.add_row("Swaps Found/Hr", f"{self.stats.get('swaps_per_hour', 0):.1f}")
        layout["stats"].update(stats_table)
        
        # --- INSTANCE TABLE ---
        combined_instances = self.coordinator_instances + self.standalone_instances
        if self.coordinator_instances:
            # Coordinator mode: show per-instance stats and a TOTAL row
            instances_table = Table(box=box.ROUNDED, title=f"Coordinator Instances (Per-Instance & Total)", border_style="green")
            instances_table.add_column("Inst#", style="cyan")
            instances_table.add_column("Status", style="yellow")
            instances_table.add_column("Assigned Wallets", style="magenta")
            instances_table.add_column("Assigned Tokens", style="magenta")
            instances_table.add_column("Swaps Found", style="green")
            instances_table.add_column("Uptime", style="blue")
            instances_table.add_column("Last Heartbeat", style="white")
            # Totals
            total_wallets = 0
            total_tokens = 0
            total_swaps = 0
            for instance in self.coordinator_instances:
                status_style = "green" if instance.get("status", "").lower() in ["active", "running"] else "yellow"
                assigned_wallets = instance.get('assigned_wallets', 0) or 0
                assigned_tokens = instance.get('assigned_tokens', 0) or 0
                swaps_found = instance.get('swaps_found', 0) or 0
                total_wallets += assigned_wallets
                total_tokens += assigned_tokens
                total_swaps += swaps_found
                instances_table.add_row(
                    str(instance.get("id", "N/A")),
                    f"[{status_style}]{instance.get('status', 'N/A')}[/{status_style}]",
                    str(assigned_wallets),
                    str(assigned_tokens),
                    str(swaps_found),
                    instance.get("uptime", "N/A"),
                    instance.get("last_heartbeat", datetime.now()).strftime('%H:%M:%S') if instance.get("last_heartbeat") else "-"
                )
            # Add TOTAL row
            instances_table.add_row(
                "[bold]TOTAL[/bold]",
                "-",
                f"[bold]{total_wallets}[/bold]",
                f"[bold]{total_tokens}[/bold]",
                f"[bold]{total_swaps}[/bold]",
                "-",
                "-"
            )
            layout["instances"].update(instances_table)
        elif self.standalone_instances:
            # Standalone mode: show per-process info
            instances_table = Table(box=box.ROUNDED, title=f"Standalone Crawler Instances (Process Info)", border_style="green")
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
                f"[yellow]No active crawler instances detected ({self.current_mode} mode).[/yellow]\n\n"
                f"If you just started the system, please wait a few seconds for processes to initialize and be detected.",
                title="Crawler Instances", border_style="yellow"
            ))
        return layout
    
    async def update_data_and_determine_mode(self):
        global last_update_time
        
        await self.get_queue_stats() # General stats, also checks for coordinator table for assigned counts
        await self.get_processing_stats() # General stats
        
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
                    console.print("[yellow]Monitor interrupted by user. Exiting...[/yellow]")
                    break
                except Exception as e:
                    console.print(f"[red]Error in monitoring loop: {e}[/red]")
                    console.print_exception(show_locals=True)
                    await asyncio.sleep(5)
        
        if self.pool and not self.pool.closed:
            await self.pool.close()
            # console.print("[yellow]Database connection closed[/yellow]") # Less verbose on exit

async def main():
    console.print("[bold cyan]Starting Crypto-One Crawler Monitor...[/bold cyan]")
    monitor = CrawlerMonitor()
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
        console.print("[bold yellow]Monitor stopped.[/bold yellow]")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold yellow]Monitor stopped by user (main).[/bold yellow]")
    except Exception as e:
        console.print(f"[bold red]Fatal error in __main__: {e}[/bold red]")
        console.print_exception(show_locals=True) 