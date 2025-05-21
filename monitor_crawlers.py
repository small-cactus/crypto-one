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
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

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
        self.instance_stats = [] # For coordinator mode instances
        self.standalone_instances = [] # For standalone mode instances
        self.running = True
        self.refresh_interval = 2  # seconds
        self.mode = "unknown" # Can be 'coordinator' or 'standalone'
        
    async def connect(self):
        """Connect to the database"""
        try:
            self.pool = await asyncpg.create_pool(
                DB_URL,
                min_size=1,
                max_size=5,
                command_timeout=10
            )
            console.print("[green]Connected to database[/green]")
        except Exception as e:
            console.print(f"[bold red]Failed to connect to database: {e}[/bold red]")
            console.print(f"[yellow]Ensure DB_URL is correct and PostgreSQL is running.[/yellow]")
            sys.exit(1)
        
    async def get_queue_stats(self):
        """Get statistics about the queues"""
        try:
            async with self.pool.acquire() as conn:
                self.stats["wallet_queue_size"] = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
                self.stats["token_queue_size"] = await conn.fetchval("SELECT COUNT(*) FROM token_queue")
                
                # Coordinator-specific stats
                if self.mode == "coordinator":
                    self.stats["assigned_wallets"] = await conn.fetchval("SELECT COUNT(*) FROM wallet_assignments")
                    self.stats["assigned_tokens"] = await conn.fetchval("SELECT COUNT(*) FROM token_assignments")
                else:
                    self.stats["assigned_wallets"] = 0
                    self.stats["assigned_tokens"] = 0
        except Exception as e:
            console.print(f"[red]Error getting queue stats: {e}[/red]")

    async def get_processing_stats(self):
        """Get statistics about processing progress"""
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
    
    async def get_coordinator_instance_stats(self):
        """Get statistics about each crawler instance from coordinator tables"""
        try:
            async with self.pool.acquire() as conn:
                table_exists = await conn.fetchval("""
                    SELECT EXISTS (
                        SELECT FROM information_schema.tables 
                        WHERE table_name = 'crawler_instances'
                    )
                """)
                
                if not table_exists:
                    self.mode = "standalone" # Infer mode if table is missing
                    return []
                
                self.mode = "coordinator" # Table exists, assume coordinator mode
                rows = await conn.fetch("""
                    SELECT 
                        instance_id, 
                        status, 
                        last_heartbeat, 
                        assigned_wallets, 
                        assigned_tokens,
                        swaps_found,
                        started_at
                    FROM crawler_instances
                    WHERE last_heartbeat > NOW() - INTERVAL '60 seconds' -- Only show recently active
                    ORDER BY instance_id
                """)
                
                instances = []
                for row in rows:
                    uptime = datetime.now(row["last_heartbeat"].tzinfo) - row["started_at"]
                    uptime_str = str(timedelta(seconds=int(uptime.total_seconds())))
                    
                    instances.append({
                        "id": row["instance_id"],
                        "status": row["status"],
                        "last_heartbeat": row["last_heartbeat"],
                        "assigned_wallets": row["assigned_wallets"],
                        "assigned_tokens": row["assigned_tokens"],
                        "swaps_found": row["swaps_found"],
                        "uptime": uptime_str,
                        "type": "Coordinator"
                    })
                
                self.instance_stats = instances
                self.stats["active_instances"] = len(instances)
                return instances
        except Exception as e:
            console.print(f"[red]Error getting coordinator instance stats: {e}[/red]")
            self.mode = "standalone" # Fallback if error
            return []

    def get_standalone_instance_stats(self):
        """Scan for and get statistics about standalone crawler instances using psutil"""
        if self.mode != "standalone": # Only run if determined to be in standalone mode
            return []

        standalone_instances = []
        current_pid = os.getpid()
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
            try:
                if proc.info['pid'] == current_pid:
                    continue # Skip the monitor process itself
                
                cmdline = proc.info.get('cmdline')
                if cmdline and 'python' in cmdline[0] and any('crawl_worker.py' in part for part in cmdline):
                    instance_id = "N/A"
                    for i, part in enumerate(cmdline):
                        if part == '--instance-id' and i + 1 < len(cmdline):
                            instance_id = cmdline[i+1]
                            break
                    
                    uptime_seconds = int(time.time() - proc.info['create_time'])
                    uptime_str = str(timedelta(seconds=uptime_seconds))

                    standalone_instances.append({
                        "id": instance_id,
                        "status": "running", # Inferred
                        "pid": proc.info['pid'],
                        "uptime": uptime_str,
                        "type": "Standalone"
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass # Process might have ended or access denied
        
        self.standalone_instances = sorted(standalone_instances, key=lambda x: x.get('id', '0'))
        if not self.instance_stats: # If no coordinator instances, update active count
            self.stats["active_instances"] = len(self.standalone_instances)
        return self.standalone_instances
    
    def render_layout(self):
        """Render the monitoring layout"""
        layout = Layout()
        layout.split(
            Layout(name="header", size=3),
            Layout(name="main")
        )
        layout["main"].split_row(
            Layout(name="stats", ratio=1),
            Layout(name="instances", ratio=2)
        )
        
        runtime = datetime.now() - start_time
        runtime_str = str(timedelta(seconds=int(runtime.total_seconds())))
        mode_display = self.mode.capitalize()

        header_panel = Panel(
            f"[bold cyan]Solana Crawler Monitor ({mode_display} Mode)[/bold cyan] - [yellow]Runtime: {runtime_str}[/yellow] - [green]Update: {datetime.now().strftime('%H:%M:%S')}[/green]",
            border_style="blue",
            title="[bold]CRYPTO-ONE MONITORING SYSTEM[/bold]"
        )
        layout["header"].update(header_panel)
        
        stats_table = Table(box=box.ROUNDED, title="System Statistics", border_style="cyan")
        stats_table.add_column("Metric", style="bold cyan")
        stats_table.add_column("Value", style="yellow")
        
        stats_table.add_row("Wallet Queue", f"{self.stats.get('wallet_queue_size', 0)}")
        stats_table.add_row("Token Queue", f"{self.stats.get('token_queue_size', 0)}")
        if self.mode == "coordinator":
            stats_table.add_row("Wallets Assigned", f"{self.stats.get('assigned_wallets', 0)}")
            stats_table.add_row("Tokens Assigned", f"{self.stats.get('assigned_tokens', 0)}")
        stats_table.add_row("Total Wallets Seen", f"{self.stats.get('wallets_seen', 0)}")
        stats_table.add_row("Total Tokens Seen", f"{self.stats.get('tokens_seen', 0)}")
        stats_table.add_row("Total Swaps Found", f"{self.stats.get('swaps_found', 0)}")
        stats_table.add_row("Active Instances", f"{self.stats.get('active_instances', 0)}")
        stats_table.add_row("Wallets Seen/Hr", f"{self.stats.get('wallets_per_hour', 0):.1f}")
        stats_table.add_row("Swaps Found/Hr", f"{self.stats.get('swaps_per_hour', 0):.1f}")
        
        layout["stats"].update(stats_table)
        
        # Combine coordinator and standalone instances for display
        all_instances_to_display = self.instance_stats + self.standalone_instances

        if all_instances_to_display:
            instances_table = Table(box=box.ROUNDED, title=f"Active Crawler Instances ({mode_display} Mode)", border_style="green")
            instances_table.add_column("ID", style="cyan")
            instances_table.add_column("Status", style="yellow")
            if self.mode == "coordinator" or any(inst.get('type') == 'Coordinator' for inst in all_instances_to_display):
                instances_table.add_column("Wallets", style="green")
                instances_table.add_column("Tokens", style="green")
                instances_table.add_column("Swaps", style="magenta")
                instances_table.add_column("Last Beat", style="dim")
            else: # Standalone specific columns
                 instances_table.add_column("PID", style="magenta")
            instances_table.add_column("Uptime", style="blue")
            instances_table.add_column("Type", style="blue")
            
            for instance in all_instances_to_display:
                status_style = "green" if instance.get("status") == "active" or instance.get("status") == "running" else "yellow"
                row_data = [
                    str(instance.get("id", "N/A")),
                    f"[{status_style}]{instance.get('status', 'N/A')}[/{status_style}]",
                ]
                if self.mode == "coordinator" or instance.get('type') == 'Coordinator':                    
                    row_data.extend([
                        str(instance.get("assigned_wallets", "-")),
                        str(instance.get("assigned_tokens", "-")),
                        str(instance.get("swaps_found", "-")),
                        instance.get("last_heartbeat", "N/A").strftime("%H:%M:%S") if instance.get("last_heartbeat") else "N/A",
                    ])
                else: # Standalone
                    row_data.append(str(instance.get("pid", "-")))
                
                row_data.extend([
                    instance.get("uptime", "N/A"),
                    instance.get("type", "Unknown")
                ])
                instances_table.add_row(*row_data)
            
            layout["instances"].update(instances_table)
        else:
            layout["instances"].update(Panel(
                f"[yellow]No active crawler instances found ({mode_display} mode).[/yellow]\n\n"
                f"Possible reasons:\n"
                f"• Crawlers are not running or have exited.\n"
                f"{'- Crawlers are not using coordinator mode (if expecting coordinator)' if self.mode != 'standalone' else ''}\n"
                f"{'- Coordinator DB table `crawler_instances` might be empty or missing.' if self.mode == 'coordinator' else ''}\n"
                f"• Database connection issues.",
                title="Crawler Instances",
                border_style="yellow"
            ))
        
        return layout
    
    async def update_stats_and_render(self):
        """Update all statistics and render the layout"""
        global last_update_time
        
        await self.get_queue_stats()
        await self.get_processing_stats()
        await self.get_coordinator_instance_stats() # This will set self.mode
        self.get_standalone_instance_stats() # This will run if mode is standalone
        
        last_update_time = datetime.now()
        return self.render_layout()
    
    async def run(self):
        """Main monitoring loop"""
        await self.connect()
        
        # Initial fetch and render to set mode correctly
        initial_layout = await self.update_stats_and_render()

        with Live(initial_layout, refresh_per_second=1, screen=True, transient=True) as live:
            while self.running:
                try:
                    layout_to_render = await self.update_stats_and_render()
                    live.update(layout_to_render)
                    await asyncio.sleep(self.refresh_interval)
                except KeyboardInterrupt:
                    self.running = False
                    console.print("[yellow]Monitor interrupted by user. Exiting...[/yellow]")
                    break
                except Exception as e:
                    console.print(f"[red]Error in monitoring loop: {e}[/red]")
                    console.print_exception(show_locals=True)
                    await asyncio.sleep(5)  # Wait a bit longer on error
        
        if self.pool:
            await self.pool.close()
            console.print("[yellow]Database connection closed[/yellow]")

async def main():
    console.print("[bold cyan]Starting Crypto-One Crawler Monitor...[/bold cyan]")
    
    monitor = CrawlerMonitor()
    try:
        await monitor.run()
    except KeyboardInterrupt:
        pass # Already handled in monitor.run()
    except Exception as e:
        console.print(f"[bold red]Unhandled error in main: {e}[/bold red]")
        console.print_exception(show_locals=True)
    finally:
        if monitor.pool and not monitor.pool.is_closed():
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