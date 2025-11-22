import asyncio
import asyncpg
import os
import sys
import time
import random
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Set, Tuple, Optional

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from crypto_pipeline.utils.rich_logger import RichLogger, console, Panel, Table, ROUNDED

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("price_coordinator")

# Create a rich logger
rich_log = RichLogger("price_coordinator")

# Environment variables
DB_URL = os.getenv("DB_URL")
if not DB_URL:
    rich_log.critical("DB_URL not set. Price coordinator cannot start.")
    sys.exit(1)

# Constants
SWAP_CHECK_INTERVAL = 5    # seconds between checks for swap queue status
LOCK_TIMEOUT = 30          # seconds after which a lock is considered stale
STATS_INTERVAL = 15        # seconds between stats updates
MAX_SWAPS_PER_INSTANCE = 1  # maximum swaps to assign to each instance
MIN_BATCH_SIZE = 10       # minimum batch size for chunk assignments

class PriceWorkerCoordinator:
    def __init__(self):
        self.pool = None
        self.worker_instances: Dict[int, Dict] = {}  # Map of instance_id to instance info
        self.active_swaps: Set[int] = set()  # Currently assigned swap IDs
        self.stats = {
            "unanalyzed_swap_queue": 0,
            "matching_queue": 0,
            "total_swaps_analyzed": 0,
            "total_trades_matched": 0,
            "instances_active": 0,
            "instances_idle": 0,
            "successful_analyses": 0,
            "failed_analyses": 0,
            "swap_assignments": 0,
            "last_updated": datetime.now()
        }
        self.running = True

    async def initialize_db(self):
        """Initialize database connection pool"""
        rich_log.info("Initializing database connection pool")
        self.pool = await asyncpg.create_pool(
            DB_URL,
            min_size=5,
            max_size=20,
            command_timeout=30
        )
        rich_log.info("Database connection pool initialized")
        
        # Create the required coordination tables
        await self.create_coordination_tables()

    async def create_coordination_tables(self):
        """Create tables needed for price worker coordination"""
        rich_log.info("Creating price worker coordination tables if they don't exist")
        async with self.pool.acquire() as conn:
            # Table to track price worker instances
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS price_worker_instances (
                    instance_id INTEGER PRIMARY KEY,
                    last_heartbeat TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    status TEXT NOT NULL DEFAULT 'idle',
                    assigned_swaps INTEGER NOT NULL DEFAULT 0,
                    swaps_analyzed INTEGER NOT NULL DEFAULT 0,
                    swaps_failed INTEGER NOT NULL DEFAULT 0,
                    trades_matched INTEGER NOT NULL DEFAULT 0,
                    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            
            # Table to track swap assignments
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS price_swap_assignments (
                    swap_id BIGINT PRIMARY KEY,
                    instance_id INTEGER NOT NULL REFERENCES price_worker_instances(instance_id),
                    assigned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    status TEXT NOT NULL DEFAULT 'assigned',
                    analysis_type TEXT NOT NULL DEFAULT 'phase1'
                )
            """)
            
            # Create indexes for performance
            await conn.execute("CREATE INDEX IF NOT EXISTS price_swap_assignments_instance_id_idx ON price_swap_assignments(instance_id)")
            await conn.execute("CREATE INDEX IF NOT EXISTS price_swap_assignments_status_idx ON price_swap_assignments(status)")
            
            rich_log.info("Price worker coordination tables created or verified")

    async def register_instance(self, instance_id: int) -> bool:
        """Register a price worker instance if it doesn't exist"""
        try:
            async with self.pool.acquire() as conn:
                result = await conn.execute("""
                    INSERT INTO price_worker_instances(instance_id, status)
                    VALUES($1, 'idle')
                    ON CONFLICT (instance_id) 
                    DO UPDATE SET last_heartbeat = NOW(), status = 'idle'
                    RETURNING instance_id
                """, instance_id)
                
                if result == "INSERT 0 1":
                    rich_log.info(f"Registered new price worker instance {instance_id}")
                    return True
                else:
                    rich_log.info(f"Updated existing price worker instance {instance_id}")
                    return True
        except Exception as e:
            rich_log.error(f"Error registering instance {instance_id}: {e}")
            return False

    async def update_instance_heartbeat(self, instance_id: int, status: str = 'active') -> bool:
        """Update the heartbeat timestamp for an instance"""
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    UPDATE price_worker_instances 
                    SET last_heartbeat = NOW(), status = $2
                    WHERE instance_id = $1
                """, instance_id, status)
                return True
        except Exception as e:
            rich_log.error(f"Error updating heartbeat for instance {instance_id}: {e}")
            return False

    async def get_active_instances(self) -> List[Dict]:
        """Get a list of active price worker instances"""
        try:
            async with self.pool.acquire() as conn:
                active_cutoff = datetime.now() - timedelta(seconds=LOCK_TIMEOUT)
                rows = await conn.fetch("""
                    SELECT 
                        instance_id, 
                        last_heartbeat, 
                        status, 
                        assigned_swaps,
                        swaps_analyzed,
                        swaps_failed,
                        trades_matched,
                        started_at
                    FROM price_worker_instances
                    WHERE last_heartbeat > $1
                    ORDER BY instance_id
                """, active_cutoff)
                
                instances = []
                for row in rows:
                    instances.append({
                        "instance_id": row["instance_id"],
                        "last_heartbeat": row["last_heartbeat"],
                        "status": row["status"],
                        "assigned_swaps": row["assigned_swaps"],
                        "swaps_analyzed": row["swaps_analyzed"],
                        "swaps_failed": row["swaps_failed"],
                        "trades_matched": row["trades_matched"],
                        "started_at": row["started_at"]
                    })
                
                self.stats["instances_active"] = len(instances)
                self.stats["instances_idle"] = len([i for i in instances if i["status"] == "idle"])
                return instances
        except Exception as e:
            rich_log.error(f"Error getting active instances: {e}")
            return []

    async def assign_swaps_to_instance(self, instance_id: int, analysis_type: str = 'phase1', count: int = MAX_SWAPS_PER_INSTANCE) -> List[int]:
        """Assign swaps to a price worker instance"""
        assigned_swaps = []
        try:
            async with self.pool.acquire() as conn:
                # Start transaction
                async with conn.transaction():
                    if analysis_type == 'phase1':
                        # Get unanalyzed swaps not currently assigned
                        swaps = await conn.fetch("""
                            SELECT id FROM raw_swaps
                            WHERE tx_sig IS NOT NULL
                            AND price_in_sol IS NULL
                            AND (
                                (analysis_source IS NULL OR analysis_source = '')
                                OR (analysis_source LIKE 'failed: %%' AND last_attempt < NOW() - INTERVAL '4 hours')
                                OR (analysis_source = 'processing' AND last_attempt < NOW() - INTERVAL '10 minutes')
                            )
                            AND block_time < NOW() - INTERVAL '1 hour'
                            AND id NOT IN (
                                SELECT swap_id FROM price_swap_assignments
                            )
                            ORDER BY block_time DESC
                            LIMIT $1
                        """, count)
                    else:  # phase2 - matching
                        # Get wallet/token pairs ready for matching
                        swaps = await conn.fetch("""
                            SELECT DISTINCT wallet_pk, mint_out FROM raw_swaps
                            WHERE price_in_sol IS NOT NULL
                            AND swap_type IS NOT NULL
                            AND tx_sig IS NOT NULL
                            AND analysis_source = 'on_chain_direct'
                            AND (wallet_pk, mint_out) NOT IN (
                                SELECT DISTINCT 
                                    SUBSTRING(status FROM 'wallet:(.+?),token:') as wallet_pk,
                                    SUBSTRING(status FROM 'token:(.+)') as mint_out
                                FROM price_swap_assignments 
                                WHERE analysis_type = 'phase2'
                            )
                            LIMIT $1
                        """, count // 5)  # Fewer for phase 2 since they're more complex
                    
                    if not swaps:
                        rich_log.info(f"No unassigned swaps available for instance {instance_id} ({analysis_type})")
                        return []
                    
                    # Assign swaps to the instance
                    for swap in swaps:
                        if analysis_type == 'phase1':
                            swap_id = swap["id"]
                            await conn.execute("""
                                INSERT INTO price_swap_assignments(swap_id, instance_id, analysis_type)
                                VALUES($1, $2, $3)
                                ON CONFLICT (swap_id) 
                                DO UPDATE SET instance_id = $2, assigned_at = NOW(), status = 'assigned'
                            """, swap_id, instance_id, analysis_type)
                            assigned_swaps.append(swap_id)
                        else:  # phase2
                            # Use negative IDs to distinguish phase2 assignments
                            pseudo_id = hash((swap["wallet_pk"], swap["mint_out"])) % 1000000
                            await conn.execute("""
                                INSERT INTO price_swap_assignments(swap_id, instance_id, analysis_type, status)
                                VALUES($1, $2, $3, $4)
                                ON CONFLICT (swap_id) 
                                DO UPDATE SET instance_id = $2, assigned_at = NOW(), status = $4
                            """, pseudo_id, instance_id, analysis_type, f"wallet:{swap['wallet_pk']},token:{swap['mint_out']}")
                            assigned_swaps.append(pseudo_id)
                    
                    # Update instance assigned swap count
                    await conn.execute("""
                        UPDATE price_worker_instances 
                        SET assigned_swaps = assigned_swaps + $2, status = 'active'
                        WHERE instance_id = $1
                    """, instance_id, len(assigned_swaps))
                    
                    rich_log.info(f"Assigned {len(assigned_swaps)} {analysis_type} swaps to instance {instance_id}")
                    self.stats["swap_assignments"] += len(assigned_swaps)
                    
                    return assigned_swaps
        except Exception as e:
            rich_log.error(f"Error assigning swaps to instance {instance_id}: {e}")
            return []

    async def complete_swap(self, instance_id: int, swap_id: int, success: bool = True, trades_matched: int = 0) -> bool:
        """Mark a swap as completed and remove from assignments"""
        try:
            async with self.pool.acquire() as conn:
                # Start transaction
                async with conn.transaction():
                    # Remove from assignments
                    await conn.execute("""
                        DELETE FROM price_swap_assignments
                        WHERE swap_id = $1 AND instance_id = $2
                    """, swap_id, instance_id)
                    
                    # Update instance counts
                    if success:
                        await conn.execute("""
                            UPDATE price_worker_instances 
                            SET assigned_swaps = assigned_swaps - 1,
                                swaps_analyzed = swaps_analyzed + 1,
                                trades_matched = trades_matched + $3
                            WHERE instance_id = $1
                        """, instance_id, trades_matched)
                        self.stats["successful_analyses"] += 1
                        self.stats["total_swaps_analyzed"] += 1
                        self.stats["total_trades_matched"] += trades_matched
                    else:
                        await conn.execute("""
                            UPDATE price_worker_instances 
                            SET assigned_swaps = assigned_swaps - 1,
                                swaps_failed = swaps_failed + 1
                            WHERE instance_id = $1
                        """, instance_id)
                        self.stats["failed_analyses"] += 1
                    
                    status = "success" if success else "failed"
                    rich_log.info(f"Completed swap {swap_id} for instance {instance_id}: {status}")
                    
                    return True
        except Exception as e:
            rich_log.error(f"Error completing swap {swap_id} for instance {instance_id}: {e}")
            return False

    async def get_queue_stats(self) -> Dict:
        """Get statistics about the swap queues"""
        try:
            async with self.pool.acquire() as conn:
                # Phase 1 queue - unanalyzed swaps
                unanalyzed_count = await conn.fetchval("""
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
                matching_count = await conn.fetchval("""
                    SELECT COUNT(DISTINCT (wallet_pk, mint_out)) FROM raw_swaps
                    WHERE price_in_sol IS NOT NULL
                    AND swap_type IS NOT NULL
                    AND tx_sig IS NOT NULL
                    AND analysis_source = 'on_chain_direct'
                """)
                
                assigned_swaps = await conn.fetchval("SELECT COUNT(*) FROM price_swap_assignments")
                
                self.stats["unanalyzed_swap_queue"] = unanalyzed_count
                self.stats["matching_queue"] = matching_count
                
                return {
                    "unanalyzed_swaps": unanalyzed_count,
                    "matching_queue": matching_count,
                    "assigned_swaps": assigned_swaps
                }
        except Exception as e:
            rich_log.error(f"Error getting queue stats: {e}")
            return {
                "unanalyzed_swaps": 0,
                "matching_queue": 0,
                "assigned_swaps": 0
            }

    async def cleanup_stale_assignments(self) -> int:
        """Clean up stale assignments from inactive instances"""
        try:
            async with self.pool.acquire() as conn:
                # Get inactive instances
                stale_cutoff = datetime.now() - timedelta(seconds=LOCK_TIMEOUT)
                inactive_instances = await conn.fetch("""
                    SELECT instance_id FROM price_worker_instances
                    WHERE last_heartbeat < $1
                """, stale_cutoff)
                
                if not inactive_instances:
                    return 0
                
                instance_ids = [row["instance_id"] for row in inactive_instances]
                
                # Return swaps to queue from stale assignments
                async with conn.transaction():
                    # Delete stale swap assignments
                    result = await conn.execute("""
                        DELETE FROM price_swap_assignments
                        WHERE instance_id = ANY($1::integer[])
                    """, instance_ids)
                    
                    # Delete stale instances
                    await conn.execute("""
                        DELETE FROM price_worker_instances
                        WHERE instance_id = ANY($1::integer[])
                    """, instance_ids)
                    
                    swap_count = int(result.split()[-1]) if result.split() else 0
                    rich_log.info(f"Cleaned up {swap_count} swap assignments from {len(instance_ids)} stale instances")
                    
                    return swap_count
        except Exception as e:
            rich_log.error(f"Error cleaning up stale assignments: {e}")
            return 0

    def print_status(self):
        """Print the current status"""
        # Format times as readable
        last_updated = self.stats["last_updated"].strftime("%H:%M:%S")
        
        # Create a formatted status panel
        status_panel = Panel(
            f"[bold cyan]Queue Sizes:[/bold cyan]\n"
            f"  Unanalyzed Swaps: [yellow]{self.stats['unanalyzed_swap_queue']}[/yellow]\n"
            f"  Matching Queue: [yellow]{self.stats['matching_queue']}[/yellow]\n\n"
            f"[bold cyan]Price Worker Instances:[/bold cyan]\n"
            f"  Active: [green]{self.stats['instances_active']}[/green]\n"
            f"  Idle: [yellow]{self.stats['instances_idle']}[/yellow]\n\n"
            f"[bold cyan]Progress:[/bold cyan]\n"
            f"  Swaps Analyzed: [green]{self.stats['total_swaps_analyzed']}[/green]\n"
            f"  Trades Matched: [green]{self.stats['total_trades_matched']}[/green]\n"
            f"  Successful Analyses: [green]{self.stats['successful_analyses']}[/green]\n"
            f"  Failed Analyses: [red]{self.stats['failed_analyses']}[/red]\n"
            f"  Swap Assignments: [yellow]{self.stats['swap_assignments']}[/yellow]\n\n"
            f"[bold cyan]Last Updated:[/bold cyan] [dim]{last_updated}[/dim]",
            title="[bold white]Price Worker Coordinator Status[/bold white]",
            border_style="cyan",
            expand=False
        )
        
        # Print the panel
        console.print(status_panel)

    async def print_instance_table(self):
        """Print a table of active instances"""
        try:
            instances = await self.get_active_instances()
            
            if not instances:
                console.print("[yellow]No active price worker instances found[/yellow]")
                return
            
            # Create a table
            table = Table(title="Active Price Worker Instances", box=ROUNDED, border_style="blue")
            table.add_column("ID", style="cyan")
            table.add_column("Status", style="yellow")
            table.add_column("Assigned", style="blue")
            table.add_column("Analyzed", style="green")
            table.add_column("Failed", style="red")
            table.add_column("Matched", style="green")
            table.add_column("Uptime", style="blue")
            table.add_column("Last Heartbeat", style="dim")
            
            # Add rows
            now = datetime.now()
            for instance in instances:
                # Calculate uptime
                uptime_seconds = int((now - instance["started_at"]).total_seconds())
                hours, remainder = divmod(uptime_seconds, 3600)
                minutes, seconds = divmod(remainder, 60)
                uptime = f"{hours}h {minutes}m {seconds}s"
                
                # Format last heartbeat
                last_heartbeat = instance["last_heartbeat"].strftime("%H:%M:%S")
                
                table.add_row(
                    str(instance["instance_id"]),
                    f"[green]{instance['status']}[/green]" if instance["status"] == "active" else f"[yellow]{instance['status']}[/yellow]",
                    str(instance["assigned_swaps"]),
                    str(instance["swaps_analyzed"]),
                    str(instance["swaps_failed"]),
                    str(instance["trades_matched"]),
                    uptime,
                    last_heartbeat
                )
            
            console.print(table)
            
        except Exception as e:
            rich_log.error(f"Error printing instance table: {e}")

    async def run(self):
        """Main coordinator loop"""
        rich_log.info("🚀 Starting Price Worker Coordinator")
        
        try:
            await self.initialize_db()
            
            # Start coordination tasks
            tasks = [
                asyncio.create_task(self.swap_coordinator()),
                asyncio.create_task(self.stats_updater()),
                asyncio.create_task(self.cleanup_coordinator())
            ]
            
            await asyncio.gather(*tasks)
            
        except Exception as e:
            rich_log.error(f"Error in coordinator main loop: {e}")
        finally:
            self.running = False
            if self.pool:
                await self.pool.close()

    async def swap_coordinator(self):
        """Coordinate swap assignments to instances"""
        rich_log.info("Starting swap coordinator")
        
        while self.running:
            try:
                instances = await self.get_active_instances()
                
                for instance in instances:
                    instance_id = instance["instance_id"]
                    assigned_count = instance["assigned_swaps"]
                    
                    # Assign more swaps if instance has capacity
                    if assigned_count < MAX_SWAPS_PER_INSTANCE // 2:
                        needed = MAX_SWAPS_PER_INSTANCE - assigned_count
                        
                        # Try phase 1 first (unanalyzed swaps)
                        assigned = await self.assign_swaps_to_instance(instance_id, 'phase1', needed)
                        
                        # If no phase 1 work, try phase 2 (matching)
                        if not assigned:
                            assigned = await self.assign_swaps_to_instance(instance_id, 'phase2', needed // 5)
                
                await asyncio.sleep(SWAP_CHECK_INTERVAL)
                
            except Exception as e:
                rich_log.error(f"Error in swap coordinator: {e}")
                await asyncio.sleep(10)

    async def stats_updater(self):
        """Update and display statistics"""
        while self.running:
            try:
                await self.get_queue_stats()
                self.stats["last_updated"] = datetime.now()
                
                # Print status every few cycles
                if int(time.time()) % (STATS_INTERVAL * 3) == 0:
                    self.print_status()
                    await self.print_instance_table()
                
                await asyncio.sleep(STATS_INTERVAL)
                
            except Exception as e:
                rich_log.error(f"Error in stats updater: {e}")
                await asyncio.sleep(10)

    async def cleanup_coordinator(self):
        """Clean up stale assignments periodically"""
        while self.running:
            try:
                await asyncio.sleep(LOCK_TIMEOUT)
                await self.cleanup_stale_assignments()
                
            except Exception as e:
                rich_log.error(f"Error in cleanup coordinator: {e}")
                await asyncio.sleep(30)

async def main():
    coordinator = PriceWorkerCoordinator()
    try:
        await coordinator.run()
    except KeyboardInterrupt:
        rich_log.info("Price coordinator stopped by user")
    except Exception as e:
        rich_log.error(f"Fatal error in price coordinator: {e}")
    finally:
        coordinator.running = False

if __name__ == "__main__":
    asyncio.run(main()) 