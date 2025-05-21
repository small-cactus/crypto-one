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
logger = logging.getLogger("crawl_coordinator")

# Create a rich logger
rich_log = RichLogger("coordinator")

# Environment variables
DB_URL = os.getenv("DB_URL")
if not DB_URL:
    rich_log.critical("DB_URL not set. Coordinator cannot start.")
    sys.exit(1)

# Constants
WALLET_CHECK_INTERVAL = 5  # seconds between checks for wallet queue status
TOKEN_CHECK_INTERVAL = 15  # seconds between checks for token queue status
LOCK_TIMEOUT = 30          # seconds after which a lock is considered stale
STATS_INTERVAL = 15        # seconds between stats updates
MAX_WALLETS_PER_INSTANCE = 30  # maximum wallets to assign to each instance
MAX_TOKENS_PER_INSTANCE = 10   # maximum tokens to assign to each instance
MIN_BATCH_SIZE = 5        # minimum batch size for chunk assignments

class CrawlerCoordinator:
    def __init__(self):
        self.pool = None
        self.crawler_instances: Dict[int, Dict] = {}  # Map of instance_id to instance info
        self.active_wallets: Set[str] = set()  # Currently assigned wallets
        self.active_tokens: Set[str] = set()   # Currently assigned tokens
        self.stats = {
            "wallet_queue_size": 0,
            "token_queue_size": 0,
            "total_wallets_crawled": 0,
            "total_tokens_processed": 0,
            "instances_active": 0,
            "instances_idle": 0,
            "total_swaps_found": 0,
            "wallet_assignments": 0,
            "token_assignments": 0,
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
        """Create tables needed for crawler coordination"""
        rich_log.info("Creating coordination tables if they don't exist")
        async with self.pool.acquire() as conn:
            # Table to track crawler instances
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS crawler_instances (
                    instance_id INTEGER PRIMARY KEY,
                    last_heartbeat TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    status TEXT NOT NULL DEFAULT 'idle',
                    assigned_wallets INTEGER NOT NULL DEFAULT 0,
                    assigned_tokens INTEGER NOT NULL DEFAULT 0,
                    swaps_found INTEGER NOT NULL DEFAULT 0,
                    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            
            # Table to track wallet assignments
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS wallet_assignments (
                    wallet_pk TEXT PRIMARY KEY,
                    instance_id INTEGER NOT NULL REFERENCES crawler_instances(instance_id),
                    assigned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    status TEXT NOT NULL DEFAULT 'assigned'
                )
            """)
            
            # Table to track token assignments
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS token_assignments (
                    mint TEXT PRIMARY KEY,
                    instance_id INTEGER NOT NULL REFERENCES crawler_instances(instance_id),
                    assigned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    status TEXT NOT NULL DEFAULT 'assigned'
                )
            """)
            
            # Create indexes for performance
            await conn.execute("CREATE INDEX IF NOT EXISTS wallet_assignments_instance_id_idx ON wallet_assignments(instance_id)")
            await conn.execute("CREATE INDEX IF NOT EXISTS token_assignments_instance_id_idx ON token_assignments(instance_id)")
            
            rich_log.info("Coordination tables created or verified")

    async def register_instance(self, instance_id: int) -> bool:
        """Register a crawler instance if it doesn't exist"""
        try:
            async with self.pool.acquire() as conn:
                result = await conn.execute("""
                    INSERT INTO crawler_instances(instance_id, status)
                    VALUES($1, 'idle')
                    ON CONFLICT (instance_id) 
                    DO UPDATE SET last_heartbeat = NOW(), status = 'idle'
                    RETURNING instance_id
                """, instance_id)
                
                if result == "INSERT 0 1":
                    rich_log.info(f"Registered new crawler instance {instance_id}")
                    return True
                else:
                    rich_log.info(f"Updated existing crawler instance {instance_id}")
                    return True
        except Exception as e:
            rich_log.error(f"Error registering instance {instance_id}: {e}")
            return False

    async def update_instance_heartbeat(self, instance_id: int, status: str = 'active') -> bool:
        """Update the heartbeat timestamp for an instance"""
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    UPDATE crawler_instances 
                    SET last_heartbeat = NOW(), status = $2
                    WHERE instance_id = $1
                """, instance_id, status)
                return True
        except Exception as e:
            rich_log.error(f"Error updating heartbeat for instance {instance_id}: {e}")
            return False

    async def get_active_instances(self) -> List[Dict]:
        """Get a list of active crawler instances"""
        try:
            async with self.pool.acquire() as conn:
                active_cutoff = datetime.now() - timedelta(seconds=LOCK_TIMEOUT)
                rows = await conn.fetch("""
                    SELECT 
                        instance_id, 
                        last_heartbeat, 
                        status, 
                        assigned_wallets, 
                        assigned_tokens,
                        swaps_found,
                        started_at
                    FROM crawler_instances
                    WHERE last_heartbeat > $1
                    ORDER BY instance_id
                """, active_cutoff)
                
                instances = []
                for row in rows:
                    instances.append({
                        "instance_id": row["instance_id"],
                        "last_heartbeat": row["last_heartbeat"],
                        "status": row["status"],
                        "assigned_wallets": row["assigned_wallets"],
                        "assigned_tokens": row["assigned_tokens"],
                        "swaps_found": row["swaps_found"],
                        "started_at": row["started_at"]
                    })
                
                self.stats["instances_active"] = len(instances)
                self.stats["instances_idle"] = len([i for i in instances if i["status"] == "idle"])
                return instances
        except Exception as e:
            rich_log.error(f"Error getting active instances: {e}")
            return []

    async def assign_wallets_to_instance(self, instance_id: int, count: int = MAX_WALLETS_PER_INSTANCE) -> List[str]:
        """Assign wallets to a crawler instance"""
        assigned_wallets = []
        try:
            async with self.pool.acquire() as conn:
                # Start transaction
                async with conn.transaction():
                    # Get wallets not currently assigned
                    wallets = await conn.fetch("""
                        SELECT wallet_pk FROM wallet_queue
                        WHERE wallet_pk NOT IN (
                            SELECT wallet_pk FROM wallet_assignments
                        )
                        ORDER BY wallet_pk
                        LIMIT $1
                    """, count)
                    
                    if not wallets:
                        rich_log.info(f"No unassigned wallets available for instance {instance_id}")
                        return []
                    
                    # Assign wallets to the instance
                    for wallet in wallets:
                        wallet_pk = wallet["wallet_pk"]
                        await conn.execute("""
                            INSERT INTO wallet_assignments(wallet_pk, instance_id)
                            VALUES($1, $2)
                            ON CONFLICT (wallet_pk) 
                            DO UPDATE SET instance_id = $2, assigned_at = NOW(), status = 'assigned'
                        """, wallet_pk, instance_id)
                        assigned_wallets.append(wallet_pk)
                    
                    # Update instance assigned wallet count
                    await conn.execute("""
                        UPDATE crawler_instances 
                        SET assigned_wallets = assigned_wallets + $2, status = 'active'
                        WHERE instance_id = $1
                    """, instance_id, len(assigned_wallets))
                    
                    rich_log.info(f"Assigned {len(assigned_wallets)} wallets to instance {instance_id}")
                    self.stats["wallet_assignments"] += len(assigned_wallets)
                    
                    return assigned_wallets
        except Exception as e:
            rich_log.error(f"Error assigning wallets to instance {instance_id}: {e}")
            return []

    async def assign_tokens_to_instance(self, instance_id: int, count: int = MAX_TOKENS_PER_INSTANCE) -> List[str]:
        """Assign tokens to a crawler instance"""
        assigned_tokens = []
        try:
            async with self.pool.acquire() as conn:
                # Start transaction
                async with conn.transaction():
                    # Get tokens not currently assigned
                    tokens = await conn.fetch("""
                        SELECT mint FROM token_queue
                        WHERE mint NOT IN (
                            SELECT mint FROM token_assignments
                        )
                        ORDER BY mint
                        LIMIT $1
                    """, count)
                    
                    if not tokens:
                        rich_log.info(f"No unassigned tokens available for instance {instance_id}")
                        return []
                    
                    # Assign tokens to the instance
                    for token in tokens:
                        mint = token["mint"]
                        await conn.execute("""
                            INSERT INTO token_assignments(mint, instance_id)
                            VALUES($1, $2)
                            ON CONFLICT (mint) 
                            DO UPDATE SET instance_id = $2, assigned_at = NOW(), status = 'assigned'
                        """, mint, instance_id)
                        assigned_tokens.append(mint)
                    
                    # Update instance assigned token count
                    await conn.execute("""
                        UPDATE crawler_instances 
                        SET assigned_tokens = assigned_tokens + $2, status = 'active'
                        WHERE instance_id = $1
                    """, instance_id, len(assigned_tokens))
                    
                    rich_log.info(f"Assigned {len(assigned_tokens)} tokens to instance {instance_id}")
                    self.stats["token_assignments"] += len(assigned_tokens)
                    
                    return assigned_tokens
        except Exception as e:
            rich_log.error(f"Error assigning tokens to instance {instance_id}: {e}")
            return []

    async def complete_wallet(self, instance_id: int, wallet_pk: str, swaps_found: int = 0) -> bool:
        """Mark a wallet as completed and remove from assignments"""
        try:
            async with self.pool.acquire() as conn:
                # Start transaction
                async with conn.transaction():
                    # Remove from assignments
                    await conn.execute("""
                        DELETE FROM wallet_assignments
                        WHERE wallet_pk = $1 AND instance_id = $2
                    """, wallet_pk, instance_id)
                    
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
                    """, instance_id, swaps_found)
                    
                    rich_log.info(f"Completed wallet {wallet_pk} for instance {instance_id} with {swaps_found} swaps")
                    self.stats["total_wallets_crawled"] += 1
                    self.stats["total_swaps_found"] += swaps_found
                    
                    return True
        except Exception as e:
            rich_log.error(f"Error completing wallet {wallet_pk} for instance {instance_id}: {e}")
            return False

    async def complete_token(self, instance_id: int, mint: str, wallets_found: int = 0) -> bool:
        """Mark a token as completed and remove from assignments"""
        try:
            async with self.pool.acquire() as conn:
                # Start transaction
                async with conn.transaction():
                    # Remove from assignments
                    await conn.execute("""
                        DELETE FROM token_assignments
                        WHERE mint = $1 AND instance_id = $2
                    """, mint, instance_id)
                    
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
                    """, instance_id)
                    
                    rich_log.info(f"Completed token {mint} for instance {instance_id} with {wallets_found} wallets")
                    self.stats["total_tokens_processed"] += 1
                    
                    return True
        except Exception as e:
            rich_log.error(f"Error completing token {mint} for instance {instance_id}: {e}")
            return False

    async def get_queue_stats(self) -> Dict:
        """Get statistics about the queues"""
        try:
            async with self.pool.acquire() as conn:
                wallet_count = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
                token_count = await conn.fetchval("SELECT COUNT(*) FROM token_queue")
                assigned_wallets = await conn.fetchval("SELECT COUNT(*) FROM wallet_assignments")
                assigned_tokens = await conn.fetchval("SELECT COUNT(*) FROM token_assignments")
                
                self.stats["wallet_queue_size"] = wallet_count
                self.stats["token_queue_size"] = token_count
                
                return {
                    "wallet_queue": wallet_count,
                    "token_queue": token_count,
                    "assigned_wallets": assigned_wallets,
                    "assigned_tokens": assigned_tokens
                }
        except Exception as e:
            rich_log.error(f"Error getting queue stats: {e}")
            return {
                "wallet_queue": 0,
                "token_queue": 0,
                "assigned_wallets": 0,
                "assigned_tokens": 0
            }

    async def cleanup_stale_assignments(self) -> Tuple[int, int]:
        """Clean up stale assignments from inactive instances"""
        try:
            async with self.pool.acquire() as conn:
                # Get inactive instances
                stale_cutoff = datetime.now() - timedelta(seconds=LOCK_TIMEOUT)
                inactive_instances = await conn.fetch("""
                    SELECT instance_id FROM crawler_instances
                    WHERE last_heartbeat < $1
                """, stale_cutoff)
                
                if not inactive_instances:
                    return 0, 0
                
                instance_ids = [row["instance_id"] for row in inactive_instances]
                
                # Return wallets to queue from stale assignments
                async with conn.transaction():
                    # Get stale wallet assignments
                    stale_wallets = await conn.fetch("""
                        SELECT wallet_pk FROM wallet_assignments
                        WHERE instance_id = ANY($1::integer[])
                    """, instance_ids)
                    
                    # Delete stale wallet assignments
                    wallet_count = 0
                    if stale_wallets:
                        wallet_count = len(stale_wallets)
                        await conn.execute("""
                            DELETE FROM wallet_assignments
                            WHERE instance_id = ANY($1::integer[])
                        """, instance_ids)
                    
                    # Get stale token assignments
                    stale_tokens = await conn.fetch("""
                        SELECT mint FROM token_assignments
                        WHERE instance_id = ANY($1::integer[])
                    """, instance_ids)
                    
                    # Delete stale token assignments
                    token_count = 0
                    if stale_tokens:
                        token_count = len(stale_tokens)
                        await conn.execute("""
                            DELETE FROM token_assignments
                            WHERE instance_id = ANY($1::integer[])
                        """, instance_ids)
                    
                    # Delete stale instances
                    await conn.execute("""
                        DELETE FROM crawler_instances
                        WHERE instance_id = ANY($1::integer[])
                    """, instance_ids)
                    
                    rich_log.info(f"Cleaned up {wallet_count} wallet assignments and {token_count} token assignments from {len(instance_ids)} stale instances")
                    
                    return wallet_count, token_count
        except Exception as e:
            rich_log.error(f"Error cleaning up stale assignments: {e}")
            return 0, 0

    def print_status(self):
        """Print the current status"""
        # Format times as readable
        last_updated = self.stats["last_updated"].strftime("%H:%M:%S")
        
        # Create a formatted status panel
        status_panel = Panel(
            f"[bold cyan]Queue Sizes:[/bold cyan]\n"
            f"  Wallet Queue: [yellow]{self.stats['wallet_queue_size']}[/yellow]\n"
            f"  Token Queue: [yellow]{self.stats['token_queue_size']}[/yellow]\n\n"
            f"[bold cyan]Crawler Instances:[/bold cyan]\n"
            f"  Active: [green]{self.stats['instances_active']}[/green]\n"
            f"  Idle: [yellow]{self.stats['instances_idle']}[/yellow]\n\n"
            f"[bold cyan]Progress:[/bold cyan]\n"
            f"  Wallets Crawled: [green]{self.stats['total_wallets_crawled']}[/green]\n"
            f"  Tokens Processed: [green]{self.stats['total_tokens_processed']}[/green]\n"
            f"  Swaps Found: [green]{self.stats['total_swaps_found']}[/green]\n"
            f"  Wallet Assignments: [yellow]{self.stats['wallet_assignments']}[/yellow]\n"
            f"  Token Assignments: [yellow]{self.stats['token_assignments']}[/yellow]\n\n"
            f"[bold cyan]Last Updated:[/bold cyan] [dim]{last_updated}[/dim]",
            title="[bold white]Crawler Coordinator Status[/bold white]",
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
                console.print("[yellow]No active crawler instances found[/yellow]")
                return
            
            # Create a table
            table = Table(title="Active Crawler Instances", box=ROUNDED, border_style="blue")
            table.add_column("ID", style="cyan")
            table.add_column("Status", style="yellow")
            table.add_column("Wallets", style="green")
            table.add_column("Tokens", style="green")
            table.add_column("Swaps Found", style="green")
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
                
                # Determine status style
                status_style = "green" if instance["status"] == "active" else "yellow"
                
                table.add_row(
                    str(instance["instance_id"]),
                    f"[{status_style}]{instance['status']}[/{status_style}]",
                    str(instance["assigned_wallets"]),
                    str(instance["assigned_tokens"]),
                    str(instance["swaps_found"]),
                    uptime,
                    last_heartbeat
                )
            
            console.print(table)
        except Exception as e:
            rich_log.error(f"Error printing instance table: {e}")

    async def run(self):
        """Main coordination loop"""
        await self.initialize_db()
        
        rich_log.info("Starting coordinator main loop")
        console.print(Panel(
            "[bold cyan]Crypto Crawler Coordinator[/bold cyan]\n\n"
            "Coordinates work distribution between multiple crawler instances.\n"
            "• Assigns wallets and tokens to crawler instances\n"
            "• Monitors crawler instance health\n"
            "• Cleans up stale assignments\n"
            "• Provides centralized progress tracking",
            title="[bold white]Crawler Coordinator Started[/bold white]",
            border_style="green",
            expand=False
        ))
        
        # Initialize background tasks
        tasks = []
        tasks.append(asyncio.create_task(self.wallet_coordinator()))
        tasks.append(asyncio.create_task(self.token_coordinator()))
        tasks.append(asyncio.create_task(self.stats_updater()))
        tasks.append(asyncio.create_task(self.cleanup_coordinator()))
        
        try:
            while self.running:
                self.print_status()
                await self.print_instance_table()
                await asyncio.sleep(10)
        except asyncio.CancelledError:
            rich_log.info("Coordinator received cancellation request")
            self.running = False
            for task in tasks:
                task.cancel()
        except KeyboardInterrupt:
            rich_log.info("Coordinator interrupted by keyboard")
            self.running = False
            for task in tasks:
                task.cancel()
        except Exception as e:
            rich_log.error(f"Error in coordinator main loop: {e}")
        finally:
            # Wait for tasks to complete
            for task in tasks:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            
            # Close the pool
            if self.pool:
                await self.pool.close()
            
            rich_log.info("Coordinator shutdown complete")

    async def wallet_coordinator(self):
        """Coordinate wallet assignments"""
        try:
            while self.running:
                # Get active instances
                instances = await self.get_active_instances()
                
                if instances:
                    # For each instance that's below the max assignments
                    for instance in instances:
                        if instance["assigned_wallets"] < MAX_WALLETS_PER_INSTANCE:
                            # Calculate how many to assign
                            to_assign = MAX_WALLETS_PER_INSTANCE - instance["assigned_wallets"]
                            # Don't assign fewer than the minimum batch size unless queue is nearly empty
                            if to_assign < MIN_BATCH_SIZE:
                                if self.stats["wallet_queue_size"] > MIN_BATCH_SIZE * 2:
                                    to_assign = MIN_BATCH_SIZE
                            
                            # Assign wallets
                            if to_assign > 0:
                                await self.assign_wallets_to_instance(instance["instance_id"], to_assign)
                
                # Wait before next check
                await asyncio.sleep(WALLET_CHECK_INTERVAL)
        except asyncio.CancelledError:
            rich_log.info("Wallet coordinator task cancelled")
        except Exception as e:
            rich_log.error(f"Error in wallet coordinator: {e}")

    async def token_coordinator(self):
        """Coordinate token assignments"""
        try:
            while self.running:
                # Get active instances
                instances = await self.get_active_instances()
                
                if instances:
                    # For each instance that's below the max assignments
                    for instance in instances:
                        if instance["assigned_tokens"] < MAX_TOKENS_PER_INSTANCE:
                            # Calculate how many to assign
                            to_assign = MAX_TOKENS_PER_INSTANCE - instance["assigned_tokens"]
                            # Don't assign fewer than minimum unless queue is nearly empty
                            if to_assign < MIN_BATCH_SIZE and self.stats["token_queue_size"] > MIN_BATCH_SIZE:
                                to_assign = MIN_BATCH_SIZE
                            
                            # Assign tokens
                            if to_assign > 0:
                                await self.assign_tokens_to_instance(instance["instance_id"], to_assign)
                
                # Wait before next check
                await asyncio.sleep(TOKEN_CHECK_INTERVAL)
        except asyncio.CancelledError:
            rich_log.info("Token coordinator task cancelled")
        except Exception as e:
            rich_log.error(f"Error in token coordinator: {e}")

    async def stats_updater(self):
        """Update statistics periodically"""
        try:
            while self.running:
                # Update queue stats
                await self.get_queue_stats()
                
                # Update last updated timestamp
                self.stats["last_updated"] = datetime.now()
                
                # Wait before next update
                await asyncio.sleep(STATS_INTERVAL)
        except asyncio.CancelledError:
            rich_log.info("Stats updater task cancelled")
        except Exception as e:
            rich_log.error(f"Error in stats updater: {e}")

    async def cleanup_coordinator(self):
        """Clean up stale assignments periodically"""
        try:
            while self.running:
                # Clean up stale assignments
                wallets_cleaned, tokens_cleaned = await self.cleanup_stale_assignments()
                
                if wallets_cleaned > 0 or tokens_cleaned > 0:
                    rich_log.info(f"Cleaned up {wallets_cleaned} wallet assignments and {tokens_cleaned} token assignments")
                
                # Wait before next cleanup
                await asyncio.sleep(LOCK_TIMEOUT)
        except asyncio.CancelledError:
            rich_log.info("Cleanup coordinator task cancelled")
        except Exception as e:
            rich_log.error(f"Error in cleanup coordinator: {e}")

async def main():
    """Main function"""
    coordinator = CrawlerCoordinator()
    try:
        await coordinator.run()
    except KeyboardInterrupt:
        rich_log.info("Coordinator interrupted by keyboard")
    except Exception as e:
        rich_log.error(f"Error in coordinator main: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("[bold red]Coordinator interrupted by keyboard[/bold red]")
    except Exception as e:
        console.print(f"[bold red]Unhandled error:[/bold red] {e}") 