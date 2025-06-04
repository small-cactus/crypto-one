#!/usr/bin/env python3
"""
Helius Stream Collector with DexScreener Integration - SPEED OPTIMIZED
Collects swaps in real-time and ensures point-in-time metrics are captured
"""
import os
import json
import asyncio
import websockets
import asyncpg
from datetime import datetime
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool, init_db
from utils.rate_limiter import RateLimiter
from typing import Optional, Tuple, Dict, Set
import httpx
from dotenv import load_dotenv
import time
import logging
# Import fast metrics updater
from enrichers.fast_metrics_updater import add_swap_to_ring, bootstrap_mint
# Import DexScreener real-time fetcher
from enrichers.dexscreener_realtime_fetcher import queue_swap as queue_dexscreener_swap

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HELIUS_KEY = os.getenv("HELIUS_API_KEY")
URL = f"wss://rpc.helius.xyz/?api-key={HELIUS_KEY}"
JUPITER_PROGRAM = "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"

# Token processing - NO RATE LIMITS FOR DEXSCREENER!
TOKEN_COOLDOWN_SECONDS = 2  # Reduced cooldown for faster processing

# Track token processing times
token_last_processed: Dict[str, float] = {}
token_processing_lock = asyncio.Lock()

INSERT_SQL = """
INSERT INTO raw_swaps(sig, block_time, slot, wallet, program,
                      token_mint, token_delta, sol_delta,
                      price_in_sol, side)
VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
ON CONFLICT DO NOTHING;
"""

# Known token mints
SOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"

# Track new mints for bootstrap
new_mints: Set[str] = set()
on_demand_queue: asyncio.Queue[str] = asyncio.Queue()

# Stats tracking
_stats = {
    'swaps_received': 0,
    'swaps_processed': 0,
    'swaps_filtered_duplicates': 0,
    'swaps_queued_dexscreener': 0,
    'swaps_dropped_dexscreener': 0
}

# Global HTTP client for connection pooling and keep-alive
_http_client: Optional[httpx.AsyncClient] = None

async def get_http_client() -> httpx.AsyncClient:
    """Get or create a global HTTP client with optimized settings"""
    global _http_client
    if _http_client is None:
        # Optimized HTTP client settings for maximum throughput
        limits = httpx.Limits(
            max_keepalive_connections=50,  # Keep many connections alive
            max_connections=100,           # Allow many concurrent connections
            keepalive_expiry=30.0         # Keep connections alive longer
        )
        timeout = httpx.Timeout(
            connect=5.0,    # Fast connection timeout
            read=8.0,       # Reduced read timeout for speed
            write=5.0,      # Fast write timeout
            pool=2.0        # Fast pool timeout
        )
        # Try to use HTTP/2 if available, fallback to HTTP/1.1
        try:
            _http_client = httpx.AsyncClient(
                limits=limits,
                timeout=timeout,
                http2=True,     # Use HTTP/2 for better performance
                follow_redirects=True
            )
        except Exception:
            # Fallback to HTTP/1.1 if h2 package not available
            _http_client = httpx.AsyncClient(
                limits=limits,
                timeout=timeout,
                http2=False,    # Fallback to HTTP/1.1
                follow_redirects=True
            )
    return _http_client


async def get_transaction_details(signature: str, api_key: str, limiter: RateLimiter) -> Optional[dict]:
    """Fetch enhanced transaction details from Helius API with rate limiting - SPEED OPTIMIZED"""
    await limiter.wait()
    
    try:
        client = await get_http_client()
        response = await client.post(
            "https://api.helius.xyz/v0/transactions",
            params={"api-key": api_key},
            json={"transactions": [signature]},
            timeout=8.0  # Reduced timeout for speed
        )
        
        if response.status_code == 200:
            data = response.json()
            return data[0] if data else None
        elif response.status_code == 429:
            logger.warning(f"Rate limited for {signature[:16]}...")
            # Shorter back off for speed
            await asyncio.sleep(2)
        elif response.status_code == 400:
            logger.debug(f"Invalid signature: {signature[:16]}...")
        else:
            logger.warning(f"API returned {response.status_code} for {signature[:16]}...")
            
    except Exception as e:
        logger.error(f"Error fetching transaction {signature[:16]}...: {e}")
    
    return None


def parse_swap_from_transaction(tx_data: dict) -> Optional[Tuple]:
    """Parse swap details from Helius enhanced transaction data"""
    try:
        # Check if it's a swap transaction
        if tx_data.get("type") != "SWAP":
            return None
            
        # Extract basic info
        sig = tx_data.get("signature")
        slot = tx_data.get("slot")
        timestamp = tx_data.get("timestamp")
        wallet = tx_data.get("feePayer")
        
        if not all([sig, timestamp, wallet]):
            return None
            
        block_time = datetime.utcfromtimestamp(timestamp)
        
        # Look for token transfers
        token_transfers = tx_data.get("tokenTransfers", [])
        native_transfers = tx_data.get("nativeTransfers", [])
        
        if not token_transfers:
            return None
        
        # Find transfers involving the fee payer (main wallet)
        user_sends = []
        user_receives = []
        
        for transfer in token_transfers:
            if transfer.get("fromUserAccount") == wallet:
                user_sends.append(transfer)
            elif transfer.get("toUserAccount") == wallet:
                user_receives.append(transfer)
        
        # Calculate SOL delta for the wallet
        sol_delta = 0.0
        for transfer in native_transfers:
            if transfer.get("fromUserAccount") == wallet:
                sol_delta -= transfer.get("amount", 0) / 1e9
            elif transfer.get("toUserAccount") == wallet:
                sol_delta += transfer.get("amount", 0) / 1e9
        
        # We need at least one send and one receive
        if not (user_sends and user_receives):
            return None
            
        # Determine the main swap direction
        # Look for non-SOL tokens
        token_sent = None
        token_received = None
        
        for send in user_sends:
            if send.get("mint") != SOL_MINT and send.get("mint") not in [USDC_MINT, USDT_MINT]:
                token_sent = send
                break
                
        for receive in user_receives:
            if receive.get("mint") != SOL_MINT and receive.get("mint") not in [USDC_MINT, USDT_MINT]:
                token_received = receive
                break
        
        # Determine side and token details
        if token_sent and not token_received:
            # Selling token for SOL/stablecoin
            side = "sell"
            token_mint = token_sent.get("mint")
            token_delta = float(token_sent.get("tokenAmount", 0))
        elif token_received and not token_sent:
            # Buying token with SOL/stablecoin
            side = "buy"
            token_mint = token_received.get("mint")
            token_delta = float(token_received.get("tokenAmount", 0))
        elif token_sent and token_received:
            # Token-to-token swap, use the non-stablecoin one
            if token_sent.get("mint") in [USDC_MINT, USDT_MINT]:
                side = "buy"
                token_mint = token_received.get("mint")
                token_delta = float(token_received.get("tokenAmount", 0))
            else:
                side = "sell"
                token_mint = token_sent.get("mint")
                token_delta = float(token_sent.get("tokenAmount", 0))
        else:
            return None
        
        # Calculate price in SOL
        if token_delta > 0 and sol_delta != 0:
            price_in_sol = abs(sol_delta) / token_delta
        else:
            # Try to estimate from SOL transfers in the transaction
            sol_amount = 0.0
            for receive in user_receives:
                if receive.get("mint") == SOL_MINT:
                    sol_amount += float(receive.get("tokenAmount", 0))
            for send in user_sends:
                if send.get("mint") == SOL_MINT:
                    sol_amount -= float(send.get("tokenAmount", 0))
                    
            if sol_amount != 0 and token_delta > 0:
                price_in_sol = abs(sol_amount) / token_delta
            else:
                # Rough estimate if no direct SOL involved
                price_in_sol = 0.0001  # Default small value
        
        # Get the source/program
        source = tx_data.get("source", "UNKNOWN")
        
        return (
            sig,
            block_time,
            slot or 0,
            wallet,
            source,
            token_mint,
            token_delta,
            sol_delta,
            price_in_sol,
            side,
            timestamp,  # Add timestamp for fast metrics
        )
            
    except Exception as e:
        logger.error(f"Error parsing transaction: {e}")
        import traceback
        traceback.print_exc()
    
    return None


async def process_swap_batch(signatures: list, pool: asyncpg.Pool, api_key: str, limiter: RateLimiter):
    """Process a batch of swap signatures - SPEED OPTIMIZED"""
    
    # Pre-filter signatures that already exist in database to avoid duplicate API calls
    async with pool.acquire() as conn:
        existing_sigs = await conn.fetch(
            "SELECT sig FROM raw_swaps WHERE sig = ANY($1)",
            signatures
        )
        existing_sig_set = {row['sig'] for row in existing_sigs}
        
    # Filter out signatures that already exist
    new_signatures = [sig for sig in signatures if sig not in existing_sig_set]
    
    if not new_signatures:
        logger.debug(f"All {len(signatures)} signatures already processed, skipping batch")
        return
        
    if len(existing_sig_set) > 0:
        _stats['swaps_filtered_duplicates'] += len(existing_sig_set)
        logger.info(f"Filtered out {len(existing_sig_set)} existing signatures, processing {len(new_signatures)} new ones")
    
    batch_data = []

    # Fetch transaction details concurrently with higher concurrency - only for new signatures
    transaction_detail_tasks = [get_transaction_details(sig, api_key, limiter) for sig in new_signatures]
    all_tx_data = await asyncio.gather(*transaction_detail_tasks, return_exceptions=True)

    for tx_data in all_tx_data:
        if tx_data and not isinstance(tx_data, Exception):
            swap_details = parse_swap_from_transaction(tx_data)
            if swap_details:
                batch_data.append(swap_details)
    
    if batch_data:
        batch_data_tuples = [tuple(swap[:10]) for swap in batch_data]
        
        async with pool.acquire() as conn:
            try:
                # Perform batch insert with optimized timeout
                await conn.copy_records_to_table(
                    'raw_swaps',
                    records=batch_data_tuples,
                    columns=[
                        'sig', 'block_time', 'slot', 'wallet', 'program',
                        'token_mint', 'token_delta', 'sol_delta', 'price_in_sol', 'side'
                    ],
                    timeout=30  # Reduced timeout for speed
                )
                logger.info(f"Successfully inserted {len(batch_data_tuples)} swaps.")
                _stats['swaps_processed'] += len(batch_data_tuples)

                # After successful insert, queue for DexScreener and update fast metrics
                for swap in batch_data:
                    token_mint = swap[5]  # token_mint
                    timestamp = swap[10]  # timestamp
                    side = swap[9]  # side
                    price_in_sol = swap[8]  # price_in_sol
                    sol_delta = swap[7]  # sol_delta
                    block_time = swap[1]  # block_time
                    
                    # Queue for DexScreener real-time metrics (CRITICAL FOR TRAINING DATA!)
                    if await queue_dexscreener_swap(token_mint, block_time, side):
                        _stats['swaps_queued_dexscreener'] += 1
                    else:
                        _stats['swaps_dropped_dexscreener'] += 1
                        if _stats['swaps_dropped_dexscreener'] % 100 == 0:
                            logger.warning(f"DexScreener queue full, dropped {_stats['swaps_dropped_dexscreener']} swaps")
                    
                    # Also update fast metrics ring buffer
                    await add_swap_to_ring(token_mint, timestamp, price_in_sol, sol_delta, side, pool)
                    
                    # Queue new mints for bootstrap
                    if token_mint not in new_mints:
                        new_mints.add(token_mint)
                        await on_demand_queue.put(token_mint)
                        logger.info(f"Queued new mint for bootstrap: {token_mint[:8]}...")

            except asyncpg.UniqueViolationError:
                logger.warning("Attempted to insert duplicate swaps. Skipping.")
            except Exception as e:
                logger.error(f"Error during batch insert: {e}")


async def swap_processor(queue: asyncio.Queue, pool: asyncpg.Pool, api_key: str, limiter: RateLimiter, processor_id: int):
    """Continuously process swap signatures from the queue - MAXIMUM SPEED OPTIMIZATION"""
    if processor_id == 0:  # only one worker logs to avoid spam
        async def monitor_budget():
            while True:
                await asyncio.sleep(20)  # More frequent monitoring
                used = limiter.calls_last_minute()
                logger.info(f"[budget] Helius calls last 60s: {used}/{limiter.max_per_second * 60} (Max: {limiter.max_per_second}/s)")
        asyncio.create_task(monitor_budget())

    while True:
        batch_size = 300  # INCREASED batch size for maximum throughput
        signatures_to_process = []
        
        try:
            # Wait for the first item with even shorter timeout for faster response
            first_sig = await asyncio.wait_for(queue.get(), timeout=0.5)
            signatures_to_process.append(first_sig)
            queue.task_done()

            # Try to get more items without waiting to fill the batch
            while len(signatures_to_process) < batch_size:
                try:
                    sig = queue.get_nowait()
                    signatures_to_process.append(sig)
                    queue.task_done()
                except asyncio.QueueEmpty:
                    break
            
            if signatures_to_process:
                if processor_id == 0 and len(signatures_to_process) >= 50:
                    logger.info(f"Processor {processor_id} processing batch of {len(signatures_to_process)} swaps.")
                await process_swap_batch(signatures_to_process, pool, api_key, limiter)
                
        except asyncio.TimeoutError:
            # No items in queue, continue immediately
            pass
        except Exception as e:
            logger.error(f"Error in swap_processor {processor_id}: {e}")
            await asyncio.sleep(0.5)  # Even shorter retry delay


async def bootstrap_worker(pool: asyncpg.Pool):
    """Worker to bootstrap fast metrics for new mints"""
    logger.info("Bootstrap worker started")
    
    while True:
        try:
            # Get mint from queue
            mint = await on_demand_queue.get()
            
            # Bootstrap fast metrics
            await bootstrap_mint(mint, pool)
            logger.info(f"✅ Bootstrapped fast metrics for {mint[:8]}...")
            
        except Exception as e:
            logger.error(f"Bootstrap worker error: {e}")
            await asyncio.sleep(0.5)  # Faster retry


async def websocket_listener(queue: asyncio.Queue):
    """Listen to WebSocket and add signatures to queue - SPEED OPTIMIZED"""
    reconnect_delay = 2  # Faster reconnection
    
    while True:
        try:
            logger.info("Connecting to Helius WebSocket...")
            # Optimized WebSocket connection settings
            async with websockets.connect(
                URL, 
                ping_interval=15,      # More frequent pings for stability
                ping_timeout=10,       # Faster ping timeout
                close_timeout=5,       # Faster close timeout
                max_size=2**20,        # 1MB max message size
                read_limit=2**16,      # 64KB read buffer
                write_limit=2**16      # 64KB write buffer
            ) as ws:
                # Subscribe to Jupiter logs
                sub_msg = {
                    "id": 1,
                    "jsonrpc": "2.0",
                    "method": "logsSubscribe",
                    "params": [{"mentions": [JUPITER_PROGRAM]}, {"commitment": "finalized"}]
                }
                await ws.send(json.dumps(sub_msg))
                
                # Get subscription response
                response = await ws.recv()
                sub_data = json.loads(response)
                if "result" in sub_data:
                    logger.info(f"✅ Subscribed to Jupiter logs (ID: {sub_data['result']})")
                    reconnect_delay = 2  # Reset delay on successful connection
                else:
                    logger.error(f"❌ Subscription failed: {sub_data}")
                    await asyncio.sleep(reconnect_delay)
                    continue
                
                # Track statistics
                received_count = 0
                queued_count = 0
                dropped_count = 0
                start_time = time.time()
                
                # Listen for notifications
                async for raw in ws:
                    try:
                        msg = json.loads(raw)
                        if msg.get("method") == "logsNotification":
                            received_count += 1
                            _stats['swaps_received'] += 1
                            
                            value = msg.get("params", {}).get("result", {}).get("value", {})
                            if not value.get("err"):
                                signature = value.get("signature")
                                if signature:
                                    try:
                                        queue.put_nowait(signature)
                                        queued_count += 1
                                    except asyncio.QueueFull:
                                        dropped_count += 1
                                        if dropped_count % 50 == 0:  # More frequent warnings
                                            logger.warning(f"Queue full, dropped {dropped_count} transactions")
                            
                            # Log statistics more frequently for speed monitoring
                            if received_count % 50 == 0:  # More frequent stats
                                elapsed = time.time() - start_time
                                rate = received_count / elapsed if elapsed > 0 else 0
                                logger.info(
                                    f"Stats: {received_count} received, {queued_count} queued, "
                                    f"{dropped_count} dropped, {rate:.1f} swaps/sec"
                                )
                                
                    except Exception as e:
                        logger.error(f"Error processing message: {e}")
                        
        except Exception as e:
            logger.error(f"WebSocket error: {e}, reconnecting in {reconnect_delay}s...")
            await asyncio.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 1.5, 30)  # Faster exponential backoff


async def stats_monitor():
    """Monitor and log comprehensive statistics"""
    last_stats = _stats.copy()
    
    while True:
        await asyncio.sleep(20)  # More frequent monitoring
        
        # Calculate rates
        received_rate = (_stats['swaps_received'] - last_stats['swaps_received']) / 20
        processed_rate = (_stats['swaps_processed'] - last_stats['swaps_processed']) / 20
        filtered_rate = (_stats['swaps_filtered_duplicates'] - last_stats['swaps_filtered_duplicates']) / 20
        dexscreener_rate = (_stats['swaps_queued_dexscreener'] - last_stats['swaps_queued_dexscreener']) / 20
        
        logger.info(f"\n[COLLECTOR STATS - SPEED OPTIMIZED]")
        logger.info(f"  Received: {_stats['swaps_received']:,} ({received_rate:.1f}/sec)")
        logger.info(f"  Processed: {_stats['swaps_processed']:,} ({processed_rate:.1f}/sec)")
        logger.info(f"  Filtered duplicates: {_stats['swaps_filtered_duplicates']:,}")
        logger.info(f"  Queued to DexScreener: {_stats['swaps_queued_dexscreener']:,} ({dexscreener_rate:.1f}/sec)")
        logger.info(f"  Dropped by DexScreener: {_stats['swaps_dropped_dexscreener']:,}")
        logger.info(f"  Bootstrap queue: {on_demand_queue.qsize()}")
        
        last_stats = _stats.copy()


async def main():
    """Main function - MAXIMUM SPEED CONFIGURATION"""
    await init_db()  # Initialize database schema
    logger.info("Starting Helius Stream Collector with DexScreener Integration - SPEED OPTIMIZED...")
    
    # Get database pool
    pool = await get_pool()
    logger.info("✅ Connected to database")
    
    # Create a global rate limiter instance - MAXIMUM SPEED
    global_limiter = RateLimiter(10.0)  # 150 req/s => 9000/min (AGGRESSIVE - push Helius limits)

    # Create a queue for swap signatures - LARGER QUEUE
    swap_queue = asyncio.Queue(maxsize=20000)  # Even larger queue for high throughput
    
    # Start swap processors (workers) - MAXIMUM WORKERS FOR SPEED
    num_processors = 8  # DOUBLED worker count for maximum throughput
    processors = []
    for i in range(num_processors):
        processor = asyncio.create_task(swap_processor(swap_queue, pool, HELIUS_KEY, global_limiter, i))
        processors.append(processor)
        logger.info(f"Started swap processor {i}")

    # Start the bootstrap worker
    bootstrap = asyncio.create_task(bootstrap_worker(pool))
    logger.info("✅ Started bootstrap worker")
    
    # Start WebSocket listener
    listener = asyncio.create_task(websocket_listener(swap_queue))
    logger.info("✅ Started WebSocket listener")
    
    # Start stats monitor
    monitor = asyncio.create_task(stats_monitor())
    logger.info("✅ Started stats monitor")
    
    # Monitor queue size - more frequent monitoring
    async def monitor_queue():
        while True:
            await asyncio.sleep(15)  # More frequent queue monitoring
            logger.info(f"Swap queue size: {swap_queue.qsize()}/{swap_queue.maxsize}")
            # Warn if queue is >80% full (earlier warning)
            if swap_queue.qsize() > 0.8 * swap_queue.maxsize:
                logger.warning(f"⚠️ Swap queue is over 80% full! ({swap_queue.qsize()}/{swap_queue.maxsize})")
    
    queue_monitor = asyncio.create_task(monitor_queue())
    
    # Wait for all tasks
    try:
        await asyncio.gather(listener, monitor, queue_monitor, bootstrap, *processors)
    except KeyboardInterrupt:
        logger.info("\nShutting down...")
        # Clean up HTTP client
        global _http_client
        if _http_client:
            await _http_client.aclose()
        

if __name__ == "__main__":
    asyncio.run(main()) 