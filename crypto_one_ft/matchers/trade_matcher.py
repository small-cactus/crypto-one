#!/usr/bin/env python3
# crypto_one_ft/matchers/trade_matcher.py
import asyncio
import sys
import os
import time
import logging
from logging.handlers import RotatingFileHandler

# Add the app directory to the Python path for imports
sys.path.insert(0, '/app/crypto_one_ft')
# Also add parent directory for local execution
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.db import get_pool
import asyncpg

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = RotatingFileHandler(
    "logs/trade_matcher.log", maxBytes=10*1024*1024, backupCount=5
)
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
handler.setFormatter(formatter)
logger.addHandler(handler)
console = logging.StreamHandler()
console.setFormatter(formatter)
logger.addHandler(console)

# Queue for trades to be fed to a (simulated) slow enricher
slow_enricher_feed_queue: asyncio.Queue = asyncio.Queue(maxsize=1000)


async def match_trades() -> int:
    """
    Match buy and sell trades using simplified SQL for better performance.
    Returns number of new trades matched and inserted.
    """
    pool = await get_pool()
    matched_count = 0
    
    # Simplified query to reduce hanging issues
    sql_query = """
    WITH recent_buys AS (
        SELECT
            rs.sig,
            rs.block_time,
            rs.wallet,
            rs.token_mint,
            rs.price_in_sol
        FROM raw_swaps rs
        LEFT JOIN matched_trades mt ON rs.sig = mt.buy_sig
        WHERE rs.side = 'buy'
        AND mt.buy_sig IS NULL
        AND rs.block_time > NOW() - INTERVAL '24 hours'  -- Only recent buys
        ORDER BY rs.block_time DESC
        LIMIT 500  -- Reduced batch size
    ),
    matched_sells AS (
        SELECT
            rb.sig AS buy_sig,
            rb.block_time AS buy_time,
            rb.wallet,
            rb.token_mint,
            rb.price_in_sol AS buy_price_in_sol,
            rs.sig AS sell_sig,
            rs.block_time AS sell_time,
            rs.price_in_sol AS sell_price_in_sol,
            EXTRACT(EPOCH FROM (rs.block_time - rb.block_time)) AS duration_seconds,
            ROW_NUMBER() OVER (PARTITION BY rb.sig ORDER BY rs.block_time ASC) as rn
        FROM recent_buys rb
        JOIN raw_swaps rs ON rb.token_mint = rs.token_mint 
            AND rb.wallet = rs.wallet  -- FIXED: Match same wallet
        WHERE rs.side = 'sell'
        AND rs.block_time >= rb.block_time
        AND rs.block_time <= rb.block_time + INTERVAL '7 days'
    ),
    final_matches AS (
        SELECT
            wallet,
            token_mint,
            buy_sig,
            sell_sig,
            buy_time,
            sell_time,
            CASE
                WHEN buy_price_in_sol > 0 THEN
                    ((sell_price_in_sol - buy_price_in_sol) / buy_price_in_sol) * 100
                ELSE 0
            END AS roi_pct
        FROM matched_sells
        WHERE duration_seconds >= 0 
        AND duration_seconds <= 604800
        AND rn <= 3
    )
    INSERT INTO matched_trades (wallet, token_mint, buy_sig, sell_sig, buy_time, sell_time, roi_pct, roi_class)
    SELECT
        wallet,
        token_mint,
        buy_sig,
        sell_sig,
        buy_time,
        sell_time,
        roi_pct,
        CASE
            WHEN roi_pct < 0 THEN 0
            WHEN roi_pct < 3 THEN 1
            ELSE 2
        END AS roi_class
    FROM final_matches
    ON CONFLICT DO NOTHING
    RETURNING *;
    """
    
    try:
        # Add connection timeout to prevent hanging
        async with asyncio.timeout(30):  # 30 second timeout
            async with pool.acquire() as con:
                inserted_trades = await con.fetch(sql_query)
                matched_count = len(inserted_trades)
                
                if matched_count > 0:
                    logger.info(f"Matched and inserted {matched_count} new trades.")
                else:
                    logger.info("No new trades matched in this run.")
                    
    except asyncio.TimeoutError:
        logger.error("Trade matching query timed out after 30 seconds")
    except Exception as e:
        logger.error(f"Error in trade matcher: {e}")
        
    return matched_count


async def process_slow_enricher_feed():
    """Processes trades from the slow_enricher_feed_queue at a throttled rate."""
    logger.info("Starting slow enricher feed processor.")
    while True:
        try:
            trade_data = await slow_enricher_feed_queue.get()
            # Simulate 'showing' the trade to a slow enricher
            logger.info(f"[SLOW_ENRICHER_FEED] Processing trade: {trade_data['buy_sig'][:8]}... -> {trade_data['sell_sig'][:8]}..., ROI: {trade_data['roi_pct']:.2f}%")
            slow_enricher_feed_queue.task_done()
            await asyncio.sleep(1)  # Throttle to 1 trade per second
        except asyncio.CancelledError:
            logger.info("Slow enricher feed processor cancelled.")
            break
        except Exception as e:
            logger.error(f"Error in slow enricher feed processor: {e}")
            # Avoid continuous error loops by sleeping
            await asyncio.sleep(5)


async def continuous_matcher():
    """Run the trade matcher continuously with reasonable intervals."""
    logger.info("Starting continuous trade matcher service")
    
    start_time = time.time()
    total_matched = 0
    
    try:
        while True:
            try:
                matched_in_run = await match_trades()
                total_matched += matched_in_run
                
                elapsed = time.time() - start_time
                if elapsed >= 60:
                    rate = total_matched
                    logger.info(f"Matcher performance: {total_matched} trades matched in last 60s "
                          f"({rate:.1f} trades/minute)")
                    start_time = time.time()
                    total_matched = 0
                
                # Much more reasonable sleep interval
                await asyncio.sleep(5)  # 5 seconds between runs
                
            except Exception as e:
                logger.error(f"Error in matcher iteration: {e}")
                await asyncio.sleep(10)  # Longer sleep on error
    
    except KeyboardInterrupt:
        logger.info("Trade matcher service stopped by user")
    except Exception as e:
        logger.error(f"Trade matcher service error: {e}")
        raise


if __name__ == "__main__":
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)
    
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        # Run once and exit
        asyncio.run(match_trades())
    else:
        # Run continuously
        logger.info("Starting trade matcher in continuous mode")
        try:
            asyncio.run(continuous_matcher())
        except KeyboardInterrupt:
            logger.info("Service stopped by user")
        except Exception as e:
            logger.error(f"Unhandled error: {e}", exc_info=True) 