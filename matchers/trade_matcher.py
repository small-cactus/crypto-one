#!/usr/bin/env python3
# crypto_one_ft/matchers/trade_matcher.py
import asyncio
import sys
import os
import time
import logging
from logging.handlers import RotatingFileHandler
sys.path.insert(0, '/app/crypto_one_ft')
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

async def match_trades() -> int:
    """
    Match buy and sell trades using SQL for ML-ready data generation.
    This version uses a single SQL query to find new buys, match them with
    up to 3 subsequent sells, calculate ROI, and insert into matched_trades.

    Returns:
        int: Number of new trades matched and inserted.
    """
    pool = await get_pool()
    matched_count = 0
    
    sql_query = """
    WITH new_buys AS (
        SELECT
            rs.sig,
            rs.block_time,
            rs.wallet,
            rs.token_mint,
            rs.price_in_sol
        FROM raw_swaps rs
        WHERE rs.side = 'buy'
        AND rs.sig NOT IN (SELECT mt.buy_sig FROM matched_trades mt WHERE mt.token_mint = rs.token_mint AND mt.buy_sig = rs.sig)
        ORDER BY rs.block_time
        LIMIT 2000
    ),
    potential_sells AS (
        SELECT
            nb.sig AS buy_sig,
            nb.block_time AS buy_time,
            nb.wallet AS buy_wallet,
            nb.token_mint AS token_mint,
            nb.price_in_sol AS buy_price_in_sol,
            rs.sig AS sell_sig,
            rs.block_time AS sell_time,
            rs.price_in_sol AS sell_price_in_sol,
            EXTRACT(EPOCH FROM (rs.block_time - nb.block_time)) AS duration_seconds,
            ROW_NUMBER() OVER (PARTITION BY nb.sig ORDER BY rs.block_time ASC) as rn
        FROM new_buys nb
        JOIN raw_swaps rs
          ON nb.token_mint = rs.token_mint
         AND rs.side = 'sell'
         AND rs.block_time > nb.block_time
    ),
    valid_matches AS (
        SELECT
            ps.buy_wallet,
            ps.token_mint,
            ps.buy_sig,
            ps.sell_sig,
            ps.buy_time,
            ps.sell_time,
            ps.duration_seconds,
            CASE
                WHEN ps.buy_price_in_sol > 0 AND ps.buy_price_in_sol IS NOT NULL THEN
                    ((ps.sell_price_in_sol - ps.buy_price_in_sol) / ps.buy_price_in_sol) * 100
                ELSE 0
            END AS roi_pct
        FROM potential_sells ps
        WHERE ps.duration_seconds >= 10 AND ps.duration_seconds <= 604800 -- 10s to 1 week
        AND ps.rn <= 3 -- Max 3 sells per buy
    ),
    classified_matches AS (
        SELECT
            vm.buy_wallet AS wallet,
            vm.token_mint,
            vm.buy_sig,
            vm.sell_sig,
            vm.buy_time,
            vm.sell_time,
            vm.roi_pct,
            CASE
                WHEN vm.roi_pct < 0 THEN 0 -- Loss
                WHEN vm.roi_pct < 3 THEN 1 -- Neutral
                ELSE 2 -- Profit
            END AS roi_class
        FROM valid_matches vm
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
        roi_class
    FROM classified_matches
    WHERE NOT EXISTS (
        SELECT 1 FROM matched_trades mt 
        WHERE mt.buy_sig = classified_matches.buy_sig 
        AND mt.sell_sig = classified_matches.sell_sig
    );
    """
    
    try:
        async with pool.acquire() as con:
            status = await con.execute(sql_query)
            # Status is a string like 'INSERT 0 N' where N is the number of rows.
            if status and status.startswith("INSERT"):
                parts = status.split()
                if len(parts) == 3:
                    matched_count = int(parts[2])
            
            if matched_count > 0:
                logger.info(f"SQL Matched and inserted {matched_count} new trades.")
            else:
                logger.info("No new trades matched in this run.")
                
    except Exception as e:
        logger.error(f"Error in SQL trade matcher: {e}")
        logger.error(f"Failed query: {sql_query}") # Log the query on error
        raise
        
    return matched_count


async def continuous_matcher():
    """Run the trade matcher continuously at a high frequency to achieve the target rate."""
    logger.info("Starting continuous trade matcher service")
    
    # Track statistics
    start_time = time.time()
    total_matched = 0
    iteration = 0
    
    try:
        while True:
            iteration += 1
            matched = await match_trades()
            total_matched += matched
            
            # Log statistics every minute
            elapsed = time.time() - start_time
            if elapsed >= 60:
                rate = total_matched / elapsed * 60
                logger.info(f"Matcher performance: {total_matched} trades matched in {elapsed:.1f}s "
                      f"({rate:.1f} trades/minute)")
                start_time = time.time()
                total_matched = 0
            
            # Run at maximum speed to generate trades as fast as possible
            # Only add minimal sleep to prevent overwhelming the database
            await asyncio.sleep(0.1)
    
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