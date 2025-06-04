#!/usr/bin/env python3
"""
Continuous Price Tracker for Building Historical Data

This script runs continuously to track token prices and build a historical
price database that can be used for more accurate ML training.

Usage:
    python crypto_pipeline/collector/continuous_price_tracker.py

The tracker will:
1. Monitor all tokens from raw_swaps table
2. Fetch current prices every 5 minutes (configurable)
3. Store price snapshots in price_history table
4. Build confidence-scored historical data over time

This enables better ROI calculations and ML training data quality.
"""

import asyncio
import asyncpg
import os
import logging
from crypto_pipeline.collector.price_worker import (
    continuous_price_tracker,
    setup_price_history_tables,
    RichLogger
)

# Environment variables (same as price_worker)
DB = os.getenv("DB_URL")
API_KEY = os.getenv("HELIUS_API_KEY")
DAS_URL = os.getenv("HELIUS_RPC_URL")

# Validate required environment variables
if not all([DB, API_KEY, DAS_URL]):
    logging.critical("Missing required environment variables: DB_URL, HELIUS_API_KEY, HELIUS_RPC_URL")
    exit(1)

# Initialize rich logger
rich_log = RichLogger("continuous_price_tracker")

async def main():
    """
    Main entry point for continuous price tracking service.
    """
    rich_log.info("🚀 Starting Continuous Price Tracker Service")
    rich_log.info("This service builds historical price data for better ML training")
    
    # Configuration
    refresh_interval = int(os.getenv("PRICE_TRACKER_INTERVAL", 300))  # 5 minutes default
    rich_log.info(f"⏱️  Price tracking interval: {refresh_interval} seconds")
    
    try:
        # Create database connection pool
        rich_log.info("📊 Creating database connection pool...")
        pool = await asyncpg.create_pool(
            DB, 
            min_size=2, 
            max_size=10, 
            command_timeout=60
        )
        
        # Setup price history tables
        async with pool.acquire() as conn:
            await setup_price_history_tables(conn)
            rich_log.info("✅ Price history tables verified/created")
        
        # Start continuous tracking
        rich_log.info("🔄 Starting continuous price tracking...")
        await continuous_price_tracker(pool, refresh_interval)
        
    except KeyboardInterrupt:
        rich_log.info("⏹️  Continuous price tracker stopped by user")
    except Exception as e:
        rich_log.error(f"❌ Error in continuous price tracker: {e}", exc_info=True)
    finally:
        if 'pool' in locals():
            rich_log.info("🔌 Closing database connection pool...")
            await pool.close()
    
    rich_log.info("👋 Continuous price tracker service ended")

if __name__ == "__main__":
    rich_log.info("=" * 80)
    rich_log.info("🎯 CRYPTO-ONE Continuous Price Tracker")
    rich_log.info("Building historical price data for superior ML training")
    rich_log.info("=" * 80)
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        rich_log.info("\n👋 Goodbye!") 