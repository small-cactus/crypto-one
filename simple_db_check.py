#!/usr/bin/env python3
import asyncio
import asyncpg
import os
from dotenv import load_dotenv

async def main():
    # The monitor is running in Docker and connecting to crypto_one_postgres on port 5434
    print("Connecting to Docker PostgreSQL database (crypto_one_postgres)...")
    
    try:
        conn = await asyncpg.connect(
            host='localhost',
            port=5434,
            user='crypto',
            password='crypto',
            database='crypto_one',
            timeout=5
        )
        
        # Quick check for swap count
        swap_count = await conn.fetchval('SELECT COUNT(*) FROM raw_swaps')
        print(f'✓ Connected! Found {swap_count:,} swaps')
        
        await analyze_database(conn)
        await conn.close()
        
    except Exception as e:
        print(f'Failed to connect: {e}')

async def analyze_database(conn):
    """Analyze the database using the same queries as monitor_activity.py"""
    
    print('\n' + '='*60)
    print('DATABASE ANALYSIS (Docker PostgreSQL)')
    print('='*60)
    
    # Basic counts
    total_swaps = await conn.fetchval('SELECT COUNT(*) FROM raw_swaps')
    total_buys = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE side = 'buy'")
    total_sells = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE side = 'sell'")
    matched_trades = await conn.fetchval('SELECT COUNT(*) FROM matched_trades')
    
    print(f'\nBasic Statistics:')
    print(f'  Total swaps: {total_swaps:,}')
    print(f'  Buys: {total_buys:,}, Sells: {total_sells:,}')
    print(f'  Matched trades: {matched_trades:,}')
    
    # Calculate ML-ready trades exactly like monitor_activity.py does
    ml_ready_trades = await conn.fetchval("""
        SELECT COUNT(DISTINCT mt.id) 
        FROM matched_trades mt
        WHERE EXISTS (
            SELECT 1 FROM token_metrics_fast f 
            WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
        ) AND EXISTS (
            SELECT 1 FROM token_metrics_slow s
            WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
        )
    """)
    
    ml_ready_pct = (ml_ready_trades / matched_trades * 100) if matched_trades > 0 else 0
    
    print(f'\nML-Ready Trades:')
    print(f'  ML-ready trades: {ml_ready_trades:,}/{matched_trades:,} ({ml_ready_pct:.1f}%)')
    print(f'  Target: 100,000 ML-ready trades')
    print(f'  Progress: {ml_ready_trades/1000:.1f}% of target')
    
    # Token metrics coverage
    total_tokens = await conn.fetchval('SELECT COUNT(DISTINCT token_mint) FROM raw_swaps')
    tokens_with_fast = await conn.fetchval('SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast')
    tokens_with_slow = await conn.fetchval('SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow')
    
    print(f'\nToken Metrics Coverage:')
    print(f'  Total unique tokens: {total_tokens:,}')
    print(f'  Tokens with fast metrics: {tokens_with_fast:,}')
    print(f'  Tokens with slow metrics: {tokens_with_slow:,}')
    
    # Matching analysis
    unmatched_buys = await conn.fetchval("""
        SELECT COUNT(*) FROM raw_swaps 
        WHERE side = 'buy' 
        AND sig NOT IN (SELECT buy_sig FROM matched_trades WHERE buy_sig IS NOT NULL)
    """)
    
    unmatched_sells = await conn.fetchval("""
        SELECT COUNT(*) FROM raw_swaps 
        WHERE side = 'sell' 
        AND sig NOT IN (SELECT sell_sig FROM matched_trades WHERE sell_sig IS NOT NULL)
    """)
    
    match_rate = (matched_trades * 2 / total_swaps * 100) if total_swaps > 0 else 0
    
    print(f'\nMatching Analysis:')
    print(f'  Match rate: {match_rate:.1f}%')
    print(f'  Unmatched buys: {unmatched_buys:,}')
    print(f'  Unmatched sells: {unmatched_sells:,}')
    
    # Check recent activity
    recent_1h = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE block_time > NOW() - INTERVAL '1 hour'")
    recent_1m = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE block_time > NOW() - INTERVAL '1 minute'")
    latest_swap = await conn.fetchval("SELECT MAX(block_time) FROM raw_swaps")
    
    print(f'\nRecent Activity:')
    print(f'  Swaps in last hour: {recent_1h:,}')
    print(f'  Swaps in last minute: {recent_1m:,}')
    if latest_swap:
        print(f'  Latest swap: {latest_swap}')
    
    # Explanation
    print(f'\n{"="*60}')
    print(f'EXPLANATION: Why {total_swaps:,} swaps → {matched_trades:,} matched trades → {ml_ready_trades:,} ML-ready')
    print('='*60)
    
    print(f'\n1. SWAP → MATCHED TRADE ({total_swaps:,} → {matched_trades:,}):')
    print(f'   - Only {match_rate:.1f}% of swaps can be matched into complete buy-sell pairs')
    print('   - Requires same wallet + same token + buy before sell')
    print('   - Many swaps are isolated (airdrops, transfers, cross-platform trades)')
    
    print(f'\n2. MATCHED TRADE → ML-READY ({matched_trades:,} → {ml_ready_trades:,}):')
    print(f'   - {ml_ready_pct:.1f}% of matched trades have enriched token metrics')
    print('   - Requires BOTH fast and slow metrics at time of buy')
    print('   - Shows excellent metrics coverage for matched trades')
    
    print('\n3. THE GOAL:')
    print('   - Target: 100,000 ML-ready trades for training')
    print(f'   - Current: {ml_ready_trades:,} ({ml_ready_trades/1000:.1f}% of target)')
    print('   - Need to collect more swaps and improve matching rate')

if __name__ == "__main__":
    asyncio.run(main()) 