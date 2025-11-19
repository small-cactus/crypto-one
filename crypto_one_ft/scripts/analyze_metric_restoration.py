#!/usr/bin/env python3
"""
Analyze why only 115 metrics were restored from thousands of trades.
"""
import asyncio
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def analyze_restoration():
    pool = await get_pool()
    
    # Load original feature file
    feature_file = "features/df.pkl"
    df = pd.read_pickle(feature_file)
    print(f"Original feature file has {len(df)} trades")
    
    # Analyze trades per token
    trades_per_token = df.groupby('token_mint').size()
    print(f"\n=== Token Distribution ===")
    print(f"Unique tokens: {len(trades_per_token)}")
    print(f"Average trades per token: {trades_per_token.mean():.1f}")
    print(f"Max trades for one token: {trades_per_token.max()}")
    print(f"Min trades for one token: {trades_per_token.min()}")
    
    # Show top tokens by trade count
    print("\nTop 10 tokens by trade count:")
    top_tokens = trades_per_token.nlargest(10)
    for token, count in top_tokens.items():
        print(f"  {token[:8]}...: {count} trades")
    
    async with pool.acquire() as con:
        # Check the 3,914 trades that were missing metrics
        print("\n=== Analyzing Restored Trades ===")
        
        # Get the trades that were restored (new IDs from merge)
        restored_trades = await con.fetch("""
            SELECT id, token_mint, buy_time
            FROM matched_trades
            WHERE id > 8818  -- These are the newly added trades
            ORDER BY token_mint, buy_time
        """)
        
        print(f"Newly added trades: {len(restored_trades)}")
        
        if restored_trades:
            # Count unique tokens in restored trades
            restored_tokens = set(row['token_mint'] for row in restored_trades)
            print(f"Unique tokens in restored trades: {len(restored_tokens)}")
            
            # Show distribution
            token_counts = {}
            for row in restored_trades:
                token = row['token_mint']
                token_counts[token] = token_counts.get(token, 0) + 1
            
            print("\nTop restored tokens by trade count:")
            sorted_tokens = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            for token, count in sorted_tokens:
                print(f"  {token[:8]}...: {count} trades")
        
        # Explain the metrics table structure
        print("\n=== Why Only 115 Metrics? ===")
        print("The token_metrics_fast/slow tables store ONE record per token per timestamp.")
        print("Multiple trades for the same token at similar times share the same metrics.")
        print("\nExample:")
        
        # Get an example token with multiple trades
        example = await con.fetch("""
            SELECT token_mint, COUNT(*) as trade_count
            FROM matched_trades
            WHERE id <= 8753
            GROUP BY token_mint
            HAVING COUNT(*) > 10
            LIMIT 1
        """)
        
        if example:
            token = example[0]['token_mint']
            count = example[0]['trade_count']
            print(f"\nToken {token[:8]}... has {count} trades")
            
            # Show how many metric records it has
            metrics_count = await con.fetchval("""
                SELECT COUNT(*) FROM token_metrics_fast
                WHERE token_mint = $1
            """, token)
            print(f"But only {metrics_count} metric records in token_metrics_fast")
            
            # Show some trades for this token
            trades = await con.fetch("""
                SELECT id, buy_time FROM matched_trades
                WHERE token_mint = $1 AND id <= 8753
                ORDER BY buy_time
                LIMIT 5
            """, token)
            
            print("\nSample trades for this token:")
            for trade in trades:
                print(f"  Trade {trade['id']}: {trade['buy_time']}")
            
            print("\nAll these trades can share the same metrics record!")


if __name__ == "__main__":
    asyncio.run(analyze_restoration()) 