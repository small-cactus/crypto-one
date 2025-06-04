# crypto_one_ft/features/feature_builder.py
import asyncio
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
import numpy as np
from typing import Optional
from datetime import timedelta

# Updated columns from fast and slow tables
FAST_COLS = [
    "price",
    "volume_m5",
    "trend5m",
    "trend15m",
    "rsi14",
    "macd_fast",
    "macd_slow",
    "macd_hist",
    "buys_per_min",
    "buyer_sell_gap",
]

SLOW_COLS = [
    "liquidity",
    "buyers_total",
    "sellers_total",
    "age_min",
    "buyers_total_log",
    "pair_age_log",
    "sellers_total_log",
]

NUM_COLS = FAST_COLS + SLOW_COLS


async def build(exact_only: bool = False, max_staleness_minutes: int = 5) -> pd.DataFrame:
    """
    Build features with flexible metric matching.
    
    Args:
        exact_only: If True, only use trades with exact-time metrics (±1s)
        max_staleness_minutes: Maximum staleness allowed for fallback metrics
    """
    pool = await get_pool()
    
    if exact_only:
        print("🎯 Using EXACT metrics only (±1 second tolerance)")
        # Query for exact-time metrics only - fixed to prevent duplicates
        query = """
        SELECT DISTINCT ON (mt.id)
            mt.id,
            mt.wallet,
            mt.token_mint,
            mt.buy_sig,
            mt.sell_sig,
            mt.buy_time,
            mt.sell_time,
            mt.roi_pct,
            mt.roi_class,
            -- Fast metrics at exact buy time
            fast.price,
            fast.volume_m5,
            fast.rsi14,
            fast.trend5m,
            fast.trend15m,
            fast.macd_fast,
            fast.macd_slow,
            fast.macd_hist,
            fast.buys_per_min,
            fast.buyer_sell_gap,
            -- Slow metrics at exact buy time
            slow.liquidity,
            slow.buyers_total,
            slow.sellers_total,
            slow.age_min,
            slow.buyers_total_log,
            slow.pair_age_log,
            slow.sellers_total_log,
            -- Quality indicator
            'exact' as metrics_quality,
            0 as staleness_seconds
        FROM matched_trades mt
        INNER JOIN LATERAL (
            SELECT * FROM token_metrics_fast f
            WHERE f.token_mint = mt.token_mint 
              AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - f.ts))) <= 1.0
            ORDER BY ABS(EXTRACT(EPOCH FROM (mt.buy_time - f.ts)))
            LIMIT 1
        ) fast ON TRUE
        INNER JOIN LATERAL (
            SELECT * FROM token_metrics_slow s
            WHERE s.token_mint = mt.token_mint 
              AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - s.ts))) <= 1.0
            ORDER BY ABS(EXTRACT(EPOCH FROM (mt.buy_time - s.ts)))
            LIMIT 1
        ) slow ON TRUE
        ORDER BY mt.id, mt.buy_time DESC
        """
    else:
        print(f"📊 Using tiered approach: exact metrics preferred, fallback to {max_staleness_minutes} minutes")
        # Tiered query: exact first, then closest within window
        query = f"""
        WITH exact_metrics AS (
            -- First try: exact metrics (±1 second)
            SELECT 
                mt.id,
                mt.wallet,
                mt.token_mint,
                mt.buy_sig,
                mt.sell_sig,
                mt.buy_time,
                mt.sell_time,
                mt.roi_pct,
                mt.roi_class,
                fast.price,
                fast.volume_m5,
                fast.rsi14,
                fast.trend5m,
                fast.trend15m,
                fast.macd_fast,
                fast.macd_slow,
                fast.macd_hist,
                fast.buys_per_min,
                fast.buyer_sell_gap,
                slow.liquidity,
                slow.buyers_total,
                slow.sellers_total,
                slow.age_min,
                slow.buyers_total_log,
                slow.pair_age_log,
                slow.sellers_total_log,
                'exact' as metrics_quality,
                0 as staleness_seconds
            FROM matched_trades mt
            INNER JOIN token_metrics_fast fast ON 
                fast.token_mint = mt.token_mint 
                AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts))) <= 1.0
            INNER JOIN token_metrics_slow slow ON 
                slow.token_mint = mt.token_mint 
                AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - slow.ts))) <= 1.0
        ),
        fallback_metrics AS (
            -- Second try: closest metrics within time window
            SELECT DISTINCT ON (mt.id)
                mt.id,
                mt.wallet,
                mt.token_mint,
                mt.buy_sig,
                mt.sell_sig,
                mt.buy_time,
                mt.sell_time,
                mt.roi_pct,
                mt.roi_class,
                fast.price,
                fast.volume_m5,
                fast.rsi14,
                fast.trend5m,
                fast.trend15m,
                fast.macd_fast,
                fast.macd_slow,
                fast.macd_hist,
                fast.buys_per_min,
                fast.buyer_sell_gap,
                slow.liquidity,
                slow.buyers_total,
                slow.sellers_total,
                slow.age_min,
                slow.buyers_total_log,
                slow.pair_age_log,
                slow.sellers_total_log,
                CASE 
                    WHEN ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts))) <= 60 THEN 'recent'
                    WHEN ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts))) <= 300 THEN 'stale'
                    ELSE 'very_stale'
                END as metrics_quality,
                ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts)))::int as staleness_seconds
            FROM matched_trades mt
            LEFT JOIN LATERAL (
                SELECT * FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
                  AND f.ts >= mt.buy_time - INTERVAL '{max_staleness_minutes} minutes'
                ORDER BY ABS(EXTRACT(EPOCH FROM (mt.buy_time - f.ts)))
                LIMIT 1
            ) fast ON TRUE
            LEFT JOIN LATERAL (
                SELECT * FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint 
                  AND s.ts <= mt.buy_time
                  AND s.ts >= mt.buy_time - INTERVAL '{max_staleness_minutes} minutes'
                ORDER BY ABS(EXTRACT(EPOCH FROM (mt.buy_time - s.ts)))
                LIMIT 1
            ) slow ON TRUE
            WHERE fast.price IS NOT NULL
              AND mt.id NOT IN (SELECT id FROM exact_metrics)
            ORDER BY mt.id, ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts)))
        )
        -- Combine exact and fallback
        SELECT * FROM exact_metrics
        UNION ALL
        SELECT * FROM fallback_metrics
        ORDER BY buy_time DESC
        """
    
    try:
        async with pool.acquire() as con:
            rows = await con.fetch(query)
        
        if not rows:
            print("No data found for feature building")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame([dict(row) for row in rows])
        print(f"Loaded {len(df)} matched trades with features")
        
        # Print quality distribution
        quality_counts = df['metrics_quality'].value_counts()
        print("\n📊 Metrics Quality Distribution:")
        for quality, count in quality_counts.items():
            pct = count / len(df) * 100
            print(f"  {quality}: {count} ({pct:.1f}%)")
        
        # Average staleness by quality tier
        for quality in df['metrics_quality'].unique():
            if quality != 'exact':
                avg_staleness = df[df['metrics_quality'] == quality]['staleness_seconds'].mean()
                print(f"  Average staleness for '{quality}': {avg_staleness:.0f} seconds")
        
        # Add quality features for ML model
        df['is_exact_metrics'] = (df['metrics_quality'] == 'exact').astype(int)
        df['is_recent_metrics'] = (df['metrics_quality'].isin(['exact', 'recent'])).astype(int)
        df['staleness_log'] = np.log1p(df['staleness_seconds'])
        
        # Remove temporary columns
        df = df.drop(['metrics_quality', 'staleness_seconds'], axis=1)
        
        # Handle missing values in numeric columns
        for col in NUM_COLS:
            if col in df.columns:
                # Fill NaN with median for each column
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
        
        # Create and fit scaler
        scaler = StandardScaler()
        
        # Only scale columns that exist
        existing_cols = [col for col in NUM_COLS if col in df.columns]
        if existing_cols:
            df[existing_cols] = scaler.fit_transform(df[existing_cols])
            
            # Save scaler
            joblib.dump(scaler, "features/scalers.pkl")
            print(f"Saved scaler for {len(existing_cols)} features")
        
        # Add categorical feature (token hash)
        df["token_hash"] = df["token_mint"].apply(lambda x: hash(x) % 32768)
        
        # Save processed dataframe
        df.to_pickle("features/df.pkl")
        print(f"Saved feature dataframe with shape {df.shape}")
        
        # Print class distribution
        class_counts = df["roi_class"].value_counts().sort_index()
        print("\nClass distribution:")
        for cls, count in class_counts.items():
            pct = count / len(df) * 100
            class_name = ["Loss", "Neutral", "Profit"][cls]
            print(f"  Class {cls} ({class_name}): {count} ({pct:.1f}%)")
        
        # Print data quality stats
        print("\nData quality:")
        print(f"  Trades with fast metrics: {(~df['price'].isna()).sum()} ({(~df['price'].isna()).sum()/len(df)*100:.1f}%)")
        print(f"  Trades with slow metrics: {(~df['liquidity'].isna()).sum()} ({(~df['liquidity'].isna()).sum()/len(df)*100:.1f}%)")
        
        # Recommendation based on quality
        exact_pct = (df['is_exact_metrics'] == 1).sum() / len(df) * 100
        if exact_pct < 50:
            print(f"\n⚠️  WARNING: Only {exact_pct:.1f}% of trades have exact metrics!")
            print("   Consider:")
            print("   1. Running with exact_only=True for higher quality training data")
            print("   2. Collecting more real-time data before training")
            print("   3. Using the quality indicators as features in your model")
        
        return df
        
    except Exception as e:
        print(f"Error building features: {e}")
        raise


async def check_metrics_availability():
    """Check how many trades have exact-time metrics available"""
    pool = await get_pool()
    
    async with pool.acquire() as con:
        # Total trades
        total = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
        
        # Trades with exact metrics (within 1 second)
        with_exact = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            INNER JOIN token_metrics_fast fast ON 
                fast.token_mint = mt.token_mint 
                AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts))) <= 1.0
        """)
        
        # Trades with recent metrics (within 1 minute)
        with_recent = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            INNER JOIN token_metrics_fast fast ON 
                fast.token_mint = mt.token_mint 
                AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts))) <= 60
        """)
        
        # Trades with any metrics within 5 minutes
        with_5min = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            INNER JOIN token_metrics_fast fast ON 
                fast.token_mint = mt.token_mint 
                AND ABS(EXTRACT(EPOCH FROM (mt.buy_time - fast.ts))) <= 300
        """)
        
        print(f"\n=== Metrics Availability Check ===")
        print(f"Total trades: {total}")
        print(f"Trades with exact metrics (±1s): {with_exact} ({with_exact/total*100:.1f}%)")
        print(f"Trades with recent metrics (±1m): {with_recent} ({with_recent/total*100:.1f}%)")
        print(f"Trades with metrics (±5m): {with_5min} ({with_5min/total*100:.1f}%)")
        print(f"Trades without any recent metrics: {total - with_5min}")
        
        print(f"\n📊 Recommendations:")
        print(f"1. For highest quality: use exact_only=True ({with_exact} trades)")
        print(f"2. For more data: use max_staleness_minutes=1 ({with_recent} trades)")
        print(f"3. For maximum data: use max_staleness_minutes=5 ({with_5min} trades)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "check":
            asyncio.run(check_metrics_availability())
        elif sys.argv[1] == "exact":
            # Build with exact metrics only
            asyncio.run(build(exact_only=True))
        elif sys.argv[1] == "recent":
            # Build with recent metrics (1 minute window)
            asyncio.run(build(exact_only=False, max_staleness_minutes=1))
        else:
            asyncio.run(build())
    else:
        # Default: tiered approach with 5 minute window
        asyncio.run(build()) 