#!/usr/bin/env python3
"""
Trading Performance Analytics Dashboard

- Analyzes ROI performance data collected by getData.py
- Shows wallet-level performance insights (profitable/losing/neutral wallets)
- Displays trade-level analytics (win rates, average profits/losses)
- Real-time trading performance metrics with beautiful rich UI
- Token performance analysis and hold duration insights
"""
import os, asyncio, logging, time
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import asyncpg
from rich.console import Console, Group
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.align import Align
from rich.text import Text
from rich.progress import Progress, BarColumn, TextColumn, SpinnerColumn
from rich.rule import Rule
from rich import box
from rich.columns import Columns
from rich.layout import Layout
from rich.tree import Tree
from rich.bar import Bar
from dotenv import load_dotenv
import statistics

# --- ENVIRONMENT SETUP ---
load_dotenv()

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("trading_analytics")

# --- CONFIG ---
DB_URL = os.getenv('DB_URL')
if not DB_URL:
    logger.critical('DB_URL not set in environment!')
    exit(1)

REFRESH_INTERVAL_SECONDS = 3  # Refresh rate for live dashboard
console = Console()

# --- COMPREHENSIVE STATS FETCHING ---
async def fetch_trading_analytics():
    """
    Fetches comprehensive trading performance analytics from getData.py collected data.
    Logs every query and provides detailed trading insights.
    """
    try:
        conn = await asyncpg.connect(DB_URL)
        stats = {}
        # logger.info("Fetching comprehensive trading analytics...")

        # --- CORE DATA COUNTS ---
        logger.debug("Fetching core data counts...")
        stats['total_swaps'] = int(await conn.fetchval("SELECT COUNT(*) FROM data_collection.raw_swaps;") or 0)
        stats['labeled_swaps'] = int(await conn.fetchval("SELECT COUNT(*) FROM data_collection.raw_swaps WHERE roi_24h IS NOT NULL;") or 0)
        stats['matched_trades'] = int(await conn.fetchval("SELECT COUNT(*) FROM data_collection.matched_trades;") or 0)
        stats['unique_wallets'] = int(await conn.fetchval("SELECT COUNT(DISTINCT wallet_pk) FROM data_collection.raw_swaps WHERE roi_24h IS NOT NULL;") or 0)
        stats['unique_tokens'] = int(await conn.fetchval("SELECT COUNT(DISTINCT mint_out) FROM data_collection.raw_swaps WHERE roi_24h IS NOT NULL;") or 0)

        # --- WALLET-LEVEL PERFORMANCE ANALYSIS ---
        logger.debug("Analyzing wallet-level performance...")
        wallet_performance = await conn.fetchrow("""
            WITH wallet_roi AS (
                SELECT 
                    wallet_pk,
                    COUNT(*) as total_trades,
                    AVG(CASE WHEN roi_24h > 3.0 THEN 3.0 ELSE roi_24h END) as avg_roi,  -- Clamp to 300%
                    SUM(CASE WHEN roi_24h > 0 THEN 1 ELSE 0 END) as profitable_trades,
                    SUM(CASE WHEN roi_24h < 0 THEN 1 ELSE 0 END) as losing_trades,
                    SUM(CASE WHEN roi_24h >= -0.01 AND roi_24h < 0.01 AND roi_24h != 0 THEN 1 ELSE 0 END) as neutral_trades,  -- NEUTRAL: gain or lose less than 1%, but not exactly 0 (0 means incomplete data)
                    SUM(CASE WHEN roi_24h > 3.0 THEN 3.0 ELSE roi_24h END) as total_roi  -- Clamp to 300%
                FROM data_collection.raw_swaps 
                WHERE roi_24h IS NOT NULL
                GROUP BY wallet_pk
            ),
            wallet_categories AS (
                SELECT *,
                    CASE 
                        WHEN total_roi > 0 THEN 'profitable'
                        WHEN total_roi < 0 THEN 'losing' 
                        ELSE 'neutral'
                    END as wallet_category
                FROM wallet_roi
            )
            SELECT 
                COUNT(*) FILTER (WHERE wallet_category = 'profitable') as profitable_wallets,
                COUNT(*) FILTER (WHERE wallet_category = 'losing') as losing_wallets,
                COUNT(*) FILTER (WHERE wallet_category = 'neutral') as neutral_wallets,
                AVG(total_roi) FILTER (WHERE wallet_category = 'profitable') as avg_profitable_wallet_roi,
                AVG(total_roi) FILTER (WHERE wallet_category = 'losing') as avg_losing_wallet_roi,
                AVG(total_trades) as avg_trades_per_wallet,
                MAX(total_roi) as best_wallet_roi,
                MIN(total_roi) as worst_wallet_roi
            FROM wallet_categories;
        """)
        # logger.info("[CLAMP] Wallet-level ROI and total ROI are clamped to a max of 300% (3.0) for all averages and sums.")
        
        stats.update({
            'profitable_wallets': int(wallet_performance['profitable_wallets'] or 0),
            'losing_wallets': int(wallet_performance['losing_wallets'] or 0),
            'neutral_wallets': int(wallet_performance['neutral_wallets'] or 0),
            'avg_profitable_wallet_roi': float(wallet_performance['avg_profitable_wallet_roi'] or 0.0),
            'avg_losing_wallet_roi': float(wallet_performance['avg_losing_wallet_roi'] or 0.0),
            'avg_trades_per_wallet': float(wallet_performance['avg_trades_per_wallet'] or 0.0),
            'best_wallet_roi': float(wallet_performance['best_wallet_roi'] or 0.0),
            'worst_wallet_roi': float(wallet_performance['worst_wallet_roi'] or 0.0),
        })

        # --- TRADE-LEVEL PERFORMANCE ANALYSIS ---
        logger.debug("Analyzing trade-level performance...")
        trade_performance = await conn.fetchrow("""
            SELECT 
                COUNT(*) FILTER (WHERE roi_24h > 0) as profitable_trades,
                COUNT(*) FILTER (WHERE roi_24h < 0) as losing_trades,
                COUNT(*) FILTER (WHERE roi_24h >= -0.01 AND roi_24h < 0.01 AND roi_24h != 0) as neutral_trades,  -- NEUTRAL: gain or lose less than 1%, but not exactly 0 (0 means incomplete data)
                AVG(CASE WHEN roi_24h > 3.0 THEN 3.0 ELSE roi_24h END) FILTER (WHERE roi_24h > 0) as avg_profit_pct,  -- Clamp to 300%
                AVG(CASE WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) FILTER (WHERE roi_24h < 0) as avg_loss_pct,   -- Clamp to -300%
                AVG(ABS(CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END)) as avg_absolute_roi,  -- Clamp both sides
                STDDEV(CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) as roi_volatility,      -- Clamp both sides
                MAX(roi_24h) as best_trade_roi,  -- NO CLAMP: show true max for biggest winner
                MIN(roi_24h) as worst_trade_roi, -- NO CLAMP: show true min for biggest loser
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) as median_roi,
                PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) as q1_roi,
                PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) as q3_roi
            FROM data_collection.raw_swaps 
            WHERE roi_24h IS NOT NULL;
        """)
        # Only averages and percentiles are clamped; best/worst trade show true max/min
        
        profitable_trades = int(trade_performance['profitable_trades'] or 0)
        total_roi_trades = profitable_trades + int(trade_performance['losing_trades'] or 0) + int(trade_performance['neutral_trades'] or 0)
        win_rate = (profitable_trades / total_roi_trades * 100) if total_roi_trades > 0 else 0
        
        stats.update({
            'profitable_trades': profitable_trades,
            'losing_trades': int(trade_performance['losing_trades'] or 0),
            'neutral_trades': int(trade_performance['neutral_trades'] or 0),
            'win_rate': win_rate,
            'avg_profit_pct': float(trade_performance['avg_profit_pct'] or 0.0) * 100,  # Convert to percentage
            'avg_loss_pct': float(trade_performance['avg_loss_pct'] or 0.0) * 100,  # Convert to percentage
            'avg_absolute_roi': float(trade_performance['avg_absolute_roi'] or 0.0) * 100,
            'roi_volatility': float(trade_performance['roi_volatility'] or 0.0) * 100,
            'best_trade_roi': float(trade_performance['best_trade_roi'] or 0.0) * 100,
            'worst_trade_roi': float(trade_performance['worst_trade_roi'] or 0.0) * 100,
            'median_roi': float(trade_performance['median_roi'] or 0.0) * 100,
            'q1_roi': float(trade_performance['q1_roi'] or 0.0) * 100,
            'q3_roi': float(trade_performance['q3_roi'] or 0.0) * 100,
        })

        # --- MATCHED TRADES ANALYSIS (Hold Duration Insights) ---
        logger.debug("Analyzing matched trades and hold duration...")
        if stats['matched_trades'] > 0:
            matched_analysis = await conn.fetchrow("""
                SELECT 
                    COUNT(*) as total_matched,
                    AVG(CASE WHEN roi_pct > 3.0 THEN 3.0 WHEN roi_pct < -3.0 THEN -3.0 ELSE roi_pct END) as avg_matched_roi,  -- Clamp both sides
                    AVG(hold_duration_hours) as avg_hold_duration,
                    AVG(CASE WHEN roi_pct > 3.0 THEN 3.0 ELSE roi_pct END) FILTER (WHERE roi_pct > 0) as avg_matched_profit,  -- Clamp to 300%
                    AVG(CASE WHEN roi_pct < -3.0 THEN -3.0 ELSE roi_pct END) FILTER (WHERE roi_pct < 0) as avg_matched_loss,  -- Clamp to -300%
                    AVG(hold_duration_hours) FILTER (WHERE roi_pct > 0) as avg_profitable_hold_duration,
                    AVG(hold_duration_hours) FILTER (WHERE roi_pct < 0) as avg_losing_hold_duration,
                    COUNT(*) FILTER (WHERE roi_pct > 0) as matched_profitable,
                    COUNT(*) FILTER (WHERE roi_pct < 0) as matched_losing,
                    MAX(roi_pct) as best_matched_roi,  -- NO CLAMP: show true max for biggest winner
                    MIN(roi_pct) as worst_matched_roi  -- NO CLAMP: show true min for biggest loser
                FROM data_collection.matched_trades;
            """)
            # Only averages are clamped; best/worst matched trade show true max/min
            
            matched_profitable = int(matched_analysis['matched_profitable'] or 0)
            total_matched = int(matched_analysis['total_matched'] or 0)
            matched_win_rate = (matched_profitable / total_matched * 100) if total_matched > 0 else 0
            
            stats.update({
                'avg_matched_roi': float(matched_analysis['avg_matched_roi'] or 0.0) * 100,
                'avg_hold_duration': float(matched_analysis['avg_hold_duration'] or 0.0),
                'avg_matched_profit': float(matched_analysis['avg_matched_profit'] or 0.0) * 100,
                'avg_matched_loss': float(matched_analysis['avg_matched_loss'] or 0.0) * 100,
                'avg_profitable_hold_duration': float(matched_analysis['avg_profitable_hold_duration'] or 0.0),
                'avg_losing_hold_duration': float(matched_analysis['avg_losing_hold_duration'] or 0.0),
                'matched_win_rate': matched_win_rate,
                'best_matched_roi': float(matched_analysis['best_matched_roi'] or 0.0) * 100,
                'worst_matched_roi': float(matched_analysis['worst_matched_roi'] or 0.0) * 100,
            })
        else:
            stats.update({
                'avg_matched_roi': 0.0, 'avg_hold_duration': 0.0, 'avg_matched_profit': 0.0,
                'avg_matched_loss': 0.0, 'avg_profitable_hold_duration': 0.0, 'avg_losing_hold_duration': 0.0,
                'matched_win_rate': 0.0, 'best_matched_roi': 0.0, 'worst_matched_roi': 0.0,
            })

        # --- TOP PERFORMING TOKENS ---
        logger.debug("Analyzing top performing tokens...")
        top_tokens = await conn.fetch("""
            SELECT 
                mint_out,
                COUNT(*) as trade_count,
                AVG(CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) as avg_roi,  -- Clamp both sides
                SUM(CASE WHEN roi_24h > 0 THEN 1 ELSE 0 END) as profitable_count,
                AVG(price_in_sol) as avg_price
            FROM data_collection.raw_swaps 
            WHERE roi_24h IS NOT NULL
            GROUP BY mint_out
            HAVING COUNT(*) >= 5  -- At least 5 trades
            ORDER BY avg_roi DESC
            LIMIT 10;
        """)
        # logger.info("[CLAMP] Top token ROI stats are clamped to +/-300% for all averages.")
        
        stats['top_tokens'] = []
        for token in top_tokens:
            win_rate = (token['profitable_count'] / token['trade_count'] * 100) if token['trade_count'] > 0 else 0
            stats['top_tokens'].append({
                'mint': token['mint_out'][:8] + "...",  # Shortened for display
                'trade_count': int(token['trade_count']),
                'avg_roi': float(token['avg_roi']) * 100,
                'win_rate': win_rate,
                'avg_price': float(token['avg_price'] or 0.0),
            })

        # --- RECENT ACTIVITY (Last 24 hours) ---
        logger.debug("Analyzing recent activity...")
        recent_stats = await conn.fetchrow("""
            SELECT 
                COUNT(*) as recent_swaps,
                AVG(CASE WHEN roi_24h > 3.0 THEN 3.0 WHEN roi_24h < -3.0 THEN -3.0 ELSE roi_24h END) as recent_avg_roi,  -- Clamp both sides
                COUNT(*) FILTER (WHERE roi_24h > 0) as recent_profitable,
                COUNT(*) FILTER (WHERE roi_24h < 0) as recent_losing,
                COUNT(DISTINCT wallet_pk) as recent_active_wallets
            FROM data_collection.raw_swaps 
            WHERE roi_24h IS NOT NULL 
            AND created_at >= NOW() - INTERVAL '24 hours';
        """)
        # logger.info("[CLAMP] Recent activity ROI stats are clamped to +/-300% for all averages.")
        
        recent_swaps = int(recent_stats['recent_swaps'] or 0)
        recent_profitable = int(recent_stats['recent_profitable'] or 0)
        recent_win_rate = (recent_profitable / recent_swaps * 100) if recent_swaps > 0 else 0
        
        stats.update({
            'recent_swaps': recent_swaps,
            'recent_avg_roi': float(recent_stats['recent_avg_roi'] or 0.0) * 100,
            'recent_win_rate': recent_win_rate,
            'recent_active_wallets': int(recent_stats['recent_active_wallets'] or 0),
        })

        # --- TRADING VOLUME ANALYSIS ---
        logger.debug("Analyzing trading volume patterns...")
        volume_stats = await conn.fetchrow("""
            SELECT 
                SUM(ABS(sol_delta)) as total_sol_volume,
                AVG(ABS(sol_delta)) as avg_trade_size_sol,
                SUM(ABS(sol_delta)) FILTER (WHERE roi_24h > 0) as profitable_volume,
                SUM(ABS(sol_delta)) FILTER (WHERE roi_24h < 0) as losing_volume,
                COUNT(*) FILTER (WHERE ABS(sol_delta) > 1.0) as large_trades,
                COUNT(*) FILTER (WHERE ABS(sol_delta) < 0.1) as small_trades
            FROM data_collection.raw_swaps 
            WHERE roi_24h IS NOT NULL AND sol_delta IS NOT NULL;
        """)
        
        total_volume = float(volume_stats['total_sol_volume'] or 0.0)
        profitable_volume = float(volume_stats['profitable_volume'] or 0.0)
        profitable_volume_pct = (profitable_volume / total_volume * 100) if total_volume > 0 else 0
        
        stats.update({
            'total_sol_volume': total_volume,
            'avg_trade_size_sol': float(volume_stats['avg_trade_size_sol'] or 0.0),
            'profitable_volume_pct': profitable_volume_pct,
            'large_trades': int(volume_stats['large_trades'] or 0),
            'small_trades': int(volume_stats['small_trades'] or 0),
        })

        await conn.close()
        # logger.info("Trading analytics fetch complete.")
        return stats
    
    except Exception as e:
        logger.error(f"Error fetching trading analytics: {e}")
        return {"error": str(e)}

async def fetch_augmented_analytics():
    """
    Simulate analytics as if unmatched swaps were paired using the augmented cross-wallet logic (5 min window, correct order).
    Returns a dict with simulated stats: new pairs, win rate, avg ROI, etc.
    Logs all queries and steps. Standardizes output to match fetch_trading_analytics for easy comparison.
    """
    try:
        conn = await asyncpg.connect(DB_URL)
        logger.info("[augmented] Simulating augmented cross-wallet pairs (5min window, correct order)...")

        # --- 1. Gather unmatched buys and sells BEFORE simulation ---
        unmatched_buys = await conn.fetch(
            """
            SELECT id, wallet_pk, mint_out, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE swap_type = 'buy' AND label_3cls IS NULL
            """)
        unmatched_sells = await conn.fetch(
            """
            SELECT id, wallet_pk, mint_out, price_in_sol, block_time
              FROM data_collection.raw_swaps
             WHERE swap_type = 'sell' AND label_3cls IS NULL
            """)
        n_unmatched_buys = len(unmatched_buys)
        n_unmatched_sells = len(unmatched_sells)
        total_unmatched_buy_value = sum(b['price_in_sol'] or 0 for b in unmatched_buys)
        total_unmatched_sell_value = sum(s['price_in_sol'] or 0 for s in unmatched_sells)
        logger.info(f"[augmented] Unmatched buys: {n_unmatched_buys} (total value: {total_unmatched_buy_value:.2f} SOL)")
        logger.info(f"[augmented] Unmatched sells: {n_unmatched_sells} (total value: {total_unmatched_sell_value:.2f} SOL)")

        # --- 2. Simulate new pairs using cross-wallet logic ---
        new_pairs = []
        for buy in unmatched_buys:
            sell = await conn.fetchrow(
                """
                SELECT id, wallet_pk, price_in_sol, block_time
                  FROM data_collection.raw_swaps
                 WHERE mint_out = $1 AND swap_type = 'sell' AND wallet_pk != $2
                   AND block_time > $3
                   AND EXTRACT(EPOCH FROM (block_time - $3)) <= 300
                 ORDER BY EXTRACT(EPOCH FROM (block_time - $3)) ASC
                 LIMIT 1
                """, buy['mint_out'], buy['wallet_pk'], buy['block_time'])
            if sell:
                roi = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] if buy['price_in_sol'] else None
                hold_duration = (sell['block_time'] - buy['block_time']).total_seconds() / 3600 if sell['block_time'] and buy['block_time'] else None
                new_pairs.append({'buy_id': buy['id'], 'sell_id': sell['id'], 'roi': roi, 'buy_wallet': buy['wallet_pk'], 'sell_wallet': sell['wallet_pk'], 'hold_duration': hold_duration})
        for sell in unmatched_sells:
            buy = await conn.fetchrow(
                """
                SELECT id, wallet_pk, price_in_sol, block_time
                  FROM data_collection.raw_swaps
                 WHERE mint_out = $1 AND swap_type = 'buy' AND wallet_pk != $2
                   AND block_time < $3
                   AND EXTRACT(EPOCH FROM ($3 - block_time)) <= 300
                 ORDER BY EXTRACT(EPOCH FROM ($3 - block_time)) ASC
                 LIMIT 1
                """, sell['mint_out'], sell['wallet_pk'], sell['block_time'])
            if buy:
                roi = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] if buy['price_in_sol'] else None
                hold_duration = (sell['block_time'] - buy['block_time']).total_seconds() / 3600 if sell['block_time'] and buy['block_time'] else None
                new_pairs.append({'buy_id': buy['id'], 'sell_id': sell['id'], 'roi': roi, 'buy_wallet': buy['wallet_pk'], 'sell_wallet': sell['wallet_pk'], 'hold_duration': hold_duration})
        logger.info(f"[augmented] Found {len(new_pairs)} simulated augmented pairs.")

        # --- 3. Compute stats for simulated pairs (MATCH fetch_trading_analytics keys) ---
        rois = [p['roi'] for p in new_pairs if p['roi'] is not None]
        hold_durations = [p['hold_duration'] for p in new_pairs if p['hold_duration'] is not None]
        win_count = sum(1 for r in rois if r > 0)
        loss_count = sum(1 for r in rois if r < 0)
        neutral_count = sum(1 for r in rois if r >= -0.01 and r < 0.01 and r != 0)
        avg_roi = statistics.mean(rois) if rois else 0
        avg_profit = statistics.mean([r for r in rois if r > 0]) if any(r > 0 for r in rois) else 0
        avg_loss = statistics.mean([r for r in rois if r < 0]) if any(r < 0 for r in rois) else 0
        median_roi = statistics.median(rois) if rois else 0
        q1_roi = statistics.quantiles(rois, n=4)[0] if len(rois) >= 4 else median_roi
        q3_roi = statistics.quantiles(rois, n=4)[2] if len(rois) >= 4 else median_roi
        best_roi = max(rois) * 100 if rois else 0
        worst_roi = min(rois) * 100 if rois else 0
        roi_volatility = statistics.stdev(rois) * 100 if len(rois) > 1 else 0
        avg_hold_duration = statistics.mean(hold_durations) if hold_durations else 0
        avg_profitable_hold = statistics.mean([d for d, r in zip(hold_durations, rois) if r > 0]) if any(r > 0 for r in rois) else 0
        avg_losing_hold = statistics.mean([d for d, r in zip(hold_durations, rois) if r < 0]) if any(r < 0 for r in rois) else 0
        win_rate = (win_count / len(rois) * 100) if rois else 0

        logger.info(f"[augmented] Simulated win rate: {win_rate:.2f}%, avg ROI: {avg_roi*100:.2f}%, avg profit: {avg_profit*100:.2f}%, avg loss: {avg_loss*100:.2f}%")
        logger.info(f"[augmented] Median ROI: {median_roi*100:.2f}%, Q1: {q1_roi*100:.2f}%, Q3: {q3_roi*100:.2f}%")
        logger.info(f"[augmented] Best: {best_roi:.2f}%, Worst: {worst_roi:.2f}%, Volatility: {roi_volatility:.2f}%")
        logger.info(f"[augmented] Avg hold: {avg_hold_duration:.2f}h, Profitable hold: {avg_profitable_hold:.2f}h, Losing hold: {avg_losing_hold:.2f}h")

        await conn.close()
        return {
            # Pre-simulation unmatched info
            'unmatched_buys': n_unmatched_buys,
            'unmatched_sells': n_unmatched_sells,
            'unmatched_buy_value': total_unmatched_buy_value,
            'unmatched_sell_value': total_unmatched_sell_value,
            # Simulated pair stats (MATCH fetch_trading_analytics keys)
            'simulated_pairs': len(new_pairs),
            'simulated_win_rate': win_rate,
            'simulated_avg_roi': avg_roi*100,
            'simulated_avg_profit': avg_profit*100,
            'simulated_avg_loss': avg_loss*100,
            'simulated_median_roi': median_roi*100,
            'simulated_q1_roi': q1_roi*100,
            'simulated_q3_roi': q3_roi*100,
            'simulated_best_roi': best_roi,
            'simulated_worst_roi': worst_roi,
            'simulated_roi_volatility': roi_volatility,
            'simulated_avg_hold_duration': avg_hold_duration,
            'simulated_profitable_hold_duration': avg_profitable_hold,
            'simulated_losing_hold_duration': avg_losing_hold,
            'simulated_wins': win_count,
            'simulated_losses': loss_count,
            'simulated_neutral': neutral_count,
        }
    except Exception as e:
        logger.error(f"[augmented] Error simulating augmented analytics: {e}")
        return {
            'unmatched_buys': 0, 'unmatched_sells': 0, 'unmatched_buy_value': 0, 'unmatched_sell_value': 0,
            'simulated_pairs': 0, 'simulated_win_rate': 0, 'simulated_avg_roi': 0, 'simulated_avg_profit': 0, 'simulated_avg_loss': 0,
            'simulated_median_roi': 0, 'simulated_q1_roi': 0, 'simulated_q3_roi': 0, 'simulated_best_roi': 0, 'simulated_worst_roi': 0,
            'simulated_roi_volatility': 0, 'simulated_avg_hold_duration': 0, 'simulated_profitable_hold_duration': 0, 'simulated_losing_hold_duration': 0,
            'simulated_wins': 0, 'simulated_losses': 0, 'simulated_neutral': 0, 'error': str(e)
        }

# --- DASHBOARD COMPONENTS ---
def make_overview_panel(stats):
    """Main overview panel with key trading metrics (COMPACT VERSION)."""
    total_wallets = stats.get('unique_wallets', 0)
    profitable_wallets = stats.get('profitable_wallets', 0)
    losing_wallets = stats.get('losing_wallets', 0)
    neutral_wallets = stats.get('neutral_wallets', 0)
    
    # Calculate percentages
    profitable_pct = (profitable_wallets / total_wallets * 100) if total_wallets > 0 else 0
    losing_pct = (losing_wallets / total_wallets * 100) if total_wallets > 0 else 0
    neutral_pct = (neutral_wallets / total_wallets * 100) if total_wallets > 0 else 0
    
    win_rate = stats.get('win_rate', 0)
    
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="left", style="bold cyan")
    table.add_column(justify="right", style="bold white")
    
    table.add_row("🏦 Wallets", f"{total_wallets:,}")
    table.add_row("💹 Trades", f"{stats.get('labeled_swaps', 0):,}")
    table.add_row("🎯 Win Rate", f"{win_rate:.1f}%")
    table.add_row("🟢 Profitable", f"{profitable_pct:.1f}%")
    table.add_row("🔴 Losing", f"{losing_pct:.1f}%")
    table.add_row("⚪ Neutral", f"{neutral_pct:.1f}%")
    
    return Panel(
        Align.center(table),
        title="[bold blue]🚀 Overview[/bold blue]",
        border_style="blue",
        box=box.ROUNDED
    )

def make_performance_panel(stats):
    """Detailed performance metrics panel (COMPACT VERSION)."""
    avg_profit = stats.get('avg_profit_pct', 0)
    avg_loss = stats.get('avg_loss_pct', 0)
    best_trade = stats.get('best_trade_roi', 0)
    worst_trade = stats.get('worst_trade_roi', 0)
    
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="left", style="cyan")
    table.add_column(justify="right", style="yellow")
    
    # Format profit/loss with appropriate colors and emojis
    profit_str = f"[bold green]+{avg_profit:.2f}%[/bold green]" if avg_profit > 0 else f"{avg_profit:.2f}%"
    loss_str = f"[bold red]{avg_loss:.2f}%[/bold red]" if avg_loss < 0 else f"{avg_loss:.2f}%"
    
    table.add_row("🟢 Avg Profit", profit_str)
    table.add_row("🔴 Avg Loss", loss_str)
    table.add_row("🚀 Best Trade", f"[bold green]+{best_trade:.2f}%[/bold green]")
    table.add_row("💥 Worst Trade", f"[bold red]{worst_trade:.2f}%[/bold red]")
    
    if stats.get('matched_trades', 0) > 0:
        table.add_row("⏱️ Hold (Win)", f"{stats.get('avg_profitable_hold_duration', 0):.1f}h")
        table.add_row("⏱️ Hold (Loss)", f"{stats.get('avg_losing_hold_duration', 0):.1f}h")
    
    return Panel(
        Align.center(table),
        title="[bold green]💰 Performance[/bold green]",
        border_style="green",
        box=box.ROUNDED
    )

def make_wallet_insights_panel(stats):
    """Wallet-level insights (COMPACT VERSION)."""
    profitable_wallet_roi = stats.get('avg_profitable_wallet_roi', 0) * 100
    losing_wallet_roi = stats.get('avg_losing_wallet_roi', 0) * 100
    best_wallet = stats.get('best_wallet_roi', 0) * 100
    worst_wallet = stats.get('worst_wallet_roi', 0) * 100
    
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="left", style="green")
    table.add_column(justify="right", style="yellow")
    
    table.add_row("🟢 Profitable", f"{stats.get('profitable_wallets', 0):,}")
    table.add_row("🔴 Losing", f"{stats.get('losing_wallets', 0):,}")
    table.add_row("⚪ Neutral", f"{stats.get('neutral_wallets', 0):,}")
    table.add_row("🏆 Best ROI", f"[bold green]+{best_wallet:.2f}%[/bold green]")
    table.add_row("📉 Worst ROI", f"[bold red]{worst_wallet:.2f}%[/bold red]")
    table.add_row("📊 Avg/Wallet", f"{stats.get('avg_trades_per_wallet', 0):.1f}")
    
    return Panel(
        Align.center(table),
        title="[bold cyan]👥 Wallets[/bold cyan]",
        border_style="cyan",
        box=box.ROUNDED
    )

def make_recent_activity_panel(stats):
    """Recent 24h activity panel (COMPACT VERSION)."""
    recent_swaps = stats.get('recent_swaps', 0)
    recent_roi = stats.get('recent_avg_roi', 0)
    recent_win_rate = stats.get('recent_win_rate', 0)
    recent_wallets = stats.get('recent_active_wallets', 0)
    
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="left", style="cyan")
    table.add_column(justify="right", style="yellow")
    
    roi_color = "green" if recent_roi > 0 else "red"
    roi_sign = "+" if recent_roi > 0 else ""
    
    table.add_row("⚡ Trades (24h)", f"{recent_swaps:,}")
    table.add_row("💹 Avg ROI", f"[bold {roi_color}]{roi_sign}{recent_roi:.2f}%[/bold {roi_color}]")
    table.add_row("🏆 Win Rate", f"{recent_win_rate:.1f}%")
    table.add_row("👥 Active", f"{recent_wallets:,}")
    table.add_row("📏 Volume", f"{stats.get('total_sol_volume', 0):,.0f} SOL")
    table.add_row("🐋 Large (>1 SOL)", f"{stats.get('large_trades', 0):,}")
    
    return Panel(
        Align.center(table),
        title="[bold bright_green]⚡ Recent & Volume[/bold bright_green]",
        border_style="bright_green",
        box=box.ROUNDED
    )

def make_augmented_panel(aug_stats):
    """Panel showing simulated analytics (COMPACT VERSION, now with unmatched and full stats)."""
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="left", style="cyan")
    table.add_column(justify="right", style="yellow")

    # --- Unmatched stats before simulation ---
    table.add_row("[bold magenta]Unmatched Buys", f"{aug_stats.get('unmatched_buys', 0):,}")
    table.add_row("[bold magenta]Unmatched Sells", f"{aug_stats.get('unmatched_sells', 0):,}")
    table.add_row("[dim]Buy Value", f"{aug_stats.get('unmatched_buy_value', 0):,.2f} SOL")
    table.add_row("[dim]Sell Value", f"{aug_stats.get('unmatched_sell_value', 0):,.2f} SOL")
    table.add_row("", "")

    # --- Simulated pair stats (MATCH real pairs panel) ---
    table.add_row("🔮 New Pairs", f"{aug_stats.get('simulated_pairs', 0):,}")
    table.add_row("🎯 Win Rate", f"{aug_stats.get('simulated_win_rate', 0):.2f}%")
    table.add_row("💹 Avg ROI", f"{aug_stats.get('simulated_avg_roi', 0):.2f}%")
    table.add_row("🟢 Avg Profit", f"{aug_stats.get('simulated_avg_profit', 0):.2f}%")
    table.add_row("🔴 Avg Loss", f"{aug_stats.get('simulated_avg_loss', 0):.2f}%")
    table.add_row("📈 Volatility", f"{aug_stats.get('simulated_roi_volatility', 0):.2f}%")
    table.add_row("🚀 Best", f"{aug_stats.get('simulated_best_roi', 0):.2f}%")
    table.add_row("💥 Worst", f"{aug_stats.get('simulated_worst_roi', 0):.2f}%")
    table.add_row("📊 Median ROI", f"{aug_stats.get('simulated_median_roi', 0):.2f}%")
    table.add_row("Q1 / Q3", f"{aug_stats.get('simulated_q1_roi', 0):.2f}% / {aug_stats.get('simulated_q3_roi', 0):.2f}%")
    table.add_row("⏱️ Hold (Avg)", f"{aug_stats.get('simulated_avg_hold_duration', 0):.2f}h")
    table.add_row("⏱️ Hold (Win)", f"{aug_stats.get('simulated_profitable_hold_duration', 0):.2f}h")
    table.add_row("⏱️ Hold (Loss)", f"{aug_stats.get('simulated_losing_hold_duration', 0):.2f}h")
    table.add_row("🟢 Wins", f"{aug_stats.get('simulated_wins', 0):,}")
    table.add_row("🔴 Losses", f"{aug_stats.get('simulated_losses', 0):,}")
    table.add_row("⚪ Neutral", f"{aug_stats.get('simulated_neutral', 0):,}")

    if 'error' in aug_stats:
        table.add_row("[red]Error[/red]", aug_stats['error'][:20] + "...")

    return Panel(
        Align.center(table),
        title="[bold magenta]🔮 Simulated (Augmented) Stats[/bold magenta]",
        border_style="magenta",
        box=box.ROUNDED
    )

def make_token_performance_panel(stats):
    """Top performing tokens table (COMPACT VERSION - TOP 5)."""
    table = Table(box=box.ROUNDED, border_style="yellow", show_header=True, header_style="bold yellow")
    table.add_column("🪙 Token", style="cyan", width=12)
    table.add_column("📊", style="green", justify="right", width=6)
    table.add_column("💹 ROI", style="magenta", justify="right", width=8)
    table.add_column("🎯", style="blue", justify="right", width=6)
    table.add_column("💰 Price", style="yellow", justify="right", width=10)
    
    top_tokens = stats.get('top_tokens', [])
    if not top_tokens:
        table.add_row("[dim]No data[/dim]", "", "", "", "")
    else:
        for token in top_tokens[:5]:  # Show only top 5 to save space
            roi_color = "green" if token['avg_roi'] > 0 else "red"
            roi_sign = "+" if token['avg_roi'] > 0 else ""
            table.add_row(
                token['mint'],
                f"{token['trade_count']:,}",
                f"[bold {roi_color}]{roi_sign}{token['avg_roi']:.1f}%[/bold {roi_color}]",
                f"{token['win_rate']:.0f}%",
                f"{token['avg_price']:.4f}"
            )
    
    return Panel(
        table,
        title="[bold yellow]🪙 Top 5 Tokens[/bold yellow]",
        border_style="yellow",
        box=box.ROUNDED
    )

# --- MAIN DASHBOARD LAYOUT (REDESIGNED FOR COMPACT VIEW) ---
def make_dashboard(stats, aug_stats=None, last_update=None):
    """Create the comprehensive trading analytics dashboard in COMPACT 2x3 grid layout."""
    if "error" in stats:
        return Panel(
            f"[bold red]Error fetching analytics:[/bold red]\n{stats['error']}", 
            title="[red]Trading Analytics Dashboard[/red]", 
            border_style="red", 
            box=box.ROUNDED
        )
    
    # REDESIGNED LAYOUT: 2 rows of 3 panels each, then token table at bottom
    top_row = Columns([
        make_overview_panel(stats),
        make_performance_panel(stats),
        make_recent_activity_panel(stats),  # Combined recent + volume
    ], expand=True, equal=True)
    
    bottom_row = Columns([
        make_wallet_insights_panel(stats),
        make_augmented_panel(aug_stats or {}),
        make_token_performance_panel(stats),
    ], expand=True, equal=True)
    
    content = Group(
        top_row,
        bottom_row,
    )
    
    footer_text = f"Last: {last_update} | {stats.get('labeled_swaps', 0):,} Trades | {stats.get('unique_wallets', 0):,} Wallets | Win: {stats.get('win_rate', 0):.1f}% | Neutral=|ROI|<1%"
    footer = Text(footer_text, style="dim") if last_update else ""
    
    return Panel(
        content,
        title="[bold blue]📊 CRYPTO TRADING ANALYTICS 🚀[/bold blue]",
        subtitle=footer,
        border_style="blue",
        box=box.ROUNDED
    )

# --- MAIN LOOP (MODIFIED) ---
async def main():
    """Main dashboard loop with live updates and augmented analytics."""
    logger.info("Starting Trading Analytics Dashboard...")
    with Live(console=console, refresh_per_second=1) as live:
        while True:
            try:
                stats = await fetch_trading_analytics()
                aug_stats = await fetch_augmented_analytics()
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                live.update(make_dashboard(stats, aug_stats=aug_stats, last_update=now))
                await asyncio.sleep(REFRESH_INTERVAL_SECONDS)
            except KeyboardInterrupt:
                logger.info("Dashboard stopped by user.")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                error_stats = {"error": str(e)}
                live.update(make_dashboard(error_stats))
                await asyncio.sleep(REFRESH_INTERVAL_SECONDS)

if __name__ == '__main__':
    logger.info('Trading Analytics Dashboard starting...')
    asyncio.run(main()) 