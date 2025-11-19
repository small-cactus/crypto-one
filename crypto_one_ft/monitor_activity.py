#!/usr/bin/env python3
"""
Real-time activity monitor for Crypto One FT
Shows live updates of swaps, metrics, and trades
"""

import asyncio
import asyncpg
import os
import sys
import time
from datetime import datetime, timedelta
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.panel import Panel
from rich.layout import Layout
from rich import box
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.columns import Columns
from dotenv import load_dotenv

console = Console()


class ActivityMonitor:
    def __init__(self):
        self.db_host = os.getenv("POSTGRES_HOST", "localhost")
        self.db_port = int(os.getenv("POSTGRES_PORT", "5433"))
        
    async def get_stats(self, simplified=False):
        """
        Get current system statistics
        
        Args:
            simplified: If True, skip complex queries that might time out
        """
        conn = None
        start_time = time.time()
        print(f"Getting stats at {datetime.now().strftime('%H:%M:%S')}")
        
        try:
            # Add timeout for connection
            print("Connecting to database...")
            print("[DEBUG] Connecting to DB:", os.getenv("POSTGRES_DB", "crypto_one"))
            conn = await asyncio.wait_for(
                asyncpg.connect(
                    host=self.db_host,
                    port=self.db_port,
                    user=os.getenv("POSTGRES_USER", "crypto"),
                    password=os.getenv("POSTGRES_PASSWORD", "crypto"),
                    database=os.getenv("POSTGRES_DB", "crypto_one"),
                    timeout=5
                ), 
                timeout=10
            )
            
            print("Connected to database, fetching basic metrics...")
            # Collector metrics
            swap_count = await asyncio.wait_for(conn.fetchval("SELECT COUNT(*) FROM raw_swaps"), timeout=5)
            print(f"Got swap count: {swap_count}")
            
            recent_swaps = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE block_time > NOW() - INTERVAL '1 hour'"), 
                timeout=5
            )
            
            distinct_tokens = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM raw_swaps"),
                timeout=5
            )
            
            # Enricher metrics - using both fast and slow tables
            print("Fetching token metrics counts...")
            fast_metric_count = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast"),
                timeout=5
            )
            
            slow_metric_count = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow"),
                timeout=5
            )
            
            metric_count = max(fast_metric_count, slow_metric_count)  # Use the larger count
            
            # Matcher metrics
            matched_count = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(*) FROM matched_trades"),
                timeout=5
            )
            
            # Get the latest swap time to understand data freshness
            print("Fetching latest swap time...")
            latest_swap_time = await asyncio.wait_for(
                conn.fetchval("SELECT MAX(block_time) FROM raw_swaps"),
                timeout=5
            )
            
            data_age = None
            if latest_swap_time:
                # Convert to timezone-aware for comparison
                db_now = await asyncio.wait_for(conn.fetchval("SELECT NOW()"), timeout=5)
                data_age = db_now.replace(tzinfo=None) - latest_swap_time
            
            # Track if we're showing historical data
            is_historical = False
            
            # Get time-based statistics - use simple timestamp comparison without timezone conversion
            print("Fetching time-based statistics...")
            stats_1m = await asyncio.wait_for(conn.fetchrow("""
                SELECT 
                    COUNT(*) as swaps,
                    COUNT(DISTINCT wallet) as unique_wallets,
                    COUNT(DISTINCT token_mint) as unique_tokens,
                    SUM(CASE WHEN side = 'buy' THEN 1 ELSE 0 END) as buys,
                    SUM(CASE WHEN side = 'sell' THEN 1 ELSE 0 END) as sells
                FROM raw_swaps 
                WHERE block_time > NOW() - INTERVAL '1 minute'
            """), timeout=5)
            
            # Check if we have live data in the 1-minute window
            live_1m_count = stats_1m['swaps']
            
            print("Fetching 5-minute statistics...")
            stats_5m = await asyncio.wait_for(conn.fetchrow("""
                SELECT 
                    COUNT(*) as swaps,
                    COUNT(DISTINCT wallet) as unique_wallets,
                    COUNT(DISTINCT token_mint) as unique_tokens,
                    AVG(price_in_sol) as avg_price_sol
                FROM raw_swaps 
                WHERE block_time > NOW() - INTERVAL '5 minutes'
            """), timeout=5)
            
            print("Fetching 1-hour statistics...")
            stats_1h = await asyncio.wait_for(conn.fetchrow("""
                SELECT 
                    COUNT(*) as swaps,
                    COUNT(DISTINCT wallet) as unique_wallets,
                    COUNT(DISTINCT token_mint) as unique_tokens
                FROM raw_swaps 
                WHERE block_time > NOW() - INTERVAL '1 hour'
            """), timeout=5)
            
            # If no recent data, get historical stats
            if stats_1m['swaps'] == 0:
                is_historical = True
                print("No recent data, fetching historical 1-minute stats...")
                # Get stats from the last available data
                stats_last_1m = await asyncio.wait_for(conn.fetchrow("""
                    SELECT 
                        COUNT(*) as swaps,
                        COUNT(DISTINCT wallet) as unique_wallets,
                        COUNT(DISTINCT token_mint) as unique_tokens,
                        SUM(CASE WHEN side = 'buy' THEN 1 ELSE 0 END) as buys,
                        SUM(CASE WHEN side = 'sell' THEN 1 ELSE 0 END) as sells,
                        MIN(block_time) as start_time,
                        MAX(block_time) as end_time
                    FROM raw_swaps 
                    WHERE block_time > (SELECT MAX(block_time) - INTERVAL '1 minute' FROM raw_swaps)
                """), timeout=5)
                stats_1m = stats_last_1m
            
            if stats_5m['swaps'] == 0:
                print("No recent data, fetching historical 5-minute stats...")
                stats_last_5m = await asyncio.wait_for(conn.fetchrow("""
                    SELECT 
                        COUNT(*) as swaps,
                        COUNT(DISTINCT wallet) as unique_wallets,
                        COUNT(DISTINCT token_mint) as unique_tokens,
                        AVG(price_in_sol) as avg_price_sol
                    FROM raw_swaps 
                    WHERE block_time > (SELECT MAX(block_time) - INTERVAL '5 minutes' FROM raw_swaps)
                """), timeout=5)
                stats_5m = stats_last_5m
            
            if stats_1h['swaps'] == 0:
                print("No recent data, fetching historical 1-hour stats...")
                stats_last_1h = await asyncio.wait_for(conn.fetchrow("""
                    SELECT 
                        COUNT(*) as swaps,
                        COUNT(DISTINCT wallet) as unique_wallets,
                        COUNT(DISTINCT token_mint) as unique_tokens
                    FROM raw_swaps 
                    WHERE block_time > (SELECT MAX(block_time) - INTERVAL '1 hour' FROM raw_swaps)
                """), timeout=5)
                stats_1h = stats_last_1h
            
            # Get recent trades statistics
            print("Fetching recent trades statistics...")
            recent_trades = await asyncio.wait_for(conn.fetch("""
                SELECT 
                    roi_class,
                    COUNT(*) as count,
                    AVG(roi_pct) as avg_roi,
                    MIN(roi_pct) as min_roi,
                    MAX(roi_pct) as max_roi
                FROM matched_trades 
                WHERE buy_time > NOW() - INTERVAL '1 hour'
                GROUP BY roi_class
                ORDER BY roi_class
            """), timeout=5)
            
            # If no recent trades, get historical
            if not recent_trades:
                print("No recent trades, fetching historical trade stats...")
                recent_trades = await asyncio.wait_for(conn.fetch("""
                    SELECT 
                        roi_class,
                        COUNT(*) as count,
                        AVG(roi_pct) as avg_roi,
                        MIN(roi_pct) as min_roi,
                        MAX(roi_pct) as max_roi
                    FROM matched_trades 
                    WHERE buy_time > (SELECT MAX(buy_time) - INTERVAL '1 hour' FROM matched_trades)
                    GROUP BY roi_class
                    ORDER BY roi_class
                """), timeout=5)
            
            # Get all-time trades statistics
            print("Fetching all-time trade statistics...")
            all_time_trades = await asyncio.wait_for(conn.fetch("""
                SELECT 
                    roi_class,
                    COUNT(*) as count,
                    AVG(roi_pct) as avg_roi,
                    MIN(roi_pct) as min_roi,
                    MAX(roi_pct) as max_roi,
                    STDDEV(roi_pct) as stddev_roi
                FROM matched_trades 
                GROUP BY roi_class
                ORDER BY roi_class
            """), timeout=5)
            
            # Get top tokens by activity
            print("Fetching top tokens by activity...")
            top_tokens = await asyncio.wait_for(conn.fetch("""
                SELECT 
                    token_mint,
                    COUNT(*) as swap_count,
                    SUM(CASE WHEN side = 'buy' THEN 1 ELSE 0 END) as buys,
                    SUM(CASE WHEN side = 'sell' THEN 1 ELSE 0 END) as sells,
                    AVG(price_in_sol) as avg_price
                FROM raw_swaps 
                WHERE block_time > NOW() - INTERVAL '5 minutes'
                GROUP BY token_mint
                ORDER BY swap_count DESC
                LIMIT 5
            """), timeout=5)
            
            # If no recent activity, get historical top tokens
            if not top_tokens:
                print("No recent token activity, fetching historical top tokens...")
                top_tokens = await asyncio.wait_for(conn.fetch("""
                    SELECT 
                        token_mint,
                        COUNT(*) as swap_count,
                        SUM(CASE WHEN side = 'buy' THEN 1 ELSE 0 END) as buys,
                        SUM(CASE WHEN side = 'sell' THEN 1 ELSE 0 END) as sells,
                        AVG(price_in_sol) as avg_price
                    FROM raw_swaps 
                    WHERE block_time > (SELECT MAX(block_time) - INTERVAL '5 minutes' FROM raw_swaps)
                    GROUP BY token_mint
                    ORDER BY swap_count DESC
                    LIMIT 5
                """), timeout=5)
            
            # Get latest entries with more detail
            print("Fetching latest swaps...")
            latest_swaps = await asyncio.wait_for(conn.fetch(
                """SELECT sig, block_time, wallet, token_mint, side, price_in_sol, 
                          token_delta, sol_delta
                   FROM raw_swaps 
                   ORDER BY block_time DESC 
                   LIMIT 10"""
            ), timeout=5)
            
            print("Fetching latest metrics...")
            latest_metrics = await asyncio.wait_for(conn.fetch(
                """SELECT f.token_mint, f.ts, f.price, f.volume_m5,
                          f.buys_per_min, f.rsi14, f.trend5m,
                          s.liquidity, s.buyers_total_log
                   FROM token_metrics_fast f
                   LEFT JOIN token_metrics_slow s ON s.token_mint = f.token_mint
                   ORDER BY f.ts DESC 
                   LIMIT 5"""
            ), timeout=5)
            
            print("Fetching latest trades...")
            latest_trades = await asyncio.wait_for(conn.fetch(
                """SELECT wallet, token_mint, buy_time, sell_time, 
                          roi_pct, roi_class, buy_sig, sell_sig
                   FROM matched_trades 
                   ORDER BY buy_time DESC 
                   LIMIT 5"""
            ), timeout=5)
            
            # Get program distribution
            print("Fetching program distribution...")
            program_dist = await asyncio.wait_for(conn.fetch("""
                SELECT program, COUNT(*) as count
                FROM raw_swaps
                WHERE block_time > NOW() - INTERVAL '1 hour'
                GROUP BY program
                ORDER BY count DESC
            """), timeout=5)
            
            # If no recent, get historical
            if not program_dist:
                program_dist = await asyncio.wait_for(conn.fetch("""
                    SELECT program, COUNT(*) as count
                    FROM raw_swaps
                    WHERE block_time > (SELECT MAX(block_time) - INTERVAL '1 hour' FROM raw_swaps)
                    GROUP BY program
                    ORDER BY count DESC
                """), timeout=5)
            
            # For simplified mode, use basic data quality metrics instead of complex queries
            data_quality = None
            duration_dist = []
            
            if simplified:
                print("Using simplified data quality metrics...")
                # Basic data quality metrics with simpler queries
                data_quality = {
                    'total_trades': matched_count,
                    'unique_traders': await asyncio.wait_for(
                        conn.fetchval("SELECT COUNT(DISTINCT wallet) FROM matched_trades"),
                        timeout=3
                    ),
                    'avg_hold_minutes': await asyncio.wait_for(
                        conn.fetchval("SELECT AVG(EXTRACT(EPOCH FROM (sell_time - buy_time))/60) FROM matched_trades LIMIT 1000"),
                        timeout=3
                    ),
                    'min_hold_seconds': 0, 
                    'max_hold_hours': 0,
                    'open_positions': 0,
                    'total_tokens_seen': distinct_tokens,
                    'tokens_with_fast_metrics': fast_metric_count,
                    'tokens_with_slow_metrics': slow_metric_count,
                    'total_buys': await asyncio.wait_for(
                        conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE side = 'buy'"),
                        timeout=3
                    ),
                    'total_sells': await asyncio.wait_for(
                        conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE side = 'sell'"),
                        timeout=3
                    ),
                    'all_time_avg_roi': await asyncio.wait_for(
                        conn.fetchval("SELECT AVG(roi_pct) FROM matched_trades"),
                        timeout=3
                    ),
                    'profitable_trades': await asyncio.wait_for(
                        conn.fetchval("SELECT COUNT(*) FROM matched_trades WHERE roi_pct > 0"),
                        timeout=3
                    ),
                    'best_trade': await asyncio.wait_for(
                        conn.fetchval("SELECT MAX(roi_pct) FROM matched_trades"),
                        timeout=3
                    ),
                    'worst_trade': await asyncio.wait_for(
                        conn.fetchval("SELECT MIN(roi_pct) FROM matched_trades"),
                        timeout=3
                    ),
                    'trades_with_full_features': await asyncio.wait_for(
                        conn.fetchval("""
                            SELECT COUNT(DISTINCT mt.id) FROM matched_trades mt 
                            WHERE EXISTS (SELECT 1 FROM token_metrics_fast f WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time) 
                            AND EXISTS (SELECT 1 FROM token_metrics_slow s WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time)
                        """),
                        timeout=3
                    ),
                    'ml_ready_last_hour': 0,
                    'clean_data_start_time': await asyncio.wait_for(
                        conn.fetchval("SELECT MIN(ts) FROM token_metrics_fast"),
                        timeout=3
                    )
                }
                print(f"[DEBUG] trades_with_full_features (simplified): {data_quality['trades_with_full_features']}")
                
                # Simple duration distribution
                duration_counts = await asyncio.wait_for(
                    conn.fetch("""
                        SELECT 
                            CASE 
                                WHEN EXTRACT(EPOCH FROM (sell_time - buy_time)) < 60 THEN '< 1 min'
                                WHEN EXTRACT(EPOCH FROM (sell_time - buy_time)) < 300 THEN '1-5 min'
                                WHEN EXTRACT(EPOCH FROM (sell_time - buy_time)) < 900 THEN '5-15 min'
                                WHEN EXTRACT(EPOCH FROM (sell_time - buy_time)) < 3600 THEN '15-60 min'
                                ELSE '> 1 hour'
                            END as duration_bucket,
                            COUNT(*) as count
                        FROM matched_trades
                        GROUP BY duration_bucket
                        LIMIT 10
                    """),
                    timeout=3
                )
                
                for row in duration_counts:
                    duration_dist.append({
                        'duration_bucket': row['duration_bucket'],
                        'count': row['count'],
                        'avg_roi': 0  # Simplified, don't calculate avg ROI
                    })
            else:
                # NEW: Get data quality metrics
                print("Fetching data quality metrics...")
                data_quality = await asyncio.wait_for(conn.fetchrow("""
                    SELECT 
                        -- Trade matching quality
                        (SELECT COUNT(*) FROM matched_trades) as total_trades,
                        (SELECT COUNT(DISTINCT wallet) FROM matched_trades) as unique_traders,
                        (SELECT AVG(EXTRACT(EPOCH FROM (sell_time - buy_time))/60) FROM matched_trades) as avg_hold_minutes,
                        (SELECT MIN(EXTRACT(EPOCH FROM (sell_time - buy_time))) FROM matched_trades) as min_hold_seconds,
                        (SELECT MAX(EXTRACT(EPOCH FROM (sell_time - buy_time))/3600) FROM matched_trades) as max_hold_hours,
                        -- Open positions
                        (SELECT COUNT(*) FROM raw_swaps WHERE side = 'buy' AND sig NOT IN (SELECT buy_sig FROM matched_trades)) as open_positions,
                        -- Token metrics coverage
                        (SELECT COUNT(DISTINCT token_mint) FROM raw_swaps) as total_tokens_seen,
                        (SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast) as tokens_with_fast_metrics,
                        (SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow) as tokens_with_slow_metrics,
                        -- Match rate
                        (SELECT COUNT(*) FROM raw_swaps WHERE side = 'buy') as total_buys,
                        (SELECT COUNT(*) FROM raw_swaps WHERE side = 'sell') as total_sells,
                        -- All-time performance
                        (SELECT AVG(roi_pct) FROM matched_trades) as all_time_avg_roi,
                        (SELECT COUNT(*) FROM matched_trades WHERE roi_pct > 0) as profitable_trades,
                        (SELECT MAX(roi_pct) FROM matched_trades) as best_trade,
                        (SELECT MIN(roi_pct) FROM matched_trades) as worst_trade,
                        -- NEW: Trades with full feature data
                        (SELECT COUNT(DISTINCT mt.id) 
                         FROM matched_trades mt
                         WHERE EXISTS (
                             SELECT 1 FROM token_metrics_fast f 
                             WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
                         ) AND EXISTS (
                             SELECT 1 FROM token_metrics_slow s
                             WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
                         )) as trades_with_full_features,
                        -- NEW: ML-ready trades growth rate
                        (SELECT COUNT(DISTINCT mt.id) 
                         FROM matched_trades mt
                         WHERE EXISTS (
                             SELECT 1 FROM token_metrics_fast f 
                             WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
                         ) AND EXISTS (
                             SELECT 1 FROM token_metrics_slow s
                             WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
                         ) AND mt.buy_time > NOW() - INTERVAL '1 hour') as ml_ready_last_hour,
                        -- When did we start collecting clean data
                        (SELECT MIN(ts) FROM token_metrics_fast) as clean_data_start_time
                """), timeout=10)
                print(f"[DEBUG] trades_with_full_features: {data_quality['trades_with_full_features']}")
                
                # NEW: Get trade duration distribution
                print("Fetching trade duration distribution...")
                duration_dist = await asyncio.wait_for(conn.fetch("""
                    WITH trade_durations AS (
                        SELECT 
                            roi_pct,
                            EXTRACT(EPOCH FROM (sell_time - buy_time)) as duration_seconds
                        FROM matched_trades
                    )
                    SELECT 
                        CASE 
                            WHEN duration_seconds < 60 THEN '< 1 min'
                            WHEN duration_seconds < 300 THEN '1-5 min'
                            WHEN duration_seconds < 900 THEN '5-15 min'
                            WHEN duration_seconds < 3600 THEN '15-60 min'
                            ELSE '> 1 hour'
                        END as duration_bucket,
                        COUNT(*) as count,
                        AVG(roi_pct) as avg_roi
                    FROM trade_durations
                    GROUP BY duration_bucket
                    ORDER BY 
                        MIN(CASE 
                            WHEN duration_seconds < 60 THEN 1
                            WHEN duration_seconds < 300 THEN 2
                            WHEN duration_seconds < 900 THEN 3
                            WHEN duration_seconds < 3600 THEN 4
                            ELSE 5
                        END)
                """), timeout=10)
            
            print("Closing database connection...")
            await conn.close()
            
            total_time = time.time() - start_time
            print(f"Stats collection completed in {total_time:.2f} seconds")
            
            return {
                'counts': {
                    'swaps': swap_count,
                    'trades': matched_count,
                    'tokens': metric_count
                },
                'time_stats': {
                    '1m': stats_1m,
                    '5m': stats_5m,
                    '1h': stats_1h
                },
                'recent_trades': recent_trades,
                'all_time_trades': all_time_trades,
                'top_tokens': top_tokens,
                'latest': {
                    'swaps': latest_swaps,
                    'metrics': latest_metrics,
                    'trades': latest_trades
                },
                'program_dist': program_dist,
                'data_age': data_age,
                'latest_swap_time': latest_swap_time,
                'is_historical': is_historical,
                'live_1m_count': live_1m_count,
                'data_quality': data_quality,
                'duration_dist': duration_dist
            }
            
        except asyncio.TimeoutError as e:
            print(f"Timeout error: {e}")
            return {'error': f"Database operation timed out after 10s. Try running 'ANALYZE' on the database tables."}
        except Exception as e:
            print(f"Error in get_stats: {e}")
            return {'error': str(e)}
        finally:
            # Ensure connection is closed
            if conn and not conn.is_closed():
                try:
                    await conn.close()
                    print("Connection closed in finally block")
                except Exception as e:
                    print(f"Error closing connection: {e}")
    
    def create_display(self, stats):
        """Create the display layout"""
        if 'error' in stats:
            return Panel(f"[red]Error: {stats['error']}[/red]", title="Connection Error")
        
        # Create main layout
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main"),
            Layout(name="data_quality", size=8),
            Layout(name="footer", size=4)
        )
        
        # Header with data freshness indicator
        header_text = f"[bold cyan]Crypto One FT Activity Monitor[/bold cyan] - "
        header_text += f"[dim]{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/dim]"
        
        # Only show warning if we're actually showing historical data
        if stats.get('is_historical') and stats.get('data_age'):
            age_minutes = stats['data_age'].total_seconds() / 60
            header_text += f"\n[yellow]⚠️  Data is {age_minutes:.0f} minutes old (last: {stats['latest_swap_time'].strftime('%H:%M:%S')})[/yellow]"
        
        layout["header"].update(Panel(header_text, box=box.ROUNDED))
        
        # Main content split into columns
        main_layout = Layout()
        main_layout.split_row(
            Layout(name="left", ratio=1),
            Layout(name="center", ratio=1),
            Layout(name="right", ratio=1)
        )
        
        # Left column - Time-based statistics
        time_stats_table = Table(title="Activity by Time", box=box.ROUNDED)
        time_stats_table.add_column("Period", style="cyan")
        time_stats_table.add_column("Swaps", style="yellow")
        time_stats_table.add_column("Wallets", style="green")
        time_stats_table.add_column("Tokens", style="blue")
        time_stats_table.add_column("Buy/Sell", style="magenta")
        
        # Add historical indicator only if we're actually showing historical data
        historical_indicator = " [dim](historical)[/dim]" if stats.get('is_historical') else ""
        
        if stats['time_stats']['1m']:
            s1m = stats['time_stats']['1m']
            time_stats_table.add_row(
                f"1 min{historical_indicator}", 
                str(s1m['swaps']), 
                str(s1m['unique_wallets']),
                str(s1m['unique_tokens']),
                f"{s1m['buys'] or 0}/{s1m['sells'] or 0}"
            )
        
        if stats['time_stats']['5m']:
            s5m = stats['time_stats']['5m']
            time_stats_table.add_row(
                f"5 min{historical_indicator}", 
                str(s5m['swaps']), 
                str(s5m['unique_wallets']),
                str(s5m['unique_tokens']),
                f"Avg: {s5m['avg_price_sol']:.6f} SOL" if s5m['avg_price_sol'] else "-"
            )
        
        if stats['time_stats']['1h']:
            s1h = stats['time_stats']['1h']
            time_stats_table.add_row(
                f"1 hour{historical_indicator}", 
                str(s1h['swaps']), 
                str(s1h['unique_wallets']),
                str(s1h['unique_tokens']),
                "-"
            )
        
        # Add totals
        time_stats_table.add_section()
        time_stats_table.add_row(
            "[bold]Total[/bold]",
            f"[bold]{stats['counts']['swaps']}[/bold]",
            "-",
            f"[bold]{stats['counts']['tokens']}[/bold]",
            f"Trades: [bold]{stats['counts']['trades']}[/bold]"
        )
        
        # Trade performance - All Time
        all_time_perf_table = Table(title="Trade Performance (All Time)", box=box.ROUNDED)
        all_time_perf_table.add_column("Class", style="cyan")
        all_time_perf_table.add_column("Count", style="yellow")
        all_time_perf_table.add_column("Avg ROI", style="green")
        all_time_perf_table.add_column("Range", style="blue")
        all_time_perf_table.add_column("StdDev", style="magenta")
        
        # Add all-time stats
        roi_classes = {0: "Loss", 1: "Neutral", 2: "Profit"}
        total_all_time = 0
        for trade in stats['all_time_trades']:
            roi_color = "red" if trade['roi_class'] == 0 else "yellow" if trade['roi_class'] == 1 else "green"
            all_time_perf_table.add_row(
                f"[{roi_color}]{roi_classes[trade['roi_class']]}[/{roi_color}]",
                str(trade['count']),
                f"{trade['avg_roi']:.2f}%",
                f"{trade['min_roi']:.1f}% to {trade['max_roi']:.1f}%",
                f"±{trade['stddev_roi']:.2f}%" if trade['stddev_roi'] else "N/A"
            )
            total_all_time += trade['count']
        
        # Add summary row
        if total_all_time > 0:
            all_time_perf_table.add_section()
            # Calculate win rate
            profit_count = sum(t['count'] for t in stats['all_time_trades'] if t['roi_class'] == 2)
            win_rate = (profit_count / total_all_time * 100) if total_all_time > 0 else 0
            all_time_perf_table.add_row(
                "[bold]Total[/bold]",
                f"[bold]{total_all_time}[/bold]",
                f"Win Rate:",
                f"[bold green]{win_rate:.1f}%[/bold green]",
                ""
            )
        
        left_content = [time_stats_table, all_time_perf_table]
        
        # Center column - Top tokens
        top_tokens_table = Table(title="Top Tokens (5m)", box=box.ROUNDED)
        top_tokens_table.add_column("Token", style="cyan", max_width=20)
        top_tokens_table.add_column("Swaps", style="yellow")
        top_tokens_table.add_column("B/S", style="green")
        top_tokens_table.add_column("Avg Price", style="blue")
        
        for token in stats['top_tokens'][:5]:
            top_tokens_table.add_row(
                token['token_mint'][:16] + "...",
                str(token['swap_count']),
                f"{token['buys']}/{token['sells']}",
                f"{token['avg_price']:.8f}" if token['avg_price'] else "-"
            )
        
        # Program distribution
        prog_dist_table = Table(title="Program Distribution", box=box.ROUNDED)
        prog_dist_table.add_column("Program", style="cyan")
        prog_dist_table.add_column("Count", style="yellow")
        prog_dist_table.add_column("Percent", style="green")
        
        total_prog = sum(p['count'] for p in stats['program_dist'])
        for prog in stats['program_dist']:
            percent = (prog['count'] / total_prog * 100) if total_prog > 0 else 0
            prog_dist_table.add_row(
                prog['program'] or "Unknown",
                str(prog['count']),
                f"{percent:.1f}%"
            )
        
        center_content = [top_tokens_table, prog_dist_table]
        
        # Right column - Latest activity
        latest_content = []
        
        # Latest swaps
        if stats['latest']['swaps']:
            swap_lines = ["[bold]Recent Swaps:[/bold]"]
            for swap in stats['latest']['swaps'][:5]:
                time_str = swap['block_time'].strftime('%H:%M:%S')
                side_color = "green" if swap['side'] == 'buy' else "red"
                swap_lines.append(
                    f"  {time_str} [{side_color}]{swap['side'].upper()}[/{side_color}] "
                    f"{abs(swap['token_delta']):.2f} @ {swap['price_in_sol']:.6f}"
                )
            latest_content.append("\n".join(swap_lines))
        
        # Latest trades
        if stats['latest']['trades']:
            trade_lines = ["[bold]Recent Matched Trades:[/bold]"]
            for trade in stats['latest']['trades'][:3]:
                duration_seconds = (trade['sell_time'] - trade['buy_time']).total_seconds()
                # Format duration based on length
                if duration_seconds < 60:
                    duration_str = f"{duration_seconds:.0f}s"
                elif duration_seconds < 3600:
                    duration_str = f"{duration_seconds/60:.1f}m"
                else:
                    duration_str = f"{duration_seconds/3600:.1f}h"
                
                roi_color = "red" if trade['roi_class'] == 0 else "yellow" if trade['roi_class'] == 1 else "green"
                trade_lines.append(
                    f"  [{roi_color}]{trade['roi_pct']:+.2f}%[/{roi_color}] "
                    f"in {duration_str} - {trade['token_mint'][:12]}..."
                )
            latest_content.append("\n".join(trade_lines))
        
        right_content = "\n\n".join(latest_content)
        
        # Update layouts
        from rich.console import Group
        main_layout["left"].update(Panel(Group(*left_content), title="Statistics", box=box.ROUNDED))
        main_layout["center"].update(Panel(Group(*center_content), title="Token Activity", box=box.ROUNDED))
        main_layout["right"].update(Panel(right_content, title="Live Feed", box=box.ROUNDED))
        
        layout["main"].update(main_layout)
        
        # NEW: Data Quality Section
        quality_layout = Layout()
        quality_layout.split_row(
            Layout(name="quality_left", ratio=1),
            Layout(name="quality_right", ratio=1)
        )
        
        # Data quality metrics table
        dq = stats['data_quality']
        quality_table = Table(title="Data Quality Metrics", box=box.ROUNDED)
        quality_table.add_column("Metric", style="cyan")
        quality_table.add_column("Value", style="yellow")
        quality_table.add_column("Status", style="green")
        
        # Calculate match rate
        match_rate = (dq['total_trades'] / dq['total_buys'] * 100) if dq['total_buys'] > 0 else 0
        match_status = "[green]Good[/green]" if match_rate > 5 else "[yellow]Building[/yellow]" if match_rate > 1 else "[red]Low[/red]"
        
        # Calculate metrics coverage
        metrics_coverage = (dq['tokens_with_fast_metrics'] / dq['total_tokens_seen'] * 100) if dq['total_tokens_seen'] > 0 else 0
        metrics_status = "[green]Good[/green]" if metrics_coverage > 80 else "[yellow]Fair[/yellow]" if metrics_coverage > 50 else "[red]Low[/red]"
        
        # Calculate feature completeness
        feature_completeness = (dq['trades_with_full_features'] / dq['total_trades'] * 100) if dq['total_trades'] > 0 else 0
        feature_status = "[green]Good[/green]" if feature_completeness > 50 else "[yellow]Building[/yellow]" if feature_completeness > 10 else "[red]Low[/red]"
        
        quality_table.add_row("Match Rate", f"{match_rate:.1f}%", match_status)
        quality_table.add_row("Open Positions", str(dq['open_positions']), "[dim]Buys without sells[/dim]")
        quality_table.add_row("Unique Traders", str(dq['unique_traders']), "[green]Active[/green]")
        quality_table.add_row("Token Coverage", f"{metrics_coverage:.1f}%", metrics_status)
        quality_table.add_row("[bold]ML-Ready Trades[/bold]", f"{dq['trades_with_full_features']}/{dq['total_trades']} ({feature_completeness:.1f}%)", feature_status)
        quality_table.add_row("Avg Hold Time", f"{dq['avg_hold_minutes']:.1f} min" if dq['avg_hold_minutes'] else "N/A", "[green]Realistic[/green]")
        quality_table.add_row("Hold Range", f"{dq['min_hold_seconds']:.0f}s - {dq['max_hold_hours']:.1f}h" if dq['min_hold_seconds'] else "N/A", "[green]Normal[/green]")
        
        # Add section separator
        quality_table.add_section()
        
        # Add all-time performance stats
        profit_rate = (dq['profitable_trades'] / dq['total_trades'] * 100) if dq['total_trades'] > 0 else 0
        profit_status = "[green]Good[/green]" if profit_rate > 50 else "[yellow]Fair[/yellow]" if profit_rate > 40 else "[red]Poor[/red]"
        
        quality_table.add_row("[bold]All-Time Performance[/bold]", "", "")
        quality_table.add_row("Average ROI", f"{dq['all_time_avg_roi']:.2f}%" if dq['all_time_avg_roi'] else "N/A", 
                            "[green]Positive[/green]" if dq['all_time_avg_roi'] and dq['all_time_avg_roi'] > 0 else "[red]Negative[/red]")
        quality_table.add_row("Profit Rate", f"{profit_rate:.1f}%", profit_status)
        quality_table.add_row("Best Trade", f"{dq['best_trade']:.1f}%" if dq['best_trade'] else "N/A", "[green]Peak[/green]")
        quality_table.add_row("Worst Trade", f"{dq['worst_trade']:.1f}%" if dq['worst_trade'] else "N/A", "[red]Valley[/red]")
        
        # Duration distribution table
        duration_table = Table(title="Trade Duration Distribution", box=box.ROUNDED)
        duration_table.add_column("Duration", style="cyan")
        duration_table.add_column("Count", style="yellow")
        duration_table.add_column("Avg ROI", style="green")
        
        for dur in stats['duration_dist']:
            roi_color = "red" if dur['avg_roi'] < 0 else "green"
            duration_table.add_row(
                dur['duration_bucket'],
                str(dur['count']),
                f"[{roi_color}]{dur['avg_roi']:.2f}%[/{roi_color}]" if dur['avg_roi'] else "N/A"
            )
        
        quality_layout["quality_left"].update(quality_table)
        quality_layout["quality_right"].update(duration_table)
        
        layout["data_quality"].update(Panel(quality_layout, title="[bold]Data Integrity[/bold]", box=box.ROUNDED))
        
        # Footer with swap rate and status
        swap_rate = stats['time_stats']['1m']['swaps'] if stats['time_stats']['1m'] else 0
        
        # Get ML-ready trades info
        ml_ready_trades = stats['data_quality']['trades_with_full_features']
        total_trades = stats['data_quality']['total_trades']
        ml_ready_pct = (ml_ready_trades / total_trades * 100) if total_trades > 0 else 0
        
        # Calculate ETA to 100k ML-ready trades
        eta_text = ""
        ml_ready_last_hour = stats['data_quality'].get('ml_ready_last_hour', 0)
        clean_data_start = stats['data_quality'].get('clean_data_start_time')
        
        if ml_ready_trades > 0 and clean_data_start:
            # Calculate time since clean data collection started
            time_elapsed = (datetime.now() - clean_data_start.replace(tzinfo=None)).total_seconds() / 3600  # hours
            
            if time_elapsed > 0.1:  # At least 6 minutes of data
                # Use recent rate if available, otherwise use overall rate
                if ml_ready_last_hour > 10:  # Use last hour rate if we have enough data
                    rate_per_hour = ml_ready_last_hour
                else:
                    rate_per_hour = ml_ready_trades / time_elapsed
                
                if rate_per_hour > 0:
                    remaining_trades = 100000 - ml_ready_trades
                    hours_to_100k = remaining_trades / rate_per_hour
                    
                    if hours_to_100k < 24:
                        eta_text = f" | ETA: {hours_to_100k:.1f}h"
                    elif hours_to_100k < 168:  # Less than a week
                        days = hours_to_100k / 24
                        eta_text = f" | ETA: {days:.1f}d"
                    else:
                        weeks = hours_to_100k / 168
                        eta_text = f" | ETA: {weeks:.1f}w"
        
        # Determine if we have live data based on actual live query results
        if stats.get('live_1m_count', 0) > 0:
            status_text = f"[bold green]Live Feed - {stats['live_1m_count']} swaps/min[/bold green]"
        elif stats.get('is_historical'):
            status_text = f"[bold yellow]Historical Data - No Live Feed[/bold yellow]"
        else:
            status_text = f"[bold green]Swap Rate: {swap_rate} swaps/min[/bold green]"
        
        # Color code ML-ready status
        if ml_ready_pct > 10:
            ml_ready_color = "green"
        elif ml_ready_pct > 5:
            ml_ready_color = "yellow"
        else:
            ml_ready_color = "red"
        
        layout["footer"].update(Panel(
            f"{status_text} | "
            f"[bold {ml_ready_color}]ML-Ready: {ml_ready_trades:,}/100,000 trades ({ml_ready_pct:.1f}%){eta_text}[/bold {ml_ready_color}] | "
            f"Total Swaps: {stats['counts']['swaps']:,} | "
            f"Press Ctrl+C to exit",
            box=box.ROUNDED
        ))
        
        return layout
    
    async def run(self):
        """Run the monitor"""
        console.print(Panel.fit(
            "[bold cyan]Starting Activity Monitor[/bold cyan]\n"
            "[dim]Press Ctrl+C to stop[/dim]",
            box=box.ROUNDED
        ))
        
        with Live(console=console, refresh_per_second=0.5) as live:
            while True:
                try:
                    # Set a global timeout for the get_stats operation
                    try:
                        print("Getting stats...")
                        stats_task = asyncio.create_task(self.get_stats(simplified=True))  # Use simplified mode
                        stats = await asyncio.wait_for(stats_task, timeout=30)
                        print("Stats retrieved successfully")
                    except asyncio.TimeoutError:
                        print("Global timeout getting stats (30s)")
                        stats = {'error': "Timed out after 30 seconds. Database may be slow or overloaded."}
                    except Exception as e:
                        print(f"Error getting stats: {e}")
                        stats = {'error': str(e)}
                    
                    # Create and update display even if there was an error (will show error panel)
                    try:
                        print("Creating display...")
                        display = self.create_display(stats)
                        live.update(display)
                        print("Display updated")
                    except Exception as e:
                        print(f"Error creating display: {e}")
                        live.update(Panel(f"[red]Error creating display: {e}[/red]"))
                    
                    # Use a shorter sleep interval when there are errors
                    if 'error' in stats:
                        await asyncio.sleep(5)
                    else:
                        await asyncio.sleep(2)  # Update every 2 seconds
                        
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"Unexpected error in monitor loop: {e}")
                    live.update(Panel(f"[red]Unexpected error: {e}[/red]"))
                    await asyncio.sleep(5)


class SimpleStatusMonitor:
    """A simplified monitor that quickly checks database status and prints basic info"""
    
    def __init__(self):
        self.db_host = "localhost"
        self.db_port = 5433
    
    async def check_and_print_status(self):
        """Run a quick check of database status and print basic stats"""
        print("Crypto One FT - Quick Status Check")
        print("=" * 40)
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 40)
        
        conn = None
        try:
            # Connect with short timeout
            print("Connecting to database...")
            print("[DEBUG] Connecting to DB:", os.getenv("POSTGRES_DB", "crypto_one"))
            conn = await asyncio.wait_for(
                asyncpg.connect(
                    host=self.db_host,
                    port=self.db_port,
                    user=os.getenv("POSTGRES_USER", "crypto"),
                    password=os.getenv("POSTGRES_PASSWORD", "crypto"),
                    database=os.getenv("POSTGRES_DB", "crypto_one"),
                    timeout=3
                ),
                timeout=5
            )
            print("Connected to database ✓")
            
            # Quick count checks with short timeouts
            swap_count = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(*) FROM raw_swaps"),
                timeout=3
            )
            print(f"Raw swaps: {swap_count:,}")
            
            trades_count = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(*) FROM matched_trades"),
                timeout=3
            )
            print(f"Matched trades: {trades_count:,}")
            
            fast_metrics = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast"),
                timeout=3
            )
            print(f"Tokens with fast metrics: {fast_metrics:,}")
            
            slow_metrics = await asyncio.wait_for(
                conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow"),
                timeout=3
            )
            print(f"Tokens with slow metrics: {slow_metrics:,}")
            
            # Get ML-ready trades count
            ml_ready = await asyncio.wait_for(
                conn.fetchval("""
                    SELECT COUNT(DISTINCT mt.id) 
                    FROM matched_trades mt
                    WHERE EXISTS (
                        SELECT 1 FROM token_metrics_fast f 
                        WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
                    ) AND EXISTS (
                        SELECT 1 FROM token_metrics_slow s
                        WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
                    )
                """),
                timeout=3
            )
            print(f"ML-ready trades: {ml_ready:,}")
            
            # Quick check of recent activity
            recent_swaps = await asyncio.wait_for(
                conn.fetchval(
                    "SELECT COUNT(*) FROM raw_swaps WHERE block_time > NOW() - INTERVAL '1 minute'"
                ),
                timeout=3
            )
            print(f"Recent swaps (1min): {recent_swaps}")
            
            print("-" * 40)
            print("✓ Database checks complete")
            print("✓ If all checks passed, you can run the full monitor")
            
        except asyncio.TimeoutError:
            print("❌ Error: Database operation timed out")
            print("Try running ANALYZE on your database tables")
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        finally:
            if conn and not conn.is_closed():
                await conn.close()
                print("Connection closed")
            print("-" * 40)


async def main():
    """Run the activity monitor"""
    load_dotenv()
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Crypto One FT Activity Monitor")
    parser.add_argument('--simple', '-s', action='store_true', 
                      help='Run simple status check instead of full monitor')
    args = parser.parse_args()
    
    try:
        # Set up basic logging to console
        import logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        if args.simple:
            # Run simple status check
            monitor = SimpleStatusMonitor()
            await monitor.check_and_print_status()
        else:
            # Run full monitor
            monitor = ActivityMonitor()
            await monitor.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Monitor stopped by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Fatal error: {e}[/red]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]Monitor stopped[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Fatal error: {e}[/red]") 