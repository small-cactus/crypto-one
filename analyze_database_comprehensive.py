#!/usr/bin/env python3
"""
Comprehensive Database Analysis Script
Analyzes the entire crypto pipeline database to identify:
- Data inconsistencies
- Old/stale data that can be pruned  
- Pipeline bottlenecks
- Quality issues
- Cleanup recommendations
"""

import asyncio
import asyncpg
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box
from rich.columns import Columns
from rich.rule import Rule
from datetime import datetime, timedelta
import sys

# Database connection
DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

console = Console()

class DatabaseAnalyzer:
    def __init__(self):
        self.conn = None
        self.tables_info = {}
        self.issues = []
        self.recommendations = []
        
    async def connect(self):
        """Connect to database"""
        try:
            self.conn = await asyncpg.connect(DB_URL)
            console.print("✅ [green]Connected to database successfully[/green]")
            return True
        except Exception as e:
            console.print(f"❌ [red]Failed to connect to database: {e}[/red]")
            return False
    
    async def analyze_table_sizes(self):
        """Analyze all table sizes and row counts"""
        console.print("\n[bold blue]📊 TABLE SIZE ANALYSIS[/bold blue]")
        
        # Get all tables
        tables = await self.conn.fetch("""
            SELECT schemaname, tablename, 
                   pg_size_pretty(pg_total_relation_size(schemaname||'.'||tablename)) as size,
                   pg_total_relation_size(schemaname||'.'||tablename) as size_bytes
            FROM pg_tables 
            WHERE schemaname = 'public'
            ORDER BY pg_total_relation_size(schemaname||'.'||tablename) DESC;
        """)
        
        table_display = Table(title="Database Tables", box=box.ROUNDED)
        table_display.add_column("Table", style="cyan")
        table_display.add_column("Rows", style="green", justify="right")
        table_display.add_column("Size", style="yellow", justify="right")
        table_display.add_column("Status", style="magenta")
        
        total_size_bytes = 0
        for table in tables:
            table_name = table['tablename']
            size = table['size']
            size_bytes = table['size_bytes']
            total_size_bytes += size_bytes
            
            # Get row count
            try:
                row_count = await self.conn.fetchval(f"SELECT COUNT(*) FROM {table_name}")
                self.tables_info[table_name] = {
                    'rows': row_count,
                    'size': size,
                    'size_bytes': size_bytes
                }
                
                # Determine status
                if table_name in ['raw_swaps', 'matched_trades', 'tokens']:
                    status = "🟢 Core"
                elif table_name.endswith('_queue'):
                    status = "🟡 Queue"
                elif table_name.endswith('_instances'):
                    status = "🔵 System"
                else:
                    status = "⚪ Other"
                    
                table_display.add_row(table_name, f"{row_count:,}", size, status)
                
            except Exception as e:
                table_display.add_row(table_name, "ERROR", size, "❌ Error")
                self.issues.append(f"Cannot count rows in {table_name}: {e}")
        
        console.print(table_display)
        console.print(f"\n[bold green]Total Database Size: {total_size_bytes / (1024**3):.2f} GB[/bold green]")
    
    async def analyze_raw_swaps_quality(self):
        """Deep analysis of raw_swaps table quality"""
        console.print("\n[bold blue]🔍 RAW_SWAPS DATA QUALITY ANALYSIS[/bold blue]")
        
        # Basic stats
        stats = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) as total_swaps,
                COUNT(*) FILTER (WHERE roi_24h IS NOT NULL) as labeled_swaps,
                COUNT(*) FILTER (WHERE roi_24h IS NULL) as unlabeled_swaps,
                COUNT(*) FILTER (WHERE roi_24h = 0.0) as zero_roi_swaps,
                COUNT(*) FILTER (WHERE swap_type IS NOT NULL) as typed_swaps,
                COUNT(*) FILTER (WHERE price_in_sol IS NOT NULL) as priced_swaps,
                COUNT(*) FILTER (WHERE last_attempt IS NOT NULL) as attempted_swaps,
                MIN(block_time) as oldest_swap,
                MAX(block_time) as newest_swap,
                MIN(last_attempt) as oldest_attempt,
                MAX(last_attempt) as newest_attempt
            FROM raw_swaps;
        """)
        
        # Time-based analysis
        time_analysis = await self.conn.fetch("""
            SELECT 
                DATE(block_time) as date,
                COUNT(*) as swaps_created,
                COUNT(*) FILTER (WHERE roi_24h IS NOT NULL) as swaps_labeled,
                COUNT(*) FILTER (WHERE last_attempt >= block_time + INTERVAL '1 day') as delayed_processing
            FROM raw_swaps 
            WHERE block_time >= NOW() - INTERVAL '7 days'
            GROUP BY DATE(block_time)
            ORDER BY date DESC;
        """)
        
        # Quality issues
        quality_issues = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) FILTER (WHERE swap_type IS NULL AND roi_24h IS NOT NULL) as labeled_but_no_type,
                COUNT(*) FILTER (WHERE price_in_sol IS NULL AND roi_24h IS NOT NULL) as labeled_but_no_price,
                COUNT(*) FILTER (WHERE price_in_sol <= 0 AND roi_24h IS NOT NULL) as labeled_invalid_price,
                COUNT(*) FILTER (WHERE roi_24h < -1.0 OR roi_24h > 100.0) as invalid_roi,
                COUNT(*) FILTER (WHERE last_attempt < block_time) as attempt_before_creation,
                COUNT(*) FILTER (WHERE analysis_source IS NULL AND roi_24h IS NOT NULL) as labeled_no_source
            FROM raw_swaps;
        """)
        
        # Display results
        quality_table = Table(title="Raw Swaps Quality Analysis", box=box.ROUNDED)
        quality_table.add_column("Metric", style="cyan")
        quality_table.add_column("Count", style="green", justify="right")
        quality_table.add_column("Percentage", style="yellow", justify="right")
        quality_table.add_column("Status", style="magenta")
        
        total = stats['total_swaps']
        
        # Add quality metrics
        metrics = [
            ("Total Swaps", stats['total_swaps'], 100.0, "📊"),
            ("ROI Labeled", stats['labeled_swaps'], stats['labeled_swaps']/total*100 if total else 0, "✅" if stats['labeled_swaps']/total > 0.03 else "⚠️"),
            ("Unlabeled", stats['unlabeled_swaps'], stats['unlabeled_swaps']/total*100 if total else 0, "🔴"),
            ("Zero ROI", stats['zero_roi_swaps'], stats['zero_roi_swaps']/total*100 if total else 0, "⚪"),
            ("Typed", stats['typed_swaps'], stats['typed_swaps']/total*100 if total else 0, "🟢"),
            ("Priced", stats['priced_swaps'], stats['priced_swaps']/total*100 if total else 0, "💰"),
            ("Attempted", stats['attempted_swaps'], stats['attempted_swaps']/total*100 if total else 0, "🔄"),
        ]
        
        for metric, count, percentage, status in metrics:
            quality_table.add_row(metric, f"{count:,}", f"{percentage:.2f}%", status)
        
        console.print(quality_table)
        
        # Quality issues table
        if any(quality_issues.values()):
            issues_table = Table(title="Data Quality Issues Found", box=box.ROUNDED, border_style="red")
            issues_table.add_column("Issue", style="red")
            issues_table.add_column("Count", style="yellow", justify="right")
            issues_table.add_column("Impact", style="magenta")
            
            issue_checks = [
                ("Labeled but no swap type", quality_issues['labeled_but_no_type'], "Medium"),
                ("Labeled but no price", quality_issues['labeled_but_no_price'], "High"),
                ("Invalid price (≤0)", quality_issues['labeled_invalid_price'], "High"),
                ("Invalid ROI (<-1 or >100)", quality_issues['invalid_roi'], "High"),
                ("Attempt before creation", quality_issues['attempt_before_creation'], "Medium"),
                ("Labeled but no source", quality_issues['labeled_no_source'], "Low"),
            ]
            
            for issue, count, impact in issue_checks:
                if count > 0:
                    issues_table.add_row(issue, f"{count:,}", impact)
                    self.issues.append(f"{issue}: {count:,} records")
            
            if issues_table.row_count > 0:
                console.print(issues_table)
        
        # Time analysis
        if time_analysis:
            time_table = Table(title="Recent Activity (Last 7 Days)", box=box.ROUNDED)
            time_table.add_column("Date", style="cyan")
            time_table.add_column("Created", style="green", justify="right")
            time_table.add_column("Labeled", style="blue", justify="right")
            time_table.add_column("Label Rate", style="yellow", justify="right")
            time_table.add_column("Delayed", style="red", justify="right")
            
            for row in time_analysis:
                label_rate = (row['swaps_labeled'] / row['swaps_created'] * 100) if row['swaps_created'] else 0
                time_table.add_row(
                    str(row['date']),
                    f"{row['swaps_created']:,}",
                    f"{row['swaps_labeled']:,}",
                    f"{label_rate:.1f}%",
                    f"{row['delayed_processing']:,}"
                )
            
            console.print(time_table)
    
    async def analyze_pairing_bottlenecks(self):
        """Analyze why pairing is inefficient"""
        console.print("\n[bold blue]🔗 PAIRING BOTTLENECK ANALYSIS[/bold blue]")
        
        # Wallet/token pair analysis
        pairing_stats = await self.conn.fetchrow("""
            WITH wallet_token_pairs AS (
                SELECT wallet_pk, mint_out,
                       COUNT(*) as total_swaps,
                       COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                       COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells,
                       COUNT(*) FILTER (WHERE swap_type = 'buy') as total_buys,
                       COUNT(*) FILTER (WHERE swap_type = 'sell') as total_sells,
                       MIN(block_time) as first_swap,
                       MAX(block_time) as last_swap
                FROM raw_swaps
                GROUP BY wallet_pk, mint_out
            )
            SELECT 
                COUNT(*) as total_wallet_token_pairs,
                COUNT(*) FILTER (WHERE labeled_buys > 0 AND labeled_sells > 0) as fully_pairable,
                COUNT(*) FILTER (WHERE labeled_buys > 0 AND labeled_sells = 0) as buy_only,
                COUNT(*) FILTER (WHERE labeled_buys = 0 AND labeled_sells > 0) as sell_only,
                COUNT(*) FILTER (WHERE labeled_buys = 0 AND labeled_sells = 0) as no_labels,
                COUNT(*) FILTER (WHERE total_buys > 0 AND total_sells > 0) as has_both_types,
                AVG(total_swaps) as avg_swaps_per_pair,
                AVG(EXTRACT(EPOCH FROM (last_swap - first_swap))/3600) as avg_activity_duration_hours
            FROM wallet_token_pairs;
        """)
        
        # Top wallet/token pairs by activity
        top_pairs = await self.conn.fetch("""
            WITH wallet_token_pairs AS (
                SELECT wallet_pk, mint_out,
                       COUNT(*) as total_swaps,
                       COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                       COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells,
                       MIN(block_time) as first_swap,
                       MAX(block_time) as last_swap
                FROM raw_swaps
                GROUP BY wallet_pk, mint_out
            )
            SELECT 
                LEFT(wallet_pk, 8) || '...' as wallet_short,
                LEFT(mint_out, 8) || '...' as token_short,
                total_swaps,
                labeled_buys,
                labeled_sells,
                CASE 
                    WHEN labeled_buys > 0 AND labeled_sells > 0 THEN '✅ Pairable'
                    WHEN labeled_buys > 0 THEN '🟢 Buy-only'
                    WHEN labeled_sells > 0 THEN '🔴 Sell-only'
                    ELSE '⚪ No labels'
                END as status,
                EXTRACT(EPOCH FROM (last_swap - first_swap))/3600 as duration_hours
            FROM wallet_token_pairs
            ORDER BY total_swaps DESC
            LIMIT 20;
        """)
        
        # Display pairing stats
        pairing_table = Table(title="Pairing Efficiency Analysis", box=box.ROUNDED)
        pairing_table.add_column("Metric", style="cyan")
        pairing_table.add_column("Count", style="green", justify="right")
        pairing_table.add_column("Percentage", style="yellow", justify="right")
        
        total_pairs = pairing_stats['total_wallet_token_pairs']
        
        pairing_metrics = [
            ("Total Wallet/Token Pairs", pairing_stats['total_wallet_token_pairs'], 100.0),
            ("Fully Pairable", pairing_stats['fully_pairable'], pairing_stats['fully_pairable']/total_pairs*100 if total_pairs else 0),
            ("Buy-Only", pairing_stats['buy_only'], pairing_stats['buy_only']/total_pairs*100 if total_pairs else 0),
            ("Sell-Only", pairing_stats['sell_only'], pairing_stats['sell_only']/total_pairs*100 if total_pairs else 0),
            ("No Labels", pairing_stats['no_labels'], pairing_stats['no_labels']/total_pairs*100 if total_pairs else 0),
            ("Has Both Buy/Sell Types", pairing_stats['has_both_types'], pairing_stats['has_both_types']/total_pairs*100 if total_pairs else 0),
        ]
        
        for metric, count, percentage in pairing_metrics:
            pairing_table.add_row(metric, f"{count:,}", f"{percentage:.1f}%")
        
        # Add summary stats
        pairing_table.add_row("", "", "")
        pairing_table.add_row("Avg Swaps per Pair", f"{pairing_stats['avg_swaps_per_pair']:.1f}", "")
        pairing_table.add_row("Avg Activity Duration", f"{pairing_stats['avg_activity_duration_hours']:.1f}h", "")
        
        console.print(pairing_table)
        
        # Top pairs table
        top_pairs_table = Table(title="Top 20 Most Active Wallet/Token Pairs", box=box.ROUNDED)
        top_pairs_table.add_column("Wallet", style="cyan")
        top_pairs_table.add_column("Token", style="green")
        top_pairs_table.add_column("Total", style="yellow", justify="right")
        top_pairs_table.add_column("Buys", style="blue", justify="right")
        top_pairs_table.add_column("Sells", style="red", justify="right")
        top_pairs_table.add_column("Status", style="magenta")
        top_pairs_table.add_column("Duration", style="white", justify="right")
        
        for pair in top_pairs:
            duration_str = f"{pair['duration_hours']:.1f}h" if pair['duration_hours'] else "0h"
            top_pairs_table.add_row(
                pair['wallet_short'],
                pair['token_short'],
                f"{pair['total_swaps']:,}",
                f"{pair['labeled_buys']:,}",
                f"{pair['labeled_sells']:,}",
                pair['status'],
                duration_str
            )
        
        console.print(top_pairs_table)
        
        # Add pairing efficiency recommendation
        pairable_pct = pairing_stats['fully_pairable']/total_pairs*100 if total_pairs else 0
        if pairable_pct < 10:
            self.recommendations.append(f"LOW PAIRING EFFICIENCY: Only {pairable_pct:.1f}% of wallet/token pairs are pairable. Most wallets trade in one direction only.")
    
    async def analyze_old_data(self):
        """Identify old/stale data that can be pruned"""
        console.print("\n[bold blue]🗑️ OLD DATA ANALYSIS & CLEANUP OPPORTUNITIES[/bold blue]")
        
        # Old data analysis
        old_data = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) FILTER (WHERE block_time < NOW() - INTERVAL '30 days') as swaps_older_30d,
                COUNT(*) FILTER (WHERE block_time < NOW() - INTERVAL '7 days') as swaps_older_7d,
                COUNT(*) FILTER (WHERE last_attempt < NOW() - INTERVAL '7 days' AND roi_24h IS NULL) as stale_unlabeled,
                COUNT(*) FILTER (WHERE last_attempt < NOW() - INTERVAL '1 day' AND roi_24h IS NULL) as recent_unlabeled,
                COUNT(*) FILTER (WHERE roi_24h = 0.0 AND last_attempt < NOW() - INTERVAL '3 days') as old_zero_roi
            FROM raw_swaps;
        """)
        
        # Matched trades staleness
        matched_trades_stats = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) as total_matched_trades,
                MAX(created_at) as latest_match,
                MIN(created_at) as earliest_match,
                COUNT(*) FILTER (WHERE created_at < NOW() - INTERVAL '7 days') as matches_older_7d
            FROM matched_trades;
        """)
        
        # System tables cleanup opportunities
        system_cleanup = await self.conn.fetchrow("""
            SELECT 
                (SELECT COUNT(*) FROM crawler_instances WHERE last_heartbeat < NOW() - INTERVAL '1 hour') as stale_crawlers,
                (SELECT COUNT(*) FROM price_worker_instances WHERE last_heartbeat < NOW() - INTERVAL '1 hour') as stale_workers,
                (SELECT COUNT(*) FROM price_monitoring WHERE added_at < NOW() - INTERVAL '7 days') as old_monitoring,
                (SELECT COUNT(*) FROM skipped_mints) as total_skipped_mints
            ;
        """)
        
        # Display old data analysis
        cleanup_table = Table(title="Data Age & Cleanup Opportunities", box=box.ROUNDED)
        cleanup_table.add_column("Data Category", style="cyan")
        cleanup_table.add_column("Count", style="yellow", justify="right")
        cleanup_table.add_column("Cleanup Recommendation", style="green")
        cleanup_table.add_column("Priority", style="magenta")
        
        cleanup_items = [
            ("Swaps older than 30 days", old_data['swaps_older_30d'], "Consider archiving if not needed for analysis", "Low"),
            ("Swaps older than 7 days", old_data['swaps_older_7d'], "Review labeling completeness", "Medium"),
            ("Stale unlabeled (>7d)", old_data['stale_unlabeled'], "Mark as failed or retry with new strategy", "High"),
            ("Recent unlabeled (>1d)", old_data['recent_unlabeled'], "Check why labeling failed", "High"),
            ("Old zero ROI (>3d)", old_data['old_zero_roi'], "Consider removing if confirmed unpairable", "Medium"),
            ("Old matched trades", matched_trades_stats['matches_older_7d'], "Review if still relevant to current system", "Medium"),
            ("Stale crawler instances", system_cleanup['stale_crawlers'], "Clean up dead crawler records", "Low"),
            ("Stale worker instances", system_cleanup['stale_workers'], "Clean up dead worker records", "Low"),
            ("Old monitoring data", system_cleanup['old_monitoring'], "Archive old monitoring records", "Low"),
            ("Skipped mints", system_cleanup['total_skipped_mints'], "Review and clean up old skipped mints", "Low"),
        ]
        
        for category, count, recommendation, priority in cleanup_items:
            if count > 0:
                priority_emoji = "🔴" if priority == "High" else "🟡" if priority == "Medium" else "🟢"
                cleanup_table.add_row(category, f"{count:,}", recommendation, f"{priority_emoji} {priority}")
                
                if priority == "High" and count > 1000:
                    self.recommendations.append(f"HIGH PRIORITY CLEANUP: {category} has {count:,} records - {recommendation}")
        
        console.print(cleanup_table)
        
        # Matched trades analysis
        if matched_trades_stats['total_matched_trades'] > 0:
            console.print(f"\n[bold yellow]📚 MATCHED TRADES STATUS[/bold yellow]")
            console.print(f"Total records: {matched_trades_stats['total_matched_trades']:,}")
            console.print(f"Latest match: {matched_trades_stats['latest_match']}")
            console.print(f"Earliest match: {matched_trades_stats['earliest_match']}")
            
            if matched_trades_stats['latest_match']:
                import datetime
                latest = matched_trades_stats['latest_match']
                if isinstance(latest, str):
                    latest = datetime.datetime.fromisoformat(latest.replace('Z', '+00:00'))
                age_hours = (datetime.datetime.now(datetime.timezone.utc) - latest).total_seconds() / 3600
                
                if age_hours > 24:
                    console.print(f"[red]⚠️ Matched trades table is {age_hours:.1f} hours old - appears to be using old system[/red]")
                    self.recommendations.append(f"STALE MATCHED TRADES: Table is {age_hours:.1f} hours old, current system uses roi_24h labeling in raw_swaps")
    
    async def generate_cleanup_sql(self):
        """Generate SQL commands for cleanup operations"""
        console.print("\n[bold blue]🧹 CLEANUP SQL COMMANDS[/bold blue]")
        
        cleanup_commands = [
            ("-- Clean up stale crawler instances (not pinged in 1+ hours)",
             "DELETE FROM crawler_instances WHERE last_heartbeat < NOW() - INTERVAL '1 hour';"),
            
            ("-- Clean up stale worker instances (not pinged in 1+ hours)",
             "DELETE FROM price_worker_instances WHERE last_heartbeat < NOW() - INTERVAL '1 hour';"),
            
            ("-- Archive old monitoring data (older than 7 days)",
             "DELETE FROM price_monitoring WHERE added_at < NOW() - INTERVAL '7 days';"),
            
            ("-- Mark very old unlabeled swaps as failed (older than 14 days)",
             """UPDATE raw_swaps 
                SET analysis_source = 'failed_too_old' 
                WHERE roi_24h IS NULL 
                  AND last_attempt < NOW() - INTERVAL '14 days'
                  AND analysis_source IS NULL;"""),
            
            ("-- Clean up old zero ROI records that are likely unpairable (older than 7 days)",
             """DELETE FROM raw_swaps 
                WHERE roi_24h = 0.0 
                  AND last_attempt < NOW() - INTERVAL '7 days'
                  AND analysis_source = 'failed_unpairable';"""),
            
            ("-- [CAREFUL] Archive very old swaps to separate table (older than 60 days)",
             """-- First create archive table:
                CREATE TABLE IF NOT EXISTS raw_swaps_archive AS SELECT * FROM raw_swaps WHERE 1=0;
                
                -- Move old data:
                INSERT INTO raw_swaps_archive 
                SELECT * FROM raw_swaps WHERE block_time < NOW() - INTERVAL '60 days';
                
                -- Delete from main table:
                DELETE FROM raw_swaps WHERE block_time < NOW() - INTERVAL '60 days';"""),
        ]
        
        for description, sql in cleanup_commands:
            console.print(f"[green]{description}[/green]")
            console.print(f"[white]{sql}[/white]")
            console.print()
    
    async def generate_summary_report(self):
        """Generate final summary and recommendations"""
        console.print("\n[bold blue]📋 ANALYSIS SUMMARY & RECOMMENDATIONS[/bold blue]")
        
        # Summary panel
        summary_stats = {
            'total_tables': len(self.tables_info),
            'total_issues': len(self.issues),
            'total_recommendations': len(self.recommendations),
            'largest_table': max(self.tables_info.items(), key=lambda x: x[1]['rows']) if self.tables_info else None
        }
        
        summary_table = Table(title="Database Health Summary", box=box.ROUNDED)
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="green")
        summary_table.add_column("Status", style="magenta")
        
        summary_table.add_row("Total Tables Analyzed", f"{summary_stats['total_tables']}", "📊")
        summary_table.add_row("Issues Found", f"{summary_stats['total_issues']}", "⚠️" if summary_stats['total_issues'] > 0 else "✅")
        summary_table.add_row("Recommendations", f"{summary_stats['total_recommendations']}", "💡")
        
        if summary_stats['largest_table']:
            table_name, table_info = summary_stats['largest_table']
            summary_table.add_row("Largest Table", f"{table_name} ({table_info['rows']:,} rows)", "📈")
        
        console.print(summary_table)
        
        # Issues found
        if self.issues:
            console.print("\n[bold red]⚠️ ISSUES FOUND:[/bold red]")
            for i, issue in enumerate(self.issues, 1):
                console.print(f"  {i}. {issue}")
        
        # Recommendations
        if self.recommendations:
            console.print("\n[bold green]💡 RECOMMENDATIONS:[/bold green]")
            for i, rec in enumerate(self.recommendations, 1):
                console.print(f"  {i}. {rec}")
        
        # Next steps
        console.print("\n[bold blue]🚀 NEXT STEPS:[/bold blue]")
        console.print("1. Review and implement high-priority cleanup operations")
        console.print("2. Investigate pairing bottlenecks to improve efficiency") 
        console.print("3. Consider archiving old data to improve performance")
        console.print("4. Monitor data quality metrics regularly")
        console.print("5. Update labeling strategy for better pairing rates")
    
    async def close(self):
        """Close database connection"""
        if self.conn:
            await self.conn.close()
            console.print("✅ [green]Database connection closed[/green]")

async def main():
    """Main analysis function"""
    console.print("[bold blue]🔍 COMPREHENSIVE DATABASE ANALYSIS STARTING...[/bold blue]")
    console.print(f"Analysis started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    analyzer = DatabaseAnalyzer()
    
    try:
        # Connect to database
        if not await analyzer.connect():
            return
        
        # Run all analyses
        await analyzer.analyze_table_sizes()
        await analyzer.analyze_raw_swaps_quality()
        await analyzer.analyze_pairing_bottlenecks()
        await analyzer.analyze_old_data()
        await analyzer.generate_cleanup_sql()
        await analyzer.generate_summary_report()
        
        console.print(f"\n[bold green]✅ Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/bold green]")
        
    except Exception as e:
        console.print(f"[bold red]❌ Analysis failed: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
    
    finally:
        await analyzer.close()

if __name__ == "__main__":
    asyncio.run(main()) 