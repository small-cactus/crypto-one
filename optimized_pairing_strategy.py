#!/usr/bin/env python3
"""
Optimized Pairing Strategy Implementation
Implements the improved strategies identified in our analysis:
1. Batch more annotation before pairing
2. Focus on high-potential pairs
3. Archive old hopeless data
4. Prioritize recent, actionable data
"""

import asyncio
import asyncpg
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich import box
import time

# Database connection
DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

console = Console()

class OptimizedPairingStrategy:
    def __init__(self):
        self.conn = None
        
    async def connect(self):
        """Connect to database"""
        self.conn = await asyncpg.connect(DB_URL)
        console.print("✅ [green]Connected to database[/green]")
    
    async def close(self):
        """Close database connection"""
        if self.conn:
            await self.conn.close()
            console.print("✅ [green]Database connection closed[/green]")

    async def analyze_current_state(self):
        """Analyze current state and potential"""
        console.print("\n[bold blue]📊 ANALYZING CURRENT STATE[/bold blue]")
        
        current_stats = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) as total_swaps,
                COUNT(*) FILTER (WHERE roi_24h IS NOT NULL) as clean_labeled,
                COUNT(*) FILTER (WHERE last_attempt IS NULL) as never_attempted,
                COUNT(*) FILTER (WHERE block_time >= NOW() - INTERVAL '7 days') as recent_swaps,
                COUNT(*) FILTER (WHERE block_time < NOW() - INTERVAL '30 days') as old_swaps
            FROM raw_swaps;
        """)
        
        pairing_potential = await self.conn.fetchrow("""
            WITH wallet_token_pairs AS (
                SELECT 
                    wallet_pk, mint_out,
                    COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                    COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells,
                    COUNT(*) FILTER (WHERE swap_type = 'buy') as total_buys,
                    COUNT(*) FILTER (WHERE swap_type = 'sell') as total_sells
                FROM raw_swaps
                GROUP BY wallet_pk, mint_out
            )
            SELECT 
                COUNT(*) FILTER (WHERE labeled_buys > 0 AND labeled_sells > 0) as ready_to_pair,
                COUNT(*) FILTER (WHERE (labeled_buys > 0 OR labeled_sells > 0) AND total_buys > 0 AND total_sells > 0) as high_potential,
                COUNT(*) FILTER (WHERE total_buys > 0 AND total_sells > 0) as has_both_types
            FROM wallet_token_pairs;
        """)
        
        # Display current state
        state_table = Table(title="Current Database State", box=box.ROUNDED, border_style="blue")
        state_table.add_column("Metric", style="cyan")
        state_table.add_column("Count", style="green", justify="right")
        state_table.add_column("Percentage", style="yellow", justify="right")
        state_table.add_column("Priority", style="magenta")
        
        total = current_stats['total_swaps']
        
        state_table.add_row("Total Swaps", f"{current_stats['total_swaps']:,}", "100.0%", "📊 Info")
        state_table.add_row("Clean Labeled", f"{current_stats['clean_labeled']:,}", f"{current_stats['clean_labeled']/total*100:.2f}%", "✅ Good")
        state_table.add_row("Never Attempted", f"{current_stats['never_attempted']:,}", f"{current_stats['never_attempted']/total*100:.1f}%", "🎯 High Priority")
        state_table.add_row("Recent (<7 days)", f"{current_stats['recent_swaps']:,}", f"{current_stats['recent_swaps']/total*100:.1f}%", "🚀 Focus Here")
        state_table.add_row("Old (>30 days)", f"{current_stats['old_swaps']:,}", f"{current_stats['old_swaps']/total*100:.1f}%", "🗑️ Archive")
        
        console.print(state_table)
        
        # Display pairing potential
        potential_table = Table(title="Pairing Potential", box=box.ROUNDED, border_style="green")
        potential_table.add_column("Category", style="cyan")
        potential_table.add_column("Count", style="green", justify="right")
        potential_table.add_column("Action", style="yellow")
        
        potential_table.add_row("🎯 Ready to Pair Now", f"{pairing_potential['ready_to_pair']:,}", "Run pairing immediately")
        potential_table.add_row("⭐ High Potential Pairs", f"{pairing_potential['high_potential']:,}", "Focus annotation here")
        potential_table.add_row("🔄 Has Both Types", f"{pairing_potential['has_both_types']:,}", "Long-term targets")
        
        console.print(potential_table)
        
        return current_stats, pairing_potential

    async def strategy_1_archive_old_data(self, dry_run=True):
        """Strategy 1: Archive old hopeless data"""
        console.print("\n[bold blue]🗑️ STRATEGY 1: Archive Old Data[/bold blue]")
        
        if dry_run:
            console.print("[yellow]DRY RUN - No data will be modified[/yellow]")
        
        # Find old data candidates for archiving
        archive_candidates = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) FILTER (WHERE block_time < NOW() - INTERVAL '60 days' AND roi_24h IS NULL) as very_old_unlabeled,
                COUNT(*) FILTER (WHERE block_time < NOW() - INTERVAL '30 days' AND roi_24h IS NULL AND last_attempt < NOW() - INTERVAL '14 days') as old_failed
            FROM raw_swaps;
        """)
        
        archive_table = Table(title="Archive Candidates", box=box.ROUNDED, border_style="yellow")
        archive_table.add_column("Category", style="cyan")
        archive_table.add_column("Count", style="yellow", justify="right")
        archive_table.add_column("Action", style="green")
        
        archive_table.add_row("Very Old Unlabeled (>60 days)", f"{archive_candidates['very_old_unlabeled']:,}", "Move to archive table")
        archive_table.add_row("Old Failed (>30 days, failed >14 days ago)", f"{archive_candidates['old_failed']:,}", "Mark as permanently failed")
        
        console.print(archive_table)
        
        if not dry_run and (archive_candidates['very_old_unlabeled'] > 0 or archive_candidates['old_failed'] > 0):
            confirm = input("\n⚠️ Proceed with archiving? (y/N): ").strip().lower()
            if confirm == 'y':
                # Archive very old data
                if archive_candidates['very_old_unlabeled'] > 0:
                    await self.conn.execute("""
                        CREATE TABLE IF NOT EXISTS raw_swaps_archive AS 
                        SELECT * FROM raw_swaps WHERE 1=0;
                    """)
                    
                    archived = await self.conn.execute("""
                        INSERT INTO raw_swaps_archive 
                        SELECT * FROM raw_swaps 
                        WHERE block_time < NOW() - INTERVAL '60 days' AND roi_24h IS NULL;
                    """)
                    
                    deleted = await self.conn.execute("""
                        DELETE FROM raw_swaps 
                        WHERE block_time < NOW() - INTERVAL '60 days' AND roi_24h IS NULL;
                    """)
                    
                    console.print(f"✅ [green]Archived {archived.split()[-1]} very old records[/green]")
                
                # Mark old failed as permanently failed
                if archive_candidates['old_failed'] > 0:
                    marked = await self.conn.execute("""
                        UPDATE raw_swaps 
                        SET analysis_source = 'failed_too_old_permanent'
                        WHERE block_time < NOW() - INTERVAL '30 days' 
                          AND roi_24h IS NULL 
                          AND last_attempt < NOW() - INTERVAL '14 days';
                    """)
                    
                    console.print(f"✅ [green]Marked {marked.split()[-1]} old records as permanently failed[/green]")
            else:
                console.print("❌ [yellow]Archiving cancelled[/yellow]")
        
        return archive_candidates

    async def strategy_2_prioritize_high_potential(self):
        """Strategy 2: Identify and prioritize high-potential pairs"""
        console.print("\n[bold blue]🎯 STRATEGY 2: Prioritize High-Potential Pairs[/bold blue]")
        
        # Find high-potential wallet/token pairs for focused annotation
        high_potential_pairs = await self.conn.fetch("""
            WITH wallet_token_analysis AS (
                SELECT 
                    wallet_pk, mint_out,
                    COUNT(*) as total_swaps,
                    COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                    COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells,
                    COUNT(*) FILTER (WHERE swap_type = 'buy') as total_buys,
                    COUNT(*) FILTER (WHERE swap_type = 'sell') as total_sells,
                    COUNT(*) FILTER (WHERE roi_24h IS NULL AND swap_type IS NOT NULL) as unlabeled_typed,
                    MAX(block_time) as latest_activity
                FROM raw_swaps
                GROUP BY wallet_pk, mint_out
                HAVING COUNT(*) FILTER (WHERE swap_type = 'buy') > 0 
                   AND COUNT(*) FILTER (WHERE swap_type = 'sell') > 0
            ),
            prioritized AS (
                SELECT *,
                    CASE 
                        WHEN labeled_buys > 0 AND labeled_sells > 0 THEN 1000
                        WHEN (labeled_buys > 0 OR labeled_sells > 0) AND unlabeled_typed > 0 THEN 500
                        WHEN unlabeled_typed > 0 THEN 100
                        ELSE 10
                    END as priority_score
                FROM wallet_token_analysis
            )
            SELECT 
                LEFT(wallet_pk, 8) || '...' as wallet,
                LEFT(mint_out, 8) || '...' as token,
                total_swaps,
                labeled_buys,
                labeled_sells,
                unlabeled_typed,
                priority_score,
                latest_activity,
                CASE 
                    WHEN labeled_buys > 0 AND labeled_sells > 0 THEN '🎯 Ready to Pair'
                    WHEN (labeled_buys > 0 OR labeled_sells > 0) AND unlabeled_typed > 0 THEN '⚡ Need More Labels'
                    WHEN unlabeled_typed > 0 THEN '🔄 Has Typed Data'
                    ELSE '⚪ Low Priority'
                END as status
            FROM prioritized
            ORDER BY priority_score DESC, total_swaps DESC
            LIMIT 20;
        """)
        
        # Display high-potential pairs
        if high_potential_pairs:
            potential_table = Table(title="Top 20 High-Potential Pairs for Focused Work", box=box.ROUNDED, border_style="green")
            potential_table.add_column("Wallet", style="cyan")
            potential_table.add_column("Token", style="blue")
            potential_table.add_column("Total", style="yellow", justify="right")
            potential_table.add_column("L.Buys", style="green", justify="right")
            potential_table.add_column("L.Sells", style="red", justify="right")
            potential_table.add_column("Unlabeled", style="orange1", justify="right")
            potential_table.add_column("Priority", style="magenta", justify="right")
            potential_table.add_column("Status", style="white")
            
            for pair in high_potential_pairs:
                potential_table.add_row(
                    pair['wallet'],
                    pair['token'],
                    str(pair['total_swaps']),
                    str(pair['labeled_buys']),
                    str(pair['labeled_sells']),
                    str(pair['unlabeled_typed']),
                    str(pair['priority_score']),
                    pair['status']
                )
            
            console.print(potential_table)
        
        return high_potential_pairs

    async def strategy_3_batch_annotation_targets(self):
        """Strategy 3: Identify best targets for batch annotation"""
        console.print("\n[bold blue]🚀 STRATEGY 3: Batch Annotation Targets[/bold blue]")
        
        # Find best candidates for batch annotation
        annotation_targets = await self.conn.fetchrow("""
            SELECT 
                COUNT(*) FILTER (WHERE roi_24h IS NULL AND swap_type IS NOT NULL AND block_time >= NOW() - INTERVAL '7 days') as recent_typed_unlabeled,
                COUNT(*) FILTER (WHERE roi_24h IS NULL AND last_attempt IS NULL AND block_time >= NOW() - INTERVAL '30 days') as recent_never_attempted,
                COUNT(*) FILTER (WHERE analysis_source LIKE 'failed%' AND block_time >= NOW() - INTERVAL '7 days') as recent_failed
            FROM raw_swaps;
        """)
        
        # Get sample of best annotation targets
        sample_targets = await self.conn.fetch("""
            SELECT 
                LEFT(wallet_pk, 8) || '...' as wallet,
                LEFT(mint_out, 8) || '...' as token,
                swap_type,
                block_time,
                analysis_source,
                CASE 
                    WHEN last_attempt IS NULL THEN '🎯 Never Tried'
                    WHEN analysis_source LIKE 'failed%' THEN '🔄 Retry'
                    ELSE '⚪ Other'
                END as target_type
            FROM raw_swaps
            WHERE roi_24h IS NULL 
              AND block_time >= NOW() - INTERVAL '7 days'
              AND (last_attempt IS NULL OR analysis_source LIKE 'failed%')
            ORDER BY block_time DESC
            LIMIT 10;
        """)
        
        # Display annotation targets
        targets_table = Table(title="Batch Annotation Targets", box=box.ROUNDED, border_style="blue")
        targets_table.add_column("Category", style="cyan")
        targets_table.add_column("Count", style="green", justify="right")
        targets_table.add_column("Priority", style="yellow")
        
        targets_table.add_row("Recent Typed Unlabeled (<7 days)", f"{annotation_targets['recent_typed_unlabeled']:,}", "🎯 Highest")
        targets_table.add_row("Recent Never Attempted (<30 days)", f"{annotation_targets['recent_never_attempted']:,}", "🚀 High")
        targets_table.add_row("Recent Failed (<7 days)", f"{annotation_targets['recent_failed']:,}", "🔄 Medium")
        
        console.print(targets_table)
        
        # Show sample targets
        if sample_targets:
            sample_table = Table(title="Sample Annotation Targets", box=box.ROUNDED, border_style="cyan")
            sample_table.add_column("Wallet", style="cyan")
            sample_table.add_column("Token", style="blue")
            sample_table.add_column("Type", style="yellow")
            sample_table.add_column("Date", style="green")
            sample_table.add_column("Source", style="magenta")
            sample_table.add_column("Target Type", style="white")
            
            for target in sample_targets:
                sample_table.add_row(
                    target['wallet'],
                    target['token'],
                    target['swap_type'] or 'NULL',
                    str(target['block_time'].date()) if target['block_time'] else 'NULL',
                    target['analysis_source'] or 'NULL',
                    target['target_type']
                )
            
            console.print(sample_table)
        
        return annotation_targets

    async def generate_optimization_recommendations(self):
        """Generate specific optimization recommendations"""
        console.print("\n[bold blue]💡 OPTIMIZATION RECOMMENDATIONS[/bold blue]")
        
        recommendations = """
[bold green]IMMEDIATE ACTIONS (Next 24 Hours):[/bold green]

1. 🎯 [bold]Focus on 508 Ready-to-Pair Records[/bold]
   - Run pairing algorithm on current clean data
   - Should generate immediate results

2. 🚀 [bold]Batch Annotate Recent Data[/bold]
   - Target recent never-attempted records first
   - Aim for 10,000+ annotations before next pairing attempt
   - Focus on last 7 days of data

3. 🔧 [bold]Fix Worker Strategy[/bold]
   - Change from alternating small batches to: 
     * Phase 1: Annotate 50,000+ records
     * Phase 2: Run comprehensive pairing
     * Repeat cycle

[bold yellow]MEDIUM TERM (Next Week):[/bold yellow]

4. 🗑️ [bold]Archive Old Data[/bold]
   - Move 60+ day old unlabeled records to archive
   - Reduces database size and improves performance
   - Focus processing on actionable recent data

5. ⭐ [bold]Prioritize High-Potential Pairs[/bold]
   - Target wallet/token combinations with existing activity
   - Skip pairs with no trading history
   - Weight by volume and recency

[bold cyan]LONG TERM (Next Month):[/bold cyan]

6. 🔄 [bold]Implement Flexible Pairing[/bold]
   - Allow time-window matching (same day)
   - Accept partial matches
   - Use statistical modeling for incomplete data

7. 📊 [bold]Monitor Efficiency Metrics[/bold]
   - Track annotation success rate
   - Monitor pairing efficiency
   - Adjust strategy based on results
"""
        
        console.print(Panel(recommendations, title="🚀 Action Plan", border_style="green"))

async def main():
    """Main optimization function"""
    console.print("[bold blue]🎯 OPTIMIZED PAIRING STRATEGY ANALYSIS[/bold blue]")
    
    strategy = OptimizedPairingStrategy()
    
    try:
        await strategy.connect()
        
        # Analyze current state
        current_stats, pairing_potential = await strategy.analyze_current_state()
        
        # Run optimization strategies
        await strategy.strategy_1_archive_old_data(dry_run=True)
        await strategy.strategy_2_prioritize_high_potential()
        await strategy.strategy_3_batch_annotation_targets()
        
        # Generate recommendations
        await strategy.generate_optimization_recommendations()
        
        console.print("\n[bold green]🎯 OPTIMIZATION ANALYSIS COMPLETE![/bold green]")
        console.print("Review the recommendations above and implement the immediate actions first.")
        
    except Exception as e:
        console.print(f"[bold red]❌ Analysis failed: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())
    
    finally:
        await strategy.close()

if __name__ == "__main__":
    asyncio.run(main()) 