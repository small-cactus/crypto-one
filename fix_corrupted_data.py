#!/usr/bin/env python3
"""
Fix Corrupted Data Script
Identifies and fixes records that have roi_24h labels but missing price_in_sol and swap_type data.
This corruption prevents proper pairing because the system needs both price and type information.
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

async def analyze_corruption():
    """Analyze the extent of data corruption"""
    console.print("[bold blue]🔍 ANALYZING DATA CORRUPTION...[/bold blue]")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Find corrupted records
    corruption_stats = await conn.fetchrow("""
        SELECT 
            COUNT(*) FILTER (WHERE roi_24h IS NOT NULL AND price_in_sol IS NULL) as missing_price,
            COUNT(*) FILTER (WHERE roi_24h IS NOT NULL AND swap_type IS NULL) as missing_type,
            COUNT(*) FILTER (WHERE roi_24h IS NOT NULL AND (price_in_sol IS NULL OR swap_type IS NULL)) as total_corrupted,
            COUNT(*) FILTER (WHERE roi_24h IS NOT NULL) as total_labeled,
            COUNT(*) as total_records
        FROM raw_swaps;
    """)
    
    # Sample corrupted records
    sample_corrupted = await conn.fetch("""
        SELECT id, wallet_pk, mint_out, roi_24h, price_in_sol, swap_type, analysis_source, last_attempt
        FROM raw_swaps 
        WHERE roi_24h IS NOT NULL 
          AND (price_in_sol IS NULL OR swap_type IS NULL)
        ORDER BY last_attempt DESC
        LIMIT 10;
    """)
    
    await conn.close()
    
    # Display corruption analysis
    corruption_table = Table(title="🚨 Data Corruption Analysis", box=box.ROUNDED, border_style="red")
    corruption_table.add_column("Issue", style="cyan")
    corruption_table.add_column("Count", style="yellow", justify="right")
    corruption_table.add_column("% of Labeled", style="red", justify="right")
    
    total_labeled = corruption_stats['total_labeled']
    corruption_table.add_row("Records with ROI but missing price", f"{corruption_stats['missing_price']:,}", f"{corruption_stats['missing_price']/total_labeled*100:.1f}%")
    corruption_table.add_row("Records with ROI but missing type", f"{corruption_stats['missing_type']:,}", f"{corruption_stats['missing_type']/total_labeled*100:.1f}%")
    corruption_table.add_row("TOTAL CORRUPTED", f"{corruption_stats['total_corrupted']:,}", f"{corruption_stats['total_corrupted']/total_labeled*100:.1f}%")
    
    console.print(corruption_table)
    
    # Sample corrupted records
    if sample_corrupted:
        sample_table = Table(title="📋 Sample Corrupted Records", box=box.ROUNDED)
        sample_table.add_column("ID", style="cyan")
        sample_table.add_column("Wallet", style="green")
        sample_table.add_column("Token", style="blue")
        sample_table.add_column("ROI", style="yellow")
        sample_table.add_column("Price", style="red")
        sample_table.add_column("Type", style="red")
        sample_table.add_column("Source", style="magenta")
        
        for record in sample_corrupted:
            sample_table.add_row(
                str(record['id']),
                record['wallet_pk'][:8] + '...' if record['wallet_pk'] else 'NULL',
                record['mint_out'][:8] + '...' if record['mint_out'] else 'NULL',
                f"{record['roi_24h']:.3f}" if record['roi_24h'] else 'NULL',
                f"{record['price_in_sol']:.9f}" if record['price_in_sol'] else 'NULL',
                record['swap_type'] or 'NULL',
                record['analysis_source'] or 'NULL'
            )
        
        console.print(sample_table)
    
    return corruption_stats

async def fix_corruption_option_1():
    """Option 1: Mark corrupted records as failed for reprocessing"""
    console.print("\n[bold yellow]🔧 OPTION 1: Mark corrupted records as failed for reprocessing[/bold yellow]")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Mark as failed
    result = await conn.execute("""
        UPDATE raw_swaps 
        SET analysis_source = 'failed_corrupted_data',
            roi_24h = NULL,
            last_attempt = NOW()
        WHERE roi_24h IS NOT NULL 
          AND (price_in_sol IS NULL OR swap_type IS NULL);
    """)
    
    await conn.close()
    
    # Extract number of updated records
    updated_count = int(result.split()[-1])
    console.print(f"✅ [green]Marked {updated_count:,} corrupted records as failed for reprocessing[/green]")
    
    return updated_count

async def fix_corruption_option_2():
    """Option 2: Delete corrupted records entirely"""
    console.print("\n[bold red]🗑️ OPTION 2: Delete corrupted records entirely[/bold red]")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Delete corrupted records
    result = await conn.execute("""
        DELETE FROM raw_swaps 
        WHERE roi_24h IS NOT NULL 
          AND (price_in_sol IS NULL OR swap_type IS NULL);
    """)
    
    await conn.close()
    
    # Extract number of deleted records
    deleted_count = int(result.split()[-1])
    console.print(f"✅ [green]Deleted {deleted_count:,} corrupted records[/green]")
    
    return deleted_count

async def verify_fix():
    """Verify that corruption has been fixed"""
    console.print("\n[bold blue]✅ VERIFYING FIX...[/bold blue]")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Check for remaining corruption
    remaining_corruption = await conn.fetchrow("""
        SELECT 
            COUNT(*) FILTER (WHERE roi_24h IS NOT NULL AND (price_in_sol IS NULL OR swap_type IS NULL)) as remaining_corrupted,
            COUNT(*) FILTER (WHERE roi_24h IS NOT NULL) as total_labeled
        FROM raw_swaps;
    """)
    
    await conn.close()
    
    if remaining_corruption['remaining_corrupted'] == 0:
        console.print("🎉 [bold green]SUCCESS: No more corrupted records found![/bold green]")
    else:
        console.print(f"⚠️ [yellow]WARNING: {remaining_corruption['remaining_corrupted']:,} corrupted records still remain[/yellow]")
    
    console.print(f"📊 Total labeled records now: {remaining_corruption['total_labeled']:,}")
    
    return remaining_corruption

async def main():
    """Main corruption fix function"""
    console.print("[bold blue]🛠️ DATA CORRUPTION FIX STARTING...[/bold blue]")
    
    try:
        # Step 1: Analyze corruption
        corruption_stats = await analyze_corruption()
        
        if corruption_stats['total_corrupted'] == 0:
            console.print("🎉 [bold green]No corruption found! Database is clean.[/bold green]")
            return
        
        # Step 2: Show options
        console.print(f"\n[bold yellow]Found {corruption_stats['total_corrupted']:,} corrupted records![/bold yellow]")
        console.print("\n[bold blue]CORRUPTION FIX OPTIONS:[/bold blue]")
        console.print("1. 🔄 Mark as failed for reprocessing (SAFE - allows retry)")
        console.print("2. 🗑️ Delete corrupted records (RISKY - permanent deletion)")
        
        # Get user choice
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            await fix_corruption_option_1()
        elif choice == "2":
            confirm = input("⚠️ Are you SURE you want to DELETE these records? Type 'DELETE' to confirm: ").strip()
            if confirm == "DELETE":
                await fix_corruption_option_2()
            else:
                console.print("❌ [red]Deletion cancelled[/red]")
                return
        else:
            console.print("❌ [red]Invalid choice. Exiting.[/red]")
            return
        
        # Step 3: Verify fix
        await verify_fix()
        
        console.print("\n[bold green]✅ Data corruption fix completed![/bold green]")
        
    except Exception as e:
        console.print(f"[bold red]❌ Fix failed: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())

if __name__ == "__main__":
    asyncio.run(main()) 