#!/usr/bin/env python3

import asyncpg
import asyncio
from rich.console import Console
from rich.table import Table
from rich import box

# Use the same DB URL as the dashboard
DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

console = Console()

async def inspect_database():
    """Inspect the database structure and sample data"""
    
    try:
        conn = await asyncpg.connect(DB_URL)
        
        # Check the structure of raw_swaps table
        console.print("\n[bold cyan]📋 Raw Swaps Table Structure:[/bold cyan]")
        columns = await conn.fetch("""
            SELECT column_name, data_type, is_nullable 
            FROM information_schema.columns 
            WHERE table_name = 'raw_swaps' 
            ORDER BY ordinal_position;
        """)
        
        structure_table = Table(title="raw_swaps Table Columns", box=box.ROUNDED)
        structure_table.add_column("Column", style="cyan")
        structure_table.add_column("Type", style="yellow")
        structure_table.add_column("Nullable", style="green")
        
        for col in columns:
            structure_table.add_row(col['column_name'], col['data_type'], col['is_nullable'])
        
        console.print(structure_table)
        
        # Check total counts
        console.print("\n[bold cyan]📊 Basic Counts:[/bold cyan]")
        total_swaps = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps;")
        console.print(f"Total swaps: [yellow]{total_swaps:,}[/yellow]")
        
        # Check price field populations
        console.print("\n[bold cyan]💰 Price Field Populations:[/bold cyan]")
        price_stats = await conn.fetch("""
            SELECT 
                'price_out_usd' as field,
                COUNT(*) as total_count,
                COUNT(CASE WHEN price_out_usd IS NOT NULL THEN 1 END) as not_null_count,
                COUNT(CASE WHEN price_out_usd > 0 THEN 1 END) as positive_count
            FROM raw_swaps
            UNION ALL
            SELECT 
                'price_out_usd_at_trade' as field,
                COUNT(*) as total_count,
                COUNT(CASE WHEN price_out_usd_at_trade IS NOT NULL THEN 1 END) as not_null_count,
                COUNT(CASE WHEN price_out_usd_at_trade > 0 THEN 1 END) as positive_count
            FROM raw_swaps
            UNION ALL
            SELECT 
                'price_in_usd' as field,
                COUNT(*) as total_count,
                COUNT(CASE WHEN price_in_usd IS NOT NULL THEN 1 END) as not_null_count,
                COUNT(CASE WHEN price_in_usd > 0 THEN 1 END) as positive_count
            FROM raw_swaps;
        """)
        
        price_table = Table(title="Price Field Statistics", box=box.ROUNDED)
        price_table.add_column("Field", style="cyan")
        price_table.add_column("Total Rows", style="yellow")
        price_table.add_column("Not Null", style="green")
        price_table.add_column("Positive", style="blue")
        
        for stat in price_stats:
            price_table.add_row(
                stat['field'], 
                f"{stat['total_count']:,}", 
                f"{stat['not_null_count']:,}", 
                f"{stat['positive_count']:,}"
            )
        
        console.print(price_table)
        
        # Check overlaps between price fields
        console.print("\n[bold cyan]🔄 Price Field Overlaps:[/bold cyan]")
        overlap_stats = await conn.fetchrow("""
            SELECT 
                COUNT(*) as total_swaps,
                COUNT(CASE WHEN price_out_usd IS NOT NULL AND price_out_usd_at_trade IS NOT NULL THEN 1 END) as both_prices,
                COUNT(CASE WHEN price_out_usd IS NOT NULL AND price_out_usd_at_trade IS NOT NULL AND price_out_usd > 0 THEN 1 END) as both_prices_positive_original,
                COUNT(CASE WHEN price_in_usd IS NOT NULL THEN 1 END) as has_price_in,
                COUNT(CASE WHEN price_out_usd IS NOT NULL THEN 1 END) as has_price_out
            FROM raw_swaps;
        """)
        
        overlap_table = Table(title="Price Field Overlap Analysis", box=box.ROUNDED)
        overlap_table.add_column("Metric", style="cyan")
        overlap_table.add_column("Count", style="yellow")
        
        overlap_table.add_row("Total Swaps", f"{overlap_stats['total_swaps']:,}")
        overlap_table.add_row("Has price_in_usd", f"{overlap_stats['has_price_in']:,}")
        overlap_table.add_row("Has price_out_usd", f"{overlap_stats['has_price_out']:,}")
        overlap_table.add_row("Has Both Original & Current Price", f"{overlap_stats['both_prices']:,}")
        overlap_table.add_row("Both Prices + Original > 0", f"{overlap_stats['both_prices_positive_original']:,}")
        
        console.print(overlap_table)
        
        # Sample some actual data
        console.print("\n[bold cyan]🔍 Sample Data (first 5 rows with prices):[/bold cyan]")
        sample_data = await conn.fetch("""
            SELECT 
                id, 
                block_time,
                price_in_usd, 
                price_out_usd, 
                price_out_usd_at_trade,
                qty_in,
                qty_out,
                mint_in,
                mint_out
            FROM raw_swaps 
            WHERE price_out_usd IS NOT NULL 
            ORDER BY id 
            LIMIT 5;
        """)
        
        sample_table = Table(title="Sample Raw Swaps Data", box=box.ROUNDED)
        sample_table.add_column("ID", style="cyan")
        sample_table.add_column("Block Time", style="blue")
        sample_table.add_column("Price In USD", style="yellow")
        sample_table.add_column("Price Out USD", style="green")
        sample_table.add_column("Current Price", style="magenta")
        sample_table.add_column("Qty In", style="dim")
        sample_table.add_column("Qty Out", style="dim")
        
        for row in sample_data:
            sample_table.add_row(
                str(row['id']),
                str(row['block_time'])[:19] if row['block_time'] else "None",
                f"{row['price_in_usd']:.4f}" if row['price_in_usd'] else "None",
                f"{row['price_out_usd']:.4f}" if row['price_out_usd'] else "None", 
                f"{row['price_out_usd_at_trade']:.4f}" if row['price_out_usd_at_trade'] else "None",
                f"{row['qty_in']:.2f}" if row['qty_in'] else "None",
                f"{row['qty_out']:.2f}" if row['qty_out'] else "None"
            )
        
        console.print(sample_table)
        
        # Check if any swaps actually have both price_out_usd and price_out_usd_at_trade
        console.print("\n[bold cyan]🎯 Testing Our Performance Query:[/bold cyan]")
        test_query = await conn.fetchrow("""
            SELECT 
                COUNT(*) as total_with_both_prices,
                COUNT(CASE WHEN price_out_usd_at_trade > price_out_usd THEN 1 END) as profitable_count,
                COUNT(CASE WHEN price_out_usd_at_trade < price_out_usd THEN 1 END) as losing_count,
                COUNT(CASE WHEN price_out_usd_at_trade = price_out_usd THEN 1 END) as neutral_count,
                AVG((price_out_usd_at_trade - price_out_usd) / price_out_usd) as avg_price_change_percent
            FROM raw_swaps 
            WHERE price_out_usd IS NOT NULL 
            AND price_out_usd_at_trade IS NOT NULL
            AND price_out_usd > 0;
        """)
        
        test_table = Table(title="Performance Query Results", box=box.ROUNDED)
        test_table.add_column("Metric", style="cyan")
        test_table.add_column("Value", style="yellow")
        
        test_table.add_row("Total with Both Prices", f"{test_query['total_with_both_prices']:,}")
        test_table.add_row("Profitable Count", f"{test_query['profitable_count']:,}")
        test_table.add_row("Losing Count", f"{test_query['losing_count']:,}")
        test_table.add_row("Neutral Count", f"{test_query['neutral_count']:,}")
        avg_change = test_query['avg_price_change_percent']
        test_table.add_row("Avg Price Change %", f"{avg_change:.4%}" if avg_change else "None")
        
        console.print(test_table)
        
        await conn.close()
        
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")

if __name__ == "__main__":
    asyncio.run(inspect_database()) 