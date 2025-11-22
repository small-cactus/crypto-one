#!/usr/bin/env python3
"""
Database Structure & Pairing Strategy Explainer
Explains in simple terms what data we have, how it's organized, and why pairing is challenging.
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

# Database connection
DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

console = Console()

def explain_basic_concept():
    """Explain the basic concept in simple terms"""
    console.print("[bold blue]🎓 CRYPTO TRADING DATABASE - EXPLAINED IN SIMPLE TERMS[/bold blue]")
    
    explanation = """
[bold green]IMAGINE A GIANT SPREADSHEET OF CRYPTO TRADES:[/bold green]

🏪 Think of this like a massive store receipt database where:
- Every time someone buys or sells crypto, we get a "receipt" 
- Each receipt shows: WHO bought/sold, WHAT token, WHEN, and for HOW MUCH
- We want to track if people made money by finding their buy → sell pairs

[bold yellow]THE GOAL:[/bold yellow] 
Find trades where someone bought a token, then later sold it, so we can calculate if they made profit (ROI = Return on Investment).

[bold red]THE PROBLEM:[/bold red]
Most people only do ONE side of a trade in our data:
- Person A: Buys Token X, but we never see them sell it
- Person B: Sells Token Y, but we never see them buy it  
- Only rarely: Person C buys Token Z AND later sells Token Z (this makes a "pair"!)
"""
    
    console.print(Panel(explanation, title="🧠 The Big Picture", border_style="blue"))

def explain_database_tables():
    """Explain what each table contains"""
    console.print("\n[bold blue]📋 WHAT'S IN OUR DATABASE TABLES[/bold blue]")
    
    # Create table explanations
    tables_info = [
        {
            "name": "raw_swaps",
            "emoji": "📊",
            "description": "The main table - every crypto trade/swap",
            "size": "871,935 records",
            "example": "Person 'ABC123...' bought 'TokenXYZ' for 0.05 SOL at 2pm",
            "key_fields": "wallet_pk (who), mint_out (what token), price_in_sol (price), swap_type (buy/sell), roi_24h (profit/loss)"
        },
        {
            "name": "matched_trades", 
            "emoji": "🔗",
            "description": "Successfully paired buy→sell combinations",
            "size": "202 records (OLD SYSTEM - mostly unused now)",
            "example": "Person 'ABC123...' bought TokenXYZ for 0.05 SOL, sold for 0.08 SOL = 60% profit",
            "key_fields": "buy_swap_id, sell_swap_id, roi_pct (profit %), hold_duration_hours"
        },
        {
            "name": "wallets",
            "emoji": "👤", 
            "description": "Information about crypto wallet addresses",
            "size": "49,169 wallets",
            "example": "Wallet 'ABC123...' has made 15 trades, wins 60% of time",
            "key_fields": "wallet_pk (unique ID), total trades, win rate"
        },
        {
            "name": "tokens",
            "emoji": "🪙",
            "description": "Information about different crypto tokens", 
            "size": "165,096 tokens",
            "example": "Token 'XYZ789...' has $50K liquidity, launched 30 days ago",
            "key_fields": "mint (unique token ID), liquidity, age, volume"
        }
    ]
    
    for table in tables_info:
        table_panel = f"""
[bold cyan]{table['emoji']} {table['name'].upper()}[/bold cyan]
{table['description']}
📏 Size: {table['size']}

[yellow]Example:[/yellow] {table['example']}
[blue]Key Fields:[/blue] {table['key_fields']}
"""
        console.print(Panel(table_panel, border_style="cyan", box=box.ROUNDED))

async def show_real_data_examples():
    """Show real examples from the database"""
    console.print("\n[bold blue]🔍 REAL DATA EXAMPLES FROM YOUR DATABASE[/bold blue]")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Example 1: Recent labeled swaps
    console.print("\n[bold green]✅ EXAMPLE: Successfully Labeled Swaps[/bold green]")
    labeled_examples = await conn.fetch("""
        SELECT 
            LEFT(wallet_pk, 8) || '...' as wallet,
            LEFT(mint_out, 8) || '...' as token,
            swap_type,
            price_in_sol,
            roi_24h,
            analysis_source
        FROM raw_swaps 
        WHERE roi_24h IS NOT NULL 
          AND price_in_sol IS NOT NULL 
          AND swap_type IS NOT NULL
        ORDER BY last_attempt DESC
        LIMIT 5;
    """)
    
    labeled_table = Table(title="Recent Good Records", box=box.ROUNDED, border_style="green")
    labeled_table.add_column("Wallet", style="cyan")
    labeled_table.add_column("Token", style="blue") 
    labeled_table.add_column("Type", style="yellow")
    labeled_table.add_column("Price (SOL)", style="green")
    labeled_table.add_column("ROI %", style="magenta")
    labeled_table.add_column("Source", style="white")
    
    for record in labeled_examples:
        labeled_table.add_row(
            record['wallet'],
            record['token'],
            record['swap_type'],
            f"{record['price_in_sol']:.9f}",
            f"{record['roi_24h']:.2f}%",
            record['analysis_source']
        )
    
    console.print(labeled_table)
    
    # Example 2: Corrupted data
    console.print("\n[bold red]❌ EXAMPLE: Corrupted Data (ROI but missing price/type)[/bold red]")
    corrupted_examples = await conn.fetch("""
        SELECT 
            LEFT(wallet_pk, 8) || '...' as wallet,
            LEFT(mint_out, 8) || '...' as token,
            swap_type,
            price_in_sol,
            roi_24h,
            analysis_source
        FROM raw_swaps 
        WHERE roi_24h IS NOT NULL 
          AND (price_in_sol IS NULL OR swap_type IS NULL)
        LIMIT 5;
    """)
    
    corrupted_table = Table(title="Corrupted Records", box=box.ROUNDED, border_style="red")
    corrupted_table.add_column("Wallet", style="cyan")
    corrupted_table.add_column("Token", style="blue")
    corrupted_table.add_column("Type", style="red")
    corrupted_table.add_column("Price (SOL)", style="red") 
    corrupted_table.add_column("ROI %", style="yellow")
    corrupted_table.add_column("Source", style="white")
    
    for record in corrupted_examples:
        corrupted_table.add_row(
            record['wallet'],
            record['token'],
            record['swap_type'] or "NULL",
            f"{record['price_in_sol']:.9f}" if record['price_in_sol'] else "NULL",
            f"{record['roi_24h']:.2f}%" if record['roi_24h'] else "NULL",
            record['analysis_source'] or "NULL"
        )
    
    console.print(corrupted_table)
    
    await conn.close()

def explain_pairing_challenge():
    """Explain why pairing is so difficult"""
    console.print("\n[bold blue]🧩 WHY PAIRING IS SO CHALLENGING[/bold blue]")
    
    challenge_explanation = """
[bold red]THE PAIRING PROBLEM:[/bold red]

Imagine you're trying to match people who borrowed and returned library books:
- You have 100,000 "borrowed book" records  
- You have 100,000 "returned book" records
- But only 507 people both borrowed AND returned the SAME book!

[bold yellow]IN CRYPTO TERMS:[/bold yellow]
📊 871,935 total trades
✅ 27,438 successfully labeled (we know if buy/sell and price)
🔗 Only 507 wallet+token pairs have BOTH buys AND sells

[bold cyan]WHY SO FEW PAIRS?[/bold cyan]
1. 🎯 [bold]Specialized Trading:[/bold] People often specialize - some only buy new tokens, others only sell
2. 🏃 [bold]Quick Flips:[/bold] Many buy and sell so fast we miss one side
3. 📱 [bold]Different Platforms:[/bold] They might buy on one exchange, sell on another
4. 💰 [bold]HODLers:[/bold] Some buy and never sell (holding forever)
5. 🎮 [bold]Bots:[/bold] Automated trading bots with complex patterns

[bold green]THE MATH:[/bold green]
- Total unique wallet+token combinations: 354,207
- Combinations with both buys & sells: 507 (0.1%)
- Most combinations (99.3%) only have one-directional trading
"""
    
    console.print(Panel(challenge_explanation, title="🤔 The Pairing Challenge", border_style="yellow"))

def explain_current_system():
    """Explain how the current system works"""
    console.print("\n[bold blue]⚙️ HOW THE CURRENT SYSTEM WORKS[/bold blue]")
    
    system_explanation = """
[bold green]PHASE 1: ANNOTATION (Labeling Individual Trades)[/bold green]
🔍 For each trade, we analyze the blockchain transaction to determine:
   - Is this a BUY or SELL?
   - What was the price in SOL?
   - Calculate potential ROI based on price movement

[bold blue]PHASE 2: PAIRING (Matching Buys with Sells)[/bold blue]  
🔗 For each wallet+token combination, we try to match:
   - Find all BUY transactions
   - Find all SELL transactions  
   - Match them chronologically (FIFO = First In, First Out)
   - Calculate actual profit/loss

[bold red]THE BOTTLENECK:[/bold red]
✅ Phase 1 works well: 27,438 trades successfully labeled
❌ Phase 2 struggles: Only 507 pairs can be formed

[bold yellow]CURRENT STATUS:[/bold yellow]
- 3.15% of trades are labeled (27k out of 871k)
- 0.1% of wallet+token combinations are pairable
- System spends too much time trying to pair insufficient data
"""
    
    console.print(Panel(system_explanation, title="🔄 System Workflow", border_style="green"))

def suggest_improvements():
    """Suggest improvements to the pairing strategy"""
    console.print("\n[bold blue]💡 PAIRING STRATEGY IMPROVEMENTS[/bold blue]")
    
    improvements = """
[bold green]STRATEGY 1: BATCH MORE ANNOTATION FIRST[/bold green]
🎯 Problem: Currently alternates between small annotation batches and pairing
💡 Solution: Annotate 50,000+ trades before attempting any pairing
✅ Benefits: More data = higher chance of finding pairs

[bold blue]STRATEGY 2: FOCUS ON HIGH-POTENTIAL PAIRS[/bold blue]  
🎯 Problem: Trying to pair everything equally
💡 Solution: Prioritize wallet+token combinations that already have some activity:
   - Target pairs with existing buys OR sells first
   - Skip completely empty pairs
   - Weight by trading volume/frequency

[bold yellow]STRATEGY 3: RELAXED PAIRING RULES[/bold yellow]
🎯 Problem: Strict chronological matching misses opportunities  
💡 Solution: Allow more flexible matching:
   - Match within time windows (e.g., same day)
   - Allow partial matches
   - Accept close-but-not-exact price matches

[bold cyan]STRATEGY 4: HYBRID APPROACH[/bold cyan]
🎯 Problem: All-or-nothing pairing
💡 Solution: Multiple pairing strategies:
   - Strict pairing for high-confidence matches
   - Loose pairing for probable matches
   - Statistical modeling for incomplete data

[bold red]STRATEGY 5: ARCHIVE OLD HOPELESS DATA[/bold red]
🎯 Problem: 765k+ swaps older than 7 days with no labels
💡 Solution: Archive old data that's unlikely to be paired:
   - Move records older than 30 days to archive table
   - Focus processing power on recent, actionable data
"""
    
    console.print(Panel(improvements, title="🚀 Improvement Strategies", border_style="blue"))

async def show_pairing_potential():
    """Show actual pairing potential in the current data"""
    console.print("\n[bold blue]📈 CURRENT PAIRING POTENTIAL ANALYSIS[/bold blue]")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Analyze pairing potential
    pairing_potential = await conn.fetchrow("""
        WITH wallet_token_analysis AS (
            SELECT 
                wallet_pk, 
                mint_out,
                COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells,
                COUNT(*) FILTER (WHERE swap_type = 'buy') as total_buys,
                COUNT(*) FILTER (WHERE swap_type = 'sell') as total_sells
            FROM raw_swaps
            GROUP BY wallet_pk, mint_out
        )
        SELECT 
            COUNT(*) FILTER (WHERE labeled_buys > 0 AND labeled_sells > 0) as ready_to_pair,
            COUNT(*) FILTER (WHERE labeled_buys > 0 AND labeled_sells = 0 AND total_sells > 0) as needs_sell_labeling,
            COUNT(*) FILTER (WHERE labeled_buys = 0 AND labeled_sells > 0 AND total_buys > 0) as needs_buy_labeling,
            COUNT(*) FILTER (WHERE (labeled_buys > 0 OR labeled_sells > 0) AND total_buys > 0 AND total_sells > 0) as high_potential
        FROM wallet_token_analysis;
    """)
    
    # Show top candidates for pairing
    top_candidates = await conn.fetch("""
        WITH wallet_token_analysis AS (
            SELECT 
                wallet_pk, 
                mint_out,
                COUNT(*) FILTER (WHERE swap_type = 'buy' AND roi_24h IS NOT NULL) as labeled_buys,
                COUNT(*) FILTER (WHERE swap_type = 'sell' AND roi_24h IS NOT NULL) as labeled_sells,
                COUNT(*) FILTER (WHERE swap_type = 'buy') as total_buys,
                COUNT(*) FILTER (WHERE swap_type = 'sell') as total_sells
            FROM raw_swaps
            GROUP BY wallet_pk, mint_out
        )
        SELECT 
            LEFT(wallet_pk, 8) || '...' as wallet,
            LEFT(mint_out, 8) || '...' as token,
            labeled_buys,
            labeled_sells,
            total_buys,
            total_sells,
            CASE 
                WHEN labeled_buys > 0 AND labeled_sells > 0 THEN '🎯 Ready'
                WHEN labeled_buys > 0 AND total_sells > 0 THEN '🔄 Need Sell Labels'
                WHEN labeled_sells > 0 AND total_buys > 0 THEN '🔄 Need Buy Labels'
                ELSE '⚪ Low Priority'
            END as status
        FROM wallet_token_analysis
        WHERE (labeled_buys > 0 OR labeled_sells > 0) 
          AND total_buys > 0 
          AND total_sells > 0
        ORDER BY (labeled_buys + labeled_sells) DESC
        LIMIT 10;
    """)
    
    await conn.close()
    
    # Display potential analysis
    potential_table = Table(title="Pairing Potential Summary", box=box.ROUNDED, border_style="green")
    potential_table.add_column("Category", style="cyan")
    potential_table.add_column("Count", style="green", justify="right")
    potential_table.add_column("Action Needed", style="yellow")
    
    potential_table.add_row("🎯 Ready to Pair Now", f"{pairing_potential['ready_to_pair']:,}", "Run pairing algorithm")
    potential_table.add_row("🔄 Need Sell Labeling", f"{pairing_potential['needs_sell_labeling']:,}", "Label their sell transactions") 
    potential_table.add_row("🔄 Need Buy Labeling", f"{pairing_potential['needs_buy_labeling']:,}", "Label their buy transactions")
    potential_table.add_row("⭐ High Potential Total", f"{pairing_potential['high_potential']:,}", "Focus annotation efforts here")
    
    console.print(potential_table)
    
    # Show top candidates
    if top_candidates:
        candidates_table = Table(title="Top 10 Pairing Candidates", box=box.ROUNDED, border_style="blue")
        candidates_table.add_column("Wallet", style="cyan")
        candidates_table.add_column("Token", style="blue")
        candidates_table.add_column("Labeled Buys", style="green", justify="right")
        candidates_table.add_column("Labeled Sells", style="red", justify="right") 
        candidates_table.add_column("Total Buys", style="yellow", justify="right")
        candidates_table.add_column("Total Sells", style="orange1", justify="right")
        candidates_table.add_column("Status", style="magenta")
        
        for candidate in top_candidates:
            candidates_table.add_row(
                candidate['wallet'],
                candidate['token'],
                str(candidate['labeled_buys']),
                str(candidate['labeled_sells']),
                str(candidate['total_buys']),
                str(candidate['total_sells']),
                candidate['status']
            )
        
        console.print(candidates_table)

async def main():
    """Main explanation function"""
    console.print("[bold blue]📚 CRYPTO DATABASE STRUCTURE & PAIRING STRATEGY EXPLAINED[/bold blue]")
    
    try:
        # Explain basic concepts
        explain_basic_concept()
        
        # Explain database structure
        explain_database_tables()
        
        # Show real data examples
        await show_real_data_examples()
        
        # Explain pairing challenges
        explain_pairing_challenge()
        
        # Explain current system
        explain_current_system()
        
        # Show pairing potential
        await show_pairing_potential()
        
        # Suggest improvements
        suggest_improvements()
        
        console.print("\n[bold green]🎓 EXPLANATION COMPLETE![/bold green]")
        console.print("Now you understand why you have 100k+ individual trades but few pairs!")
        
    except Exception as e:
        console.print(f"[bold red]❌ Explanation failed: {e}[/bold red]")
        import traceback
        console.print(traceback.format_exc())

if __name__ == "__main__":
    asyncio.run(main()) 