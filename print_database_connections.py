#!/usr/bin/env python3
"""
Prints the data model, table relationships, field descriptions, pipeline steps, and real counts/examples from the database in lamens terms.
Now also prints:
- Example of a matched trade from the old system (matched_trades + linked raw_swaps)
- Example of a paired trade in the new system (two raw_swaps with same wallet+token, one buy, one sell, both labeled)
- Examples of all major data types
"""
import asyncio
import asyncpg
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"
console = Console()

async def print_full_pipeline_and_schema():
    console.print("[bold blue]🧩 CRYPTO-ONE DATA PIPELINE, SCHEMA, AND COUNTS (LAMENS TERMS)[/bold blue]")
    conn = await asyncpg.connect(DB_URL)

    # 1. Print pipeline steps
    pipeline_panel = """
[bold green]DATA COLLECTION PIPELINE (STEP BY STEP):[/bold green]

1. [cyan]Crawling[/cyan]:
   - Collects every on-chain swap/trade event from the blockchain
   - Stores each as a row in [bold]raw_swaps[/bold]

2. [cyan]Annotation[/cyan]:
   - For each trade, analyzes the transaction to determine:
     * [yellow]swap_type[/yellow]: buy or sell
     * [yellow]price_in_sol[/yellow]: price in SOL
     * [yellow]roi_24h[/yellow]: profit/loss (if possible)
   - Updates [bold]raw_swaps[/bold] with these labels

3. [cyan]Pairing[/cyan]:
   - For each wallet+token, tries to match buys and sells (FIFO)
   - Calculates realized ROI (profit/loss)
   - (Old system: wrote to [bold]matched_trades[/bold]; new system: labels in [bold]raw_swaps[/bold])

4. [cyan]Analysis & Dashboard[/cyan]:
   - Aggregates stats for dashboards, reports, and ML training
"""
    console.print(Panel(pipeline_panel, title="Pipeline Overview", border_style="green", box=box.ROUNDED))

    # 2. Get counts
    counts = await conn.fetchrow("""
        SELECT 
            (SELECT COUNT(*) FROM raw_swaps) as n_swaps,
            (SELECT COUNT(*) FROM wallets) as n_wallets,
            (SELECT COUNT(*) FROM tokens) as n_tokens,
            (SELECT COUNT(*) FROM matched_trades) as n_matched,
            (SELECT COUNT(DISTINCT wallet_pk) FROM raw_swaps) as n_wallets_in_swaps,
            (SELECT COUNT(DISTINCT mint_out) FROM raw_swaps) as n_tokens_in_swaps,
            (SELECT COUNT(DISTINCT wallet_pk || '|' || mint_out) FROM raw_swaps) as n_wallet_token_pairs
    """)

    # 3. Print table/field descriptions
    field_panel = """
[bold green]TABLES & FIELDS:[/bold green]

[bold]raw_swaps[/bold] ({:,} rows): Every trade (buy or sell)
  - [cyan]id[/cyan]: unique row id
  - [cyan]wallet_pk[/cyan]: wallet address (who traded)
  - [cyan]mint_out[/cyan]: token traded (what)
  - [cyan]swap_type[/cyan]: 'buy' or 'sell'
  - [cyan]price_in_sol[/cyan]: price in SOL
  - [cyan]roi_24h[/cyan]: profit/loss (if labeled)
  - [cyan]block_time[/cyan]: when
  - [cyan]tx_sig[/cyan]: unique transaction id

[bold]wallets[/bold] ({:,} rows): Info about each wallet
  - [cyan]wallet_pk[/cyan]: wallet address
  - [cyan]score[/cyan]: (optional) stats, win rate, etc.

[bold]tokens[/bold] ({:,} rows): Info about each token
  - [cyan]mint[/cyan]: token id
  - [cyan]symbol[/cyan]: token symbol
  - [cyan]liquidity, age, volume[/cyan]: (optional) stats

[bold]matched_trades[/bold] ({:,} rows): (Old system, not used in new system)
  - [cyan]buy_swap_id[/cyan], [cyan]sell_swap_id[/cyan]: link to raw_swaps
  - [cyan]wallet_address[/cyan], [cyan]token_mint[/cyan]: who/what
  - [cyan]roi_pct[/cyan]: profit %
  - [cyan]hold_duration_hours[/cyan]: how long held
""".format(
        counts['n_swaps'], counts['n_wallets'], counts['n_tokens'], counts['n_matched'])
    console.print(Panel(field_panel, title="Table & Field Descriptions", border_style="blue", box=box.ROUNDED))

    # 4. Print relationship diagram
    diagram = """
[bold yellow]RELATIONSHIPS:[/bold yellow]

wallets.wallet_pk  <---+         +---> tokens.mint
                        |         |
                  raw_swaps       |
                        |         |
matched_trades.buy_swap_id -------+
matched_trades.sell_swap_id ------+
"""
    console.print(Panel(diagram, title="Table Relationships (Lamens)", border_style="yellow", box=box.ROUNDED))

    # 5. Print summary table of connections
    summary_table = Table(title="Summary of Data Connections", box=box.ROUNDED)
    summary_table.add_column("Connection", style="cyan")
    summary_table.add_column("Count", style="green", justify="right")
    summary_table.add_row("Total trades (raw_swaps)", f"{counts['n_swaps']:,}")
    summary_table.add_row("Unique wallets in trades", f"{counts['n_wallets_in_swaps']:,}")
    summary_table.add_row("Unique tokens in trades", f"{counts['n_tokens_in_swaps']:,}")
    summary_table.add_row("Unique wallet-token pairs", f"{counts['n_wallet_token_pairs']:,}")
    summary_table.add_row("Total wallets (wallets)", f"{counts['n_wallets']:,}")
    summary_table.add_row("Total tokens (tokens)", f"{counts['n_tokens']:,}")
    summary_table.add_row("Matched trades (matched_trades)", f"{counts['n_matched']:,}")
    console.print(summary_table)

    # 6. Example: Matched trade from old system
    matched = await conn.fetchrow("SELECT * FROM matched_trades LIMIT 1;")
    if matched:
        buy = await conn.fetchrow("SELECT * FROM raw_swaps WHERE id = $1;", matched['buy_swap_id'])
        sell = await conn.fetchrow("SELECT * FROM raw_swaps WHERE id = $1;", matched['sell_swap_id'])
        matched_panel = f"""
[bold green]OLD SYSTEM MATCHED TRADE (matched_trades):[/bold green]
  id: {matched['id']}
  wallet_address: {matched['wallet_address']}
  token_mint: {matched['token_mint']}
  buy_swap_id: {matched['buy_swap_id']}
  sell_swap_id: {matched['sell_swap_id']}
  roi_pct: {matched['roi_pct']}
  hold_duration_hours: {matched['hold_duration_hours']}

  [bold]Buy leg (raw_swaps):[/bold]
    id: {buy['id']}
    wallet_pk: {buy['wallet_pk']}
    mint_out: {buy['mint_out']}
    swap_type: {buy['swap_type']}
    price_in_sol: {buy['price_in_sol']}
    block_time: {buy['block_time']}

  [bold]Sell leg (raw_swaps):[/bold]
    id: {sell['id']}
    wallet_pk: {sell['wallet_pk']}
    mint_out: {sell['mint_out']}
    swap_type: {sell['swap_type']}
    price_in_sol: {sell['price_in_sol']}
    block_time: {sell['block_time']}
"""
        console.print(Panel(matched_panel, title="Matched Trade Example (Old System)", border_style="red", box=box.ROUNDED))

    # 7. Example: Paired trade in new system (two raw_swaps, same wallet+token, one buy, one sell, both labeled)
    paired = await conn.fetch("""
        SELECT a.id as buy_id, a.wallet_pk, a.mint_out, a.price_in_sol as buy_price, a.block_time as buy_time,
               b.id as sell_id, b.price_in_sol as sell_price, b.block_time as sell_time
        FROM raw_swaps a
        JOIN raw_swaps b ON a.wallet_pk = b.wallet_pk AND a.mint_out = b.mint_out
        WHERE a.swap_type = 'buy' AND b.swap_type = 'sell'
          AND a.roi_24h IS NOT NULL AND b.roi_24h IS NOT NULL
          AND a.wallet_pk IS NOT NULL AND a.mint_out IS NOT NULL
        LIMIT 1;
    """)
    if paired:
        p = paired[0]
        paired_panel = f"""
[bold green]NEW SYSTEM PAIRED TRADE (raw_swaps):[/bold green]
  wallet_pk: {p['wallet_pk']}
  mint_out: {p['mint_out']}

  [bold]Buy leg:[/bold]
    id: {p['buy_id']}
    price_in_sol: {p['buy_price']}
    block_time: {p['buy_time']}

  [bold]Sell leg:[/bold]
    id: {p['sell_id']}
    price_in_sol: {p['sell_price']}
    block_time: {p['sell_time']}
"""
        console.print(Panel(paired_panel, title="Paired Trade Example (New System)", border_style="green", box=box.ROUNDED))

    # 8. Print a real data example of each major type
    trade = await conn.fetchrow("""
        SELECT id, wallet_pk, mint_out, swap_type, price_in_sol, roi_24h, block_time, tx_sig
        FROM raw_swaps WHERE price_in_sol IS NOT NULL AND swap_type IS NOT NULL LIMIT 1;
    """)
    wallet = await conn.fetchrow("SELECT * FROM wallets WHERE wallet_pk = $1;", trade['wallet_pk'])
    token = await conn.fetchrow("SELECT * FROM tokens WHERE mint = $1;", trade['mint_out'])

    example_panel = f"""
[bold green]REAL DATA EXAMPLES OF ALL MAJOR TYPES:[/bold green]

[bold]Trade (raw_swaps):[/bold]
  id: {trade['id']}
  wallet_pk: {trade['wallet_pk']}
  mint_out: {trade['mint_out']}
  swap_type: {trade['swap_type']}
  price_in_sol: {trade['price_in_sol']}
  roi_24h: {trade['roi_24h']}
  block_time: {trade['block_time']}
  tx_sig: {trade['tx_sig']}

[bold]Wallet (wallets):[/bold]
  wallet_pk: {wallet['wallet_pk']}
  score: {wallet['score']}

[bold]Token (tokens):[/bold]
  mint: {token['mint']}
  symbol: {token['symbol']}
"""
    console.print(Panel(example_panel, title="All Data Types Example", border_style="magenta", box=box.ROUNDED))

    await conn.close()

if __name__ == "__main__":
    asyncio.run(print_full_pipeline_and_schema()) 