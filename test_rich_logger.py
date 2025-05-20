#!/usr/bin/env python3
"""
Test script to demonstrate the rich logger functionality with Helius API calls.
"""
import asyncio
import aiohttp
import os
from crypto_pipeline.utils.helpers import helius_get_holders, helius_get_txs, extract_swaps
from crypto_pipeline.utils.rich_logger import RichLogger, console
from rich.panel import Panel

async def test_rich_logger():
    """Run tests for various rich logger-enhanced functions"""
    console.print(Panel(
        "[bold cyan]Rich Logger Demo[/bold cyan]\n"
        "Demonstrates enhanced console output for Helius API calls",
        title="[bold magenta]Crypto Pipeline[/bold magenta]",
        border_style="magenta",
        expand=False
    ))
    
    # Test token holders functionality
    console.print("\n[bold yellow]Testing Token Holder Fetch[/bold yellow]")
    console.print("Fetching holders for USDC token...")
    
    async with aiohttp.ClientSession() as session:
        # Test with a common token like USDC (only fetch a few holders to keep it quick)
        usdc_mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        holders = await helius_get_holders(session, usdc_mint, top_n=50)
        console.print(f"Found {len(holders)} holders for USDC")
        
        # Test transaction fetch for a common wallet
        console.print("\n[bold yellow]Testing Transaction Fetch[/bold yellow]")
        console.print("Fetching transactions for a wallet...")
        
        # Use one of the holders we found above, or a specific wallet
        test_wallet = holders[0] if holders else "6kbwsSY4hL6WVadLRLnWV2irkMN2AvFZVAS8McKJmAtJ"
        txs = await helius_get_txs(session, test_wallet)
        
        if txs:
            console.print(f"Found {len(txs)} transactions for {test_wallet}")
            
            # Test swap extraction
            console.print("\n[bold yellow]Testing Swap Extraction[/bold yellow]")
            console.print("Extracting swaps from transactions...")
            
            swaps, last_sig = extract_swaps(txs, test_wallet)
            console.print(f"Extracted {len(swaps) if swaps else 0} swaps from transactions")
        else:
            console.print("[bold red]No transactions found for this wallet. Skipping swap extraction.[/bold red]")

if __name__ == "__main__":
    # Ensure our environment variables are loaded
    if not os.getenv("HELIUS_API_KEY") or not os.getenv("HELIUS_REST_URL") or not os.getenv("HELIUS_RPC_URL"):
        console.print(Panel(
            "[bold red]Missing environment variables![/bold red]\n"
            "Please set the following environment variables:\n"
            "- HELIUS_API_KEY\n"
            "- HELIUS_REST_URL\n"
            "- HELIUS_RPC_URL",
            title="[bold red]Error[/bold red]",
            border_style="red",
            expand=False
        ))
    else:
        asyncio.run(test_rich_logger()) 