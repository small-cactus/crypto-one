#!/usr/bin/env python3
"""
Test script to run the crawler for a limited time to verify the UI improvements.
This will:
1. Run the crawler for 10 seconds
2. Then exit cleanly to show the output
"""
import asyncio
import time
import sys
import signal
from crypto_pipeline.utils.rich_logger import console, Panel
from crypto_pipeline.collector import crawl_worker

async def run_with_timeout(timeout=10):
    """Run the crawler's main function with a timeout"""
    # Print start message
    console.print(Panel(
        "[bold yellow]Starting crawler with 10-second timeout for UI testing[/bold yellow]",
        title="[bold magenta]Crypto Pipeline Test[/bold magenta]",
        border_style="magenta",
        expand=False
    ))
    
    # Create a task for the main function
    main_task = asyncio.create_task(crawl_worker.main())
    
    # Wait for the timeout
    await asyncio.sleep(timeout)
    
    # Cancel the main task
    main_task.cancel()
    
    # Cleanup
    console.print(Panel(
        "[bold yellow]Test run completed. Exiting after timeout.[/bold yellow]",
        title="[bold magenta]Crypto Pipeline Test Complete[/bold magenta]",
        border_style="magenta",
        expand=False
    ))
    
    # Force exit after a brief pause to allow final output
    await asyncio.sleep(1)
    sys.exit(0)

if __name__ == "__main__":
    # Set up signal handler for clean exit
    def signal_handler(sig, frame):
        print("Interrupted by user. Exiting...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Run the test
    asyncio.run(run_with_timeout()) 