#!/usr/bin/env python3
"""
Simple test script that runs the crawler for a short time.
"""
import asyncio
import time
import sys
import signal
from crypto_pipeline.utils.rich_logger import console
from crypto_pipeline.collector import crawl_worker

async def main():
    """Run the crawler for a short time then exit"""
    console.print("[bold green]Starting crawler test (will run for 20 seconds)...[/bold green]")
    
    # Create a task for the main function
    main_task = asyncio.create_task(crawl_worker.main())
    
    # Run for 20 seconds then cancel
    await asyncio.sleep(20)
    
    # Cancel the task
    main_task.cancel()
    
    # Wait for the task to finish
    try:
        await asyncio.wait_for(main_task, timeout=2)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
    
    console.print("[bold green]Test completed![/bold green]")

if __name__ == "__main__":
    # Set up signal handler for clean exit
    def signal_handler(sig, frame):
        print("Interrupted by user. Exiting...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Run the test
    asyncio.run(main()) 