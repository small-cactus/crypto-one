#!/usr/bin/env python3
"""
Start the complete DexScreener-powered collection system
Runs both the Helius collector and DexScreener fetcher for real-time point-in-time data
"""
import asyncio
import subprocess
import signal
import sys
import os

# Add crypto_one_ft to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

processes = []


def signal_handler(signum, frame):
    """Handle shutdown gracefully"""
    print("\n🛑 Shutting down all processes...")
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def start_process(name: str, module: str) -> subprocess.Popen:
    """Start a Python module as a subprocess"""
    print(f"🚀 Starting {name}...")
    proc = subprocess.Popen(
        [sys.executable, "-m", module],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    processes.append(proc)
    return proc


def monitor_output(proc: subprocess.Popen, name: str):
    """Monitor and print output from a process"""
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        print(f"[{name}] {line.rstrip()}")


async def main():
    """Main function to start all components"""
    print("🚀 Starting DexScreener-powered collection system...")
    print("=" * 60)
    
    # Start DexScreener fetcher first (to be ready for incoming swaps)
    dexscreener_proc = start_process("DexScreener Fetcher", "enrichers.dexscreener_realtime_fetcher")
    
    # Wait a bit for it to initialize
    await asyncio.sleep(3)
    
    # Start Helius collector
    collector_proc = start_process("Helius Collector", "collectors.helius_stream_collector")
    
    # Also start fast metrics updater if needed
    fast_metrics_proc = start_process("Fast Metrics", "enrichers.fast_metrics_updater")
    
    print("=" * 60)
    print("✅ All systems started!")
    print("\n📊 Monitor the logs below for real-time status...")
    print("Press Ctrl+C to stop all processes\n")
    
    # Monitor all processes
    tasks = []
    
    async def monitor_proc(proc, name):
        """Async wrapper for monitoring"""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, monitor_output, proc, name)
    
    tasks.append(asyncio.create_task(monitor_proc(dexscreener_proc, "DexScreener")))
    tasks.append(asyncio.create_task(monitor_proc(collector_proc, "Collector")))
    tasks.append(asyncio.create_task(monitor_proc(fast_metrics_proc, "FastMetrics")))
    
    # Wait for all processes
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Shutdown requested")
    finally:
        # Ensure all processes are terminated
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        print("✅ All processes stopped") 