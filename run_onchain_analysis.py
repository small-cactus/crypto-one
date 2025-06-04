#!/usr/bin/env python3
"""
🚀 ON-CHAIN SWAP ANALYSIS SCRIPT 

This script analyzes actual Solana swap transactions to extract:
- Exact token amounts in/out from transaction data
- SOL spent/received per trade  
- Price per token in SOL terms (no USD needed!)
- Buy vs sell classification
- Real profit/loss from matched buy→sell pairs

BREAKTHROUGH: No external price APIs needed! Everything is calculated
from on-chain transaction data, giving us ground truth ML training data.

Usage:
    export $(cat .env | grep -v '^#' | xargs) && python run_onchain_analysis.py [--mode] [--batch-size] [--max-batches] [--report-only]
    
Examples:
    export $(cat .env | grep -v '^#' | xargs) && python run_onchain_analysis.py --mode continuous
    export $(cat .env | grep -v '^#' | xargs) && python run_onchain_analysis.py --mode batch --batch-size 100 --max-batches 10
    export $(cat .env | grep -v '^#' | xargs) && python run_onchain_analysis.py --report-only
"""

import asyncio
import argparse
import sys
import os

# Load environment variables if available (optional)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not available, rely on manually exported environment variables
    pass

# Add the crypto_pipeline to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'crypto_pipeline'))

from crypto_pipeline.collector.price_worker import (
    price_worker_on_chain_analysis,
    batch_analyze_swaps, 
    generate_roi_analysis_report,
    rich_log,
    stats,
    dashboard
)
import asyncpg

async def run_batch_mode(batch_size=50, max_batches=None):
    """Run batch analysis mode"""
    rich_log.info(f"🔄 Running BATCH MODE: batch_size={batch_size}, max_batches={max_batches}")
    
    # Connect to database
    DB = os.getenv("DB_URL")
    if not DB:
        rich_log.error("❌ DB_URL environment variable not set!")
        return
    
    try:
        pool = await asyncpg.create_pool(DB, min_size=2, max_size=6, command_timeout=120)
        
        # Run batch analysis
        batch_stats = await batch_analyze_swaps(pool, batch_size, max_batches)
        
        # Generate report
        report = await generate_roi_analysis_report(pool)
        
        # Summary
        elapsed = (batch_stats['start_time'] - batch_stats['start_time']).total_seconds()
        rich_log.info("")
        rich_log.info("🎯 BATCH ANALYSIS COMPLETE!")
        rich_log.info(f"   Total Processed: {batch_stats['total_processed']:,}")
        rich_log.info(f"   Successful: {batch_stats['successful_analyses']:,}")
        rich_log.info(f"   Failed: {batch_stats['failed_analyses']:,}")
        rich_log.info(f"   Success Rate: {batch_stats['successful_analyses']/batch_stats['total_processed']*100:.1f}%" if batch_stats['total_processed'] > 0 else "N/A")
        
        await pool.close()
        
    except Exception as e:
        rich_log.error(f"❌ Error in batch mode: {e}")

async def run_report_only():
    """Generate and display analysis report only"""
    rich_log.info("📊 Generating ON-CHAIN ANALYSIS REPORT...")
    
    DB = os.getenv("DB_URL")
    if not DB:
        rich_log.error("❌ DB_URL environment variable not set!")
        return
    
    try:
        pool = await asyncpg.create_pool(DB, min_size=1, max_size=2, command_timeout=60)
        
        # Generate comprehensive report
        report = await generate_roi_analysis_report(pool)
        
        # Save report to file
        import json
        report_file = f"onchain_analysis_report_{report['timestamp'].replace(':', '-').replace('.', '_')}.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        rich_log.info(f"📄 Report saved to: {report_file}")
        
        await pool.close()
        
    except Exception as e:
        rich_log.error(f"❌ Error generating report: {e}")

async def main():
    parser = argparse.ArgumentParser(description="On-Chain Swap Analysis Worker")
    parser.add_argument(
        '--mode', 
        choices=['continuous', 'batch'],
        default='continuous',
        help='Analysis mode: continuous (real-time) or batch (process and exit)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=50,
        help='Number of swaps to process per batch (batch mode only)'
    )
    parser.add_argument(
        '--max-batches',
        type=int,
        default=None,
        help='Maximum number of batches to process (batch mode only)'
    )
    parser.add_argument(
        '--report-only',
        action='store_true',
        help='Generate analysis report only (no processing)'
    )
    
    args = parser.parse_args()
    
    # Validate environment
    required_env = ['DB_URL', 'HELIUS_API_KEY', 'HELIUS_RPC_URL']
    missing_env = [var for var in required_env if not os.getenv(var)]
    
    if missing_env:
        rich_log.error(f"❌ Missing required environment variables: {', '.join(missing_env)}")
        rich_log.info("Please set these variables in your .env file or environment")
        return
    
    rich_log.info("🚀 ON-CHAIN SWAP ANALYSIS STARTING")
    rich_log.info("=" * 60)
    rich_log.info("✅ No USD prices needed - using pure on-chain data!")
    rich_log.info("✅ Real profit/loss calculations from matched trades")
    rich_log.info("✅ Ground truth ML training data")
    rich_log.info("=" * 60)
    
    try:
        if args.report_only:
            await run_report_only()
        elif args.mode == 'batch':
            await run_batch_mode(args.batch_size, args.max_batches)
        else:
            # Continuous mode
            rich_log.info("🔄 Running CONTINUOUS MODE - press Ctrl+C to stop")
            await price_worker_on_chain_analysis()
            
    except KeyboardInterrupt:
        rich_log.info("🛑 Analysis stopped by user")
    except Exception as e:
        rich_log.error(f"❌ Fatal error: {e}", exc_info=True)
    
    rich_log.info("🏁 On-Chain Analysis Complete!")

if __name__ == "__main__":
    asyncio.run(main()) 