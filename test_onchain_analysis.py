#!/usr/bin/env python3
"""
🧪 TEST ON-CHAIN ANALYSIS

This script tests the on-chain swap analysis functions with sample data
to ensure everything works correctly before running on the full dataset.
"""

import asyncio
import aiohttp
import json
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add crypto_pipeline to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'crypto_pipeline'))

from crypto_pipeline.collector.price_worker import (
    get_transaction_data,
    parse_swap_amounts,
    analyze_swap_transaction,
    calculate_profitability,
    rich_log
)

# Sample transaction signatures for testing (replace with real ones from your database)
SAMPLE_SIGNATURES = [
    # Add some real transaction signatures from your raw_swaps table here
    # These will be used to test the parsing logic
]

async def test_transaction_parsing():
    """Test parsing of actual transaction data"""
    rich_log.info("🧪 Testing transaction parsing...")
    
    if not SAMPLE_SIGNATURES:
        rich_log.warning("⚠️  No sample signatures provided. Please add some real transaction signatures to test with.")
        return
    
    async with aiohttp.ClientSession() as session:
        for i, signature in enumerate(SAMPLE_SIGNATURES[:3], 1):  # Test first 3
            rich_log.info(f"Testing signature {i}: {signature}")
            
            try:
                # Fetch transaction data
                tx_data = await get_transaction_data(session, signature)
                
                if tx_data:
                    rich_log.info(f"✅ Successfully fetched transaction data for {signature}")
                    
                    # Extract some basic info for testing
                    meta = tx_data.get('meta', {})
                    if meta:
                        rich_log.info(f"   Transaction fee: {meta.get('fee', 'unknown')}")
                        rich_log.info(f"   Pre-balances: {len(meta.get('preBalances', []))}")
                        rich_log.info(f"   Post-balances: {len(meta.get('postBalances', []))}")
                        rich_log.info(f"   Pre-token-balances: {len(meta.get('preTokenBalances', []))}")
                        rich_log.info(f"   Post-token-balances: {len(meta.get('postTokenBalances', []))}")
                        
                        # Check for error
                        if meta.get('err'):
                            rich_log.warning(f"   ⚠️  Transaction has error: {meta['err']}")
                        else:
                            rich_log.info(f"   ✅ Transaction successful")
                    
                else:
                    rich_log.error(f"❌ Failed to fetch transaction data for {signature}")
                    
            except Exception as e:
                rich_log.error(f"❌ Error testing signature {signature}: {e}")
            
            await asyncio.sleep(1)  # Rate limiting

def test_price_calculation():
    """Test price calculation logic with mock data"""
    rich_log.info("🧪 Testing price calculation logic...")
    
    # Mock transaction data
    mock_tx_data = {
        "meta": {
            "err": None,
            "fee": 5000,
            "preBalances": [1000000000, 500000000],  # 1 SOL, 0.5 SOL
            "postBalances": [900000000, 500000000],  # 0.9 SOL, 0.5 SOL (spent 0.1 SOL)
            "preTokenBalances": [
                {
                    "mint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
                    "uiTokenAmount": {"uiAmount": 0.0}
                }
            ],
            "postTokenBalances": [
                {
                    "mint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
                    "uiTokenAmount": {"uiAmount": 1000.0}  # Received 1000 tokens
                }
            ]
        },
        "transaction": {
            "message": {
                "accountKeys": [
                    "8BnEgHoWFysVcuFFX7QztDmzuH8r5ZFvyP3sYwn1XTh6",  # Wallet
                    "11111111111111111111111111111111"  # System program
                ]
            }
        }
    }
    
    wallet_address = "8BnEgHoWFysVcuFFX7QztDmzuH8r5ZFvyP3sYwn1XTh6"
    token_mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
    
    try:
        result = parse_swap_amounts(mock_tx_data, wallet_address, token_mint)
        
        if result['success']:
            rich_log.info("✅ Successfully parsed mock swap data:")
            rich_log.info(f"   Token delta: {result['token_delta']}")
            rich_log.info(f"   SOL delta: {result['sol_delta']}")
            rich_log.info(f"   Price in SOL: {result['price_in_sol']:.9f}")
            rich_log.info(f"   Swap type: {result['swap_type']}")
            
            # This should be a BUY: received 1000 tokens, spent 0.1 SOL
            # Price per token = 0.1 SOL / 1000 tokens = 0.0001 SOL/token
            expected_price = 0.0001
            if abs(result['price_in_sol'] - expected_price) < 1e-9:
                rich_log.info("✅ Price calculation is correct!")
            else:
                rich_log.warning(f"⚠️  Price calculation mismatch. Expected: {expected_price}, Got: {result['price_in_sol']}")
        else:
            rich_log.error(f"❌ Failed to parse mock swap data: {result.get('error')}")
            
    except Exception as e:
        rich_log.error(f"❌ Error in price calculation test: {e}")

def test_profitability_calculation():
    """Test profitability calculation logic"""
    rich_log.info("🧪 Testing profitability calculation...")
    
    test_cases = [
        (0.001, 0.002, "profit"),    # Bought at 0.001, sold at 0.002 = 100% profit
        (0.002, 0.001, "loss"),      # Bought at 0.002, sold at 0.001 = 50% loss  
        (0.001, 0.001, "neutral"),   # Bought at 0.001, sold at 0.001 = 0% neutral
        (0.001, 0.0015, "profit"),   # Bought at 0.001, sold at 0.0015 = 50% profit
    ]
    
    for buy_price, sell_price, expected_result in test_cases:
        label, roi_pct, status = calculate_profitability(buy_price, sell_price)
        
        rich_log.info(f"Buy: {buy_price:.4f} SOL, Sell: {sell_price:.4f} SOL")
        rich_log.info(f"   ROI: {roi_pct:.2%}, Label: {label}, Status: {status}")
        
        if status == expected_result:
            rich_log.info("   ✅ Correct classification")
        else:
            rich_log.warning(f"   ⚠️  Classification mismatch. Expected: {expected_result}, Got: {status}")
        
        rich_log.info("")

async def main():
    """Run all tests"""
    rich_log.info("🚀 STARTING ON-CHAIN ANALYSIS TESTS")
    rich_log.info("=" * 50)
    
    # Check environment variables
    required_env = ['HELIUS_API_KEY', 'HELIUS_RPC_URL']
    missing = [var for var in required_env if not os.getenv(var)]
    
    if missing:
        rich_log.warning(f"⚠️  Missing environment variables: {', '.join(missing)}")
        rich_log.info("Some tests may not work without proper API credentials")
    
    # Run tests
    test_profitability_calculation()
    test_price_calculation()
    
    if not missing:
        await test_transaction_parsing()
    else:
        rich_log.info("🔇 Skipping transaction parsing test due to missing credentials")
    
    rich_log.info("=" * 50)
    rich_log.info("🏁 TESTS COMPLETE!")
    rich_log.info("")
    rich_log.info("💡 To test with real data:")
    rich_log.info("   1. Add some transaction signatures to SAMPLE_SIGNATURES in this file")
    rich_log.info("   2. Run this test again to validate parsing")
    rich_log.info("   3. Then run: python run_onchain_analysis.py --mode batch --max-batches 1")

if __name__ == "__main__":
    asyncio.run(main()) 