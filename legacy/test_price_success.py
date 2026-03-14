#!/usr/bin/env python3
"""
Test script to find tokens that actually have price data in Helius
"""

import asyncio
import aiohttp
import json
import asyncpg
import os

DB_URL = os.getenv("DB_URL", "postgresql://postgres:postgres@localhost:5432/solana")
API_KEY = os.getenv("HELIUS_API_KEY", "YOUR_HELIUS_API_KEY")
DAS_URL = os.getenv("HELIUS_RPC_URL", "https://rpc.helius.xyz/").rstrip("/")

async def test_tokens_with_prices():
    """Test a sample of tokens to see which ones have price data"""
    
    print("🔍 Finding tokens that actually have price data...")
    
    # Connect to database and get some popular token mints
    conn = await asyncpg.connect(DB_URL)
    
    # Get a diverse sample of tokens
    tokens = await conn.fetch("""
        SELECT DISTINCT mint_out, COUNT(*) as swap_count
        FROM raw_swaps 
        WHERE mint_out IS NOT NULL
        GROUP BY mint_out
        ORDER BY swap_count DESC
        LIMIT 20
    """)
    
    print(f"Testing {len(tokens)} popular tokens...")
    
    successful_tokens = []
    failed_tokens = []
    
    async with aiohttp.ClientSession() as session:
        for token_record in tokens:
            mint = token_record['mint_out']
            swap_count = token_record['swap_count']
            
            # Test the API call
            payload = {
                "jsonrpc": "2.0",
                "id": "test",
                "method": "getAsset",
                "params": {
                    "id": mint,
                    "displayOptions": {"showFungible": True}
                }
            }
            
            url = f"{DAS_URL}?api-key={API_KEY}"
            
            try:
                async with session.post(url, json=payload, timeout=10) as r:
                    if r.status != 200:
                        print(f"❌ HTTP {r.status} for {mint}")
                        failed_tokens.append((mint, f"HTTP {r.status}"))
                        continue
                        
                    data = await r.json()
                    
                    if "result" not in data or not data["result"]:
                        print(f"❌ No result for {mint}")
                        failed_tokens.append((mint, "No result"))
                        continue
                    
                    result = data["result"]
                    token_info = result.get("token_info", {})
                    price_info = token_info.get("price_info", {})
                    price = price_info.get("price_per_token")
                    
                    if price is not None:
                        print(f"✅ SUCCESS: {mint} = ${float(price):.6f} (swaps: {swap_count})")
                        successful_tokens.append((mint, float(price), swap_count))
                    else:
                        print(f"❌ No price: {mint} (swaps: {swap_count}) - token_info keys: {list(token_info.keys())}")
                        failed_tokens.append((mint, "No price_info"))
                        
            except Exception as e:
                print(f"❌ Error for {mint}: {e}")
                failed_tokens.append((mint, str(e)))
    
    await conn.close()
    
    print(f"\n🎯 RESULTS:")
    print(f"✅ Successful: {len(successful_tokens)}/{len(tokens)} tokens have price data")
    print(f"❌ Failed: {len(failed_tokens)}/{len(tokens)} tokens have no price data")
    
    if successful_tokens:
        print(f"\n💰 Tokens WITH price data:")
        for mint, price, swaps in successful_tokens[:5]:
            print(f"   {mint}: ${price:.6f} ({swaps} swaps)")
    
    if failed_tokens:
        print(f"\n❌ Tokens WITHOUT price data:")
        for mint, reason in failed_tokens[:5]:
            print(f"   {mint}: {reason}")
    
    success_rate = len(successful_tokens) / len(tokens) * 100
    print(f"\n📊 Success rate: {success_rate:.1f}%")
    
    if success_rate < 50:
        print("\n⚠️  WARNING: Low success rate suggests most tokens don't have price data in Helius")
        print("   This is expected for older/inactive tokens")
    else:
        print("\n🎉 Good! Many tokens have price data available")

if __name__ == "__main__":
    asyncio.run(test_tokens_with_prices()) 
