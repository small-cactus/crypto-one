#!/usr/bin/env python3
"""Test CoinGecko API with different headers"""
import os
import httpx
import asyncio
from dotenv import load_dotenv

load_dotenv()

COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")

async def test_api():
    if not COINGECKO_API_KEY:
        print("❌ No API key found!")
        return
        
    print(f"🔑 Testing with API key: {COINGECKO_API_KEY[:10]}...")
    
    # Test with a known token (Wrapped SOL)
    test_mint = "So11111111111111111111111111111111111111112"
    base_url = f"https://api.coingecko.com/api/v3/simple/token_price/solana?contract_addresses={test_mint}&vs_currencies=usd"
    
    async with httpx.AsyncClient() as client:
        # Test 1: No header
        print("\n📡 Test 1: No API key header")
        try:
            r = await client.get(base_url, timeout=10)
            print(f"Status: {r.status_code}")
            if r.status_code == 200:
                print(f"✅ Success: {r.json()}")
            else:
                print(f"❌ Response: {r.text[:200]}")
        except Exception as e:
            print(f"❌ Error: {e}")
            
        # Test 2: Demo API key header
        print("\n📡 Test 2: x-cg-demo-api-key header")
        try:
            r = await client.get(base_url, headers={"x-cg-demo-api-key": COINGECKO_API_KEY}, timeout=10)
            print(f"Status: {r.status_code}")
            if r.status_code == 200:
                print(f"✅ Success: {r.json()}")
            else:
                print(f"❌ Response: {r.text[:200]}")
        except Exception as e:
            print(f"❌ Error: {e}")
            
        # Test 3: Pro API key header
        print("\n📡 Test 3: x-cg-pro-api-key header")
        try:
            r = await client.get(base_url, headers={"x-cg-pro-api-key": COINGECKO_API_KEY}, timeout=10)
            print(f"Status: {r.status_code}")
            if r.status_code == 200:
                print(f"✅ Success: {r.json()}")
            else:
                print(f"❌ Response: {r.text[:200]}")
        except Exception as e:
            print(f"❌ Error: {e}")
            
        # Test 4: Authorization Bearer header
        print("\n📡 Test 4: Authorization Bearer header")
        try:
            r = await client.get(base_url, headers={"Authorization": f"Bearer {COINGECKO_API_KEY}"}, timeout=10)
            print(f"Status: {r.status_code}")
            if r.status_code == 200:
                print(f"✅ Success: {r.json()}")
            else:
                print(f"❌ Response: {r.text[:200]}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_api()) 