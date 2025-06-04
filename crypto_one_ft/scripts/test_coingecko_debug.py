#!/usr/bin/env python3
"""Debug CoinGecko API responses"""
import os
import httpx
import asyncio
from dotenv import load_dotenv

load_dotenv()

COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")
COINGECKO_URL = (
    "https://api.coingecko.com/api/v3/simple/token_price/solana"
    "?contract_addresses={}&vs_currencies=usd"
    "&include_market_cap=true&include_24hr_vol=true"
    "&include_24hr_change=true&include_last_updated_at=true"
)

async def test_api():
    print(f"🔑 API Key present: {bool(COINGECKO_API_KEY)}")
    if COINGECKO_API_KEY:
        print(f"🔑 API Key preview: {COINGECKO_API_KEY[:10]}...")
    
    # Test token
    test_mint = "So11111111111111111111111111111111111111112"  # Wrapped SOL
    
    async with httpx.AsyncClient() as client:
        url = COINGECKO_URL.format(test_mint)
        headers = {}
        if COINGECKO_API_KEY:
            headers["x-cg-demo-api-key"] = COINGECKO_API_KEY
            
        print(f"\n📡 Testing CoinGecko API...")
        print(f"URL: {url[:80]}...")
        print(f"Headers: {headers}")
        
        try:
            response = await client.get(url, headers=headers, timeout=10)
            print(f"\n✅ Status: {response.status_code}")
            print(f"Headers: {dict(response.headers)}")
            
            if response.status_code == 429:
                print("\n⚠️  RATE LIMITED!")
                print(f"Response: {response.text}")
            elif response.status_code == 200:
                print("\n✅ SUCCESS!")
                print(f"Response: {response.json()}")
            else:
                print(f"\n❌ Error: {response.text}")
                
        except Exception as e:
            print(f"\n❌ Exception: {e}")

if __name__ == "__main__":
    asyncio.run(test_api()) 