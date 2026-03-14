#!/usr/bin/env python3
"""
Test script to debug Helius API responses and understand why price fetching is failing.
"""

import asyncio
import aiohttp
import json
import os

HELIUS_API_KEY = os.getenv("HELIUS_API_KEY", "YOUR_HELIUS_API_KEY")
HELIUS_RPC_BASE = os.getenv("HELIUS_RPC_URL", "https://rpc.helius.xyz/").rstrip("/")


async def test_helius_getAsset():
    """Test the getAsset method with a known token"""
    
    url = f"{HELIUS_RPC_BASE}/?api-key={HELIUS_API_KEY}"
    
    # Test with SOL (native token) first
    sol_payload = {
        "jsonrpc": "2.0",
        "id": "test-sol",
        "method": "getAsset",
        "params": {
            "id": "So11111111111111111111111111111111111111112",  # SOL mint
            "displayOptions": {"showFungible": True}
        }
    }
    
    print("=== Testing Helius getAsset API ===")
    print(f"URL: {url}")
    print(f"Payload: {json.dumps(sol_payload, indent=2)}")
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(url, json=sol_payload, timeout=20) as r:
                print(f"\nStatus Code: {r.status}")
                print(f"Headers: {dict(r.headers)}")
                
                text = await r.text()
                print(f"\nRaw Response: {text[:1000]}...")
                
                try:
                    data = json.loads(text)
                    print(f"\nParsed JSON:")
                    print(json.dumps(data, indent=2)[:2000])
                    
                    # Check for price info specifically
                    if "result" in data and data["result"]:
                        result = data["result"]
                        print(f"\n=== PRICE ANALYSIS ===")
                        print(f"Token info: {result.get('token_info', 'NOT FOUND')}")
                        
                        token_info = result.get("token_info", {})
                        if token_info:
                            print(f"Price info: {token_info.get('price_info', 'NOT FOUND')}")
                            print(f"Available fields: {list(token_info.keys())}")
                        
                except json.JSONDecodeError as e:
                    print(f"JSON Parse Error: {e}")
                    
        except Exception as e:
            print(f"Request Error: {e}")

async def test_random_swap_token():
    """Test with an actual token from the database"""
    
    # Let's test with a real token from our swaps
    print("\n=== Testing with Real Swap Token ===")
    
    test_payload = {
        "jsonrpc": "2.0", 
        "id": "test-swap-token",
        "method": "getAsset",
        "params": {
            "id": "8HGyAAB1yoM1ttS7pXjHMa3dukTFGQggnFFH3hJZgzQh",  # Token from the output
            "displayOptions": {"showFungible": True}
        }
    }
    
    url = f"{HELIUS_RPC_BASE}/?api-key={HELIUS_API_KEY}"
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(url, json=test_payload, timeout=20) as r:
                print(f"Status: {r.status}")
                text = await r.text()
                print(f"Response: {text[:1500]}")
                
                try:
                    data = json.loads(text)
                    print(f"\nFormatted Response:")
                    print(json.dumps(data, indent=2)[:2000])
                except:
                    print("Failed to parse as JSON")
                    
        except Exception as e:
            print(f"Error: {e}")

async def main():
    print("🔍 DEBUGGING HELIUS API PRICE FETCHING")
    print("=" * 60)
    
    await test_helius_getAsset()
    await test_random_swap_token()
    
    print("\n" + "=" * 60)
    print("🎯 CONCLUSION: Check the output above to see what price data is available")

if __name__ == "__main__":
    asyncio.run(main()) 
