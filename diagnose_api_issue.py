#!/usr/bin/env python3
"""
Diagnostic script to identify Helius API authentication issues
"""

import asyncio
import aiohttp
import os
import json
import time
from datetime import datetime

# Load environment variables
DB_URL = os.getenv("DB_URL")
API_KEY = os.getenv("HELIUS_API_KEY")
base_url = os.getenv("HELIUS_RPC_URL", "").rstrip("/")
if base_url.endswith("/rpc"):
    base_url = base_url[:-4]
DAS_URL = f"{base_url}/rpc"

print("🔍 HELIUS API DIAGNOSTIC TEST")
print("=" * 50)
print(f"API Key: {API_KEY[:10]}...{API_KEY[-10:] if API_KEY else 'NOT SET'}")
print(f"RPC URL: {DAS_URL}")
print(f"Base URL: {base_url}")
print("=" * 50)

async def test_basic_rpc():
    """Test basic RPC endpoint"""
    print("\n1. Testing basic RPC (getHealth)...")
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getHealth"
    }
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(url, json=payload) as resp:
                print(f"   Status: {resp.status}")
                text = await resp.text()
                print(f"   Response: {text[:200]}")
                return resp.status == 200
        except Exception as e:
            print(f"   Error: {e}")
            return False

async def test_get_transaction():
    """Test getTransaction endpoint (what price workers use)"""
    print("\n2. Testing getTransaction endpoint...")
    
    # Use a known transaction signature
    test_signature = "5JQ7Ycmw4FD1PLndMWJhmD8dNQnUWVGmgvgKKPWRNaQzHvZUJQXvVZyEHXHN5oYJh47EKgswt4tacc8p5SX7JTTL"
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getTransaction",
        "params": [
            test_signature,
            {
                "encoding": "jsonParsed",
                "maxSupportedTransactionVersion": 0
            }
        ]
    }
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(url, json=payload, timeout=10) as resp:
                print(f"   Status: {resp.status}")
                print(f"   Headers: {dict(resp.headers)}")
                text = await resp.text()
                print(f"   Response: {text[:500]}")
                
                if resp.status == 401:
                    print("\n   ⚠️  401 UNAUTHORIZED - API KEY ISSUE DETECTED!")
                    print("   Possible causes:")
                    print("   - Invalid API key")
                    print("   - API key expired")
                    print("   - Rate limit exceeded")
                    print("   - Wrong endpoint URL")
                
                return resp.status
        except Exception as e:
            print(f"   Error: {e}")
            return None

async def test_rate_limits():
    """Test rate limits by making multiple requests"""
    print("\n3. Testing rate limits...")
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    successes = 0
    failures = 0
    
    async with aiohttp.ClientSession() as session:
        for i in range(5):
            payload = {
                "jsonrpc": "2.0",
                "id": i,
                "method": "getHealth"
            }
            
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        successes += 1
                    else:
                        failures += 1
                        print(f"   Request {i+1}: Status {resp.status}")
                    
                    # Small delay
                    await asyncio.sleep(0.1)
                    
            except Exception as e:
                failures += 1
                print(f"   Request {i+1}: Error {e}")
    
    print(f"   Results: {successes} successful, {failures} failed")
    return failures == 0

async def test_alternative_endpoints():
    """Test different endpoint configurations"""
    print("\n4. Testing alternative endpoint configurations...")
    
    # Try different URL patterns
    test_urls = [
        f"{base_url}/rpc?api-key={API_KEY}",
        f"{base_url}?api-key={API_KEY}",
        f"{DAS_URL}",  # Without API key in URL
    ]
    
    headers_with_key = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getHealth"
    }
    
    async with aiohttp.ClientSession() as session:
        for i, url in enumerate(test_urls):
            print(f"\n   Test {i+1}: {url[:50]}...")
            
            # Try with API key in header if not in URL
            headers = headers_with_key if i == 2 else {"Content-Type": "application/json"}
            
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    print(f"   Status: {resp.status}")
                    if resp.status == 200:
                        print("   ✅ This configuration works!")
                        text = await resp.text()
                        data = json.loads(text)
                        if "result" in data:
                            print(f"   Response: {data}")
            except Exception as e:
                print(f"   ❌ Error: {e}")

async def check_api_key_info():
    """Try to get API key information if available"""
    print("\n5. Checking API key details...")
    
    # Some providers have endpoints to check API key status
    info_url = f"{base_url}/v0/api-key"
    
    async with aiohttp.ClientSession() as session:
        try:
            headers = {"Authorization": f"Bearer {API_KEY}"}
            async with session.get(info_url, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"   API Key Info: {json.dumps(data, indent=2)}")
                else:
                    print(f"   No API key info endpoint available (Status: {resp.status})")
        except Exception as e:
            print(f"   Info endpoint not available: {e}")

async def main():
    """Run all diagnostic tests"""
    
    # Test 1: Basic RPC
    basic_ok = await test_basic_rpc()
    
    # Test 2: Get Transaction (what price workers use)
    tx_status = await test_get_transaction()
    
    # Test 3: Rate limits
    rate_ok = await test_rate_limits()
    
    # Test 4: Alternative endpoints
    await test_alternative_endpoints()
    
    # Test 5: API key info
    await check_api_key_info()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 DIAGNOSTIC SUMMARY")
    print("=" * 50)
    
    if tx_status == 401:
        print("❌ AUTHENTICATION ISSUE CONFIRMED")
        print("\nRecommended actions:")
        print("1. Check if your API key is valid and not expired")
        print("2. Verify you haven't exceeded rate limits")
        print("3. Try using the API key in Authorization header instead of URL")
        print("4. Contact Helius support if the key should be valid")
        print("5. Get a new API key from https://helius.dev")
    elif tx_status == 200:
        print("✅ API authentication is working correctly")
        print("The 401 errors in production might be due to:")
        print("- Temporary rate limiting")
        print("- Different request patterns triggering limits")
        print("- Concurrent request limits")
    else:
        print("⚠️  Unexpected status or error")
        print("Please check your network connection and API endpoint")
    
    print("\nEnvironment variables:")
    print(f"HELIUS_API_KEY={API_KEY[:10]}...{API_KEY[-10:] if API_KEY else 'NOT SET'}")
    print(f"HELIUS_RPC_URL={os.getenv('HELIUS_RPC_URL', 'NOT SET')}")

if __name__ == "__main__":
    asyncio.run(main()) 