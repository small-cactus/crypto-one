#!/usr/bin/env python3
"""
Test the price worker API calls with a real swap from the database
This will help diagnose why we're getting 401 errors
"""

import asyncio
import asyncpg
import aiohttp
import os
import json
from datetime import datetime

# Environment variables
DB_URL = os.getenv("DB_URL")
API_KEY = os.getenv("HELIUS_API_KEY")
base_url = os.getenv("HELIUS_RPC_URL", "").rstrip("/")
if base_url.endswith("/rpc"):
    base_url = base_url[:-4]
DAS_URL = f"{base_url}/rpc"

print("🔍 PRICE WORKER API TEST")
print("=" * 60)
print(f"API Key: {API_KEY[:10]}...{API_KEY[-10:] if API_KEY else 'NOT SET'}")
print(f"RPC URL: {DAS_URL}")
print("=" * 60)

async def get_real_swap():
    """Get a real swap from the database to test with"""
    print("\n1. Fetching a real swap from database...")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Get a recent swap that needs processing
    swap = await conn.fetchrow("""
        SELECT id, tx_sig, mint_out, wallet_pk, block_time
        FROM raw_swaps
        WHERE tx_sig IS NOT NULL 
          AND price_in_sol IS NULL
          AND (analysis_source IS NULL OR analysis_source = '')
          AND block_time < NOW() - INTERVAL '1 hour'
        ORDER BY block_time DESC
        LIMIT 1
    """)
    
    await conn.close()
    
    if swap:
        print(f"   Found swap ID: {swap['id']}")
        print(f"   Transaction: {swap['tx_sig']}")
        print(f"   Wallet: {swap['wallet_pk']}")
        print(f"   Token: {swap['mint_out']}")
        print(f"   Time: {swap['block_time']}")
        return dict(swap)
    else:
        print("   ❌ No unprocessed swaps found in database")
        return None

async def test_getTransaction_raw(session, signature):
    """Test the raw getTransaction RPC call"""
    print(f"\n2. Testing raw getTransaction for {signature[:20]}...")
    
    # Try different URL patterns
    test_configs = [
        {
            "name": "URL with API key",
            "url": f"{DAS_URL}?api-key={API_KEY}",
            "headers": {"Content-Type": "application/json"}
        },
        {
            "name": "URL without API key + Bearer header",
            "url": DAS_URL,
            "headers": {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {API_KEY}"
            }
        },
        {
            "name": "URL without API key + X-API-Key header",
            "url": DAS_URL,
            "headers": {
                "Content-Type": "application/json",
                "X-API-Key": API_KEY
            }
        }
    ]
    
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getTransaction",
        "params": [
            signature,
            {
                "encoding": "jsonParsed",
                "maxSupportedTransactionVersion": 0
            }
        ]
    }
    
    for config in test_configs:
        print(f"\n   Testing {config['name']}...")
        print(f"   URL: {config['url'][:50]}...")
        print(f"   Headers: {config['headers']}")
        
        try:
            async with session.post(config['url'], json=payload, headers=config['headers'], timeout=10) as resp:
                print(f"   Status: {resp.status}")
                print(f"   Response headers: {dict(resp.headers)}")
                
                text = await resp.text()
                print(f"   Response body (first 500 chars): {text[:500]}")
                
                if resp.status == 200:
                    print("   ✅ SUCCESS! This configuration works")
                    data = json.loads(text)
                    if "result" in data and data["result"]:
                        print("   ✅ Transaction data retrieved successfully")
                        return True, config, data
                    else:
                        print("   ⚠️  Got 200 but no transaction data")
                elif resp.status == 401:
                    print("   ❌ 401 UNAUTHORIZED - Authentication failed")
                    # Try to parse error message
                    try:
                        error_data = json.loads(text)
                        if "error" in error_data:
                            print(f"   Error message: {error_data['error']}")
                    except:
                        pass
                elif resp.status == 429:
                    print("   ⚠️  429 TOO MANY REQUESTS - Rate limited")
                else:
                    print(f"   ❌ Unexpected status: {resp.status}")
                    
        except asyncio.TimeoutError:
            print("   ❌ Request timed out")
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    return False, None, None

async def test_price_worker_logic(session, swap_data):
    """Test the exact logic used by price workers"""
    print(f"\n3. Testing price worker logic for swap {swap_data['id']}...")
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getTransaction",
        "params": [
            swap_data['tx_sig'],
            {
                "encoding": "jsonParsed",
                "maxSupportedTransactionVersion": 0
            }
        ]
    }
    
    print(f"   URL: {url}")
    print(f"   Payload: {json.dumps(payload, indent=2)}")
    
    try:
        async with session.post(url, json=payload, timeout=10) as resp:
            print(f"   Status: {resp.status}")
            text = await resp.text()
            
            if resp.status == 401:
                print("   ❌ 401 ERROR - This is why price workers are failing!")
                print(f"   Full response: {text}")
                
                # Check rate limit headers
                rate_limit_headers = {
                    k: v for k, v in resp.headers.items() 
                    if 'rate' in k.lower() or 'limit' in k.lower()
                }
                if rate_limit_headers:
                    print(f"   Rate limit headers: {rate_limit_headers}")
                    
            elif resp.status == 200:
                print("   ✅ Success! Transaction retrieved")
                data = json.loads(text)
                
                # Try to parse like price worker does
                if "result" in data and data["result"]:
                    result = data["result"]
                    meta = result.get("meta", {})
                    
                    print(f"   Transaction success: {not meta.get('err')}")
                    print(f"   Pre-token balances: {len(meta.get('preTokenBalances', []))}")
                    print(f"   Post-token balances: {len(meta.get('postTokenBalances', []))}")
                    
                    # Extract token changes for the wallet
                    pre_balances = meta.get("preTokenBalances", [])
                    post_balances = meta.get("postTokenBalances", [])
                    
                    wallet_changes = []
                    for post in post_balances:
                        if post.get("owner") == swap_data['wallet_pk']:
                            mint = post.get("mint")
                            post_amount = float(post.get("uiTokenAmount", {}).get("uiAmount", 0))
                            
                            # Find pre amount
                            pre_amount = 0
                            for pre in pre_balances:
                                if pre.get("owner") == swap_data['wallet_pk'] and pre.get("mint") == mint:
                                    pre_amount = float(pre.get("uiTokenAmount", {}).get("uiAmount", 0))
                                    break
                            
                            if post_amount != pre_amount:
                                wallet_changes.append({
                                    "mint": mint,
                                    "change": post_amount - pre_amount,
                                    "is_target": mint == swap_data['mint_out']
                                })
                    
                    print(f"   Token changes for wallet: {len(wallet_changes)}")
                    for change in wallet_changes:
                        print(f"     - {change['mint'][:8]}...: {change['change']:+.6f} {'(TARGET)' if change['is_target'] else ''}")
                        
            else:
                print(f"   ❌ Unexpected status: {resp.status}")
                print(f"   Response: {text[:500]}")
                
    except Exception as e:
        print(f"   ❌ Error: {e}")

async def test_alternative_endpoints():
    """Test alternative Helius endpoints"""
    print("\n4. Testing alternative Helius endpoints...")
    
    # Test different Helius endpoints
    endpoints = [
        "https://mainnet.helius-rpc.com",
        "https://rpc.helius.xyz",
        "https://api.helius.xyz",
        base_url  # Current configured endpoint
    ]
    
    async with aiohttp.ClientSession() as session:
        for endpoint in endpoints:
            print(f"\n   Testing endpoint: {endpoint}")
            
            url = f"{endpoint}/rpc?api-key={API_KEY}" if not endpoint.endswith("/rpc") else f"{endpoint}?api-key={API_KEY}"
            
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getHealth"
            }
            
            try:
                async with session.post(url, json=payload, timeout=5) as resp:
                    print(f"   Status: {resp.status}")
                    if resp.status == 200:
                        print("   ✅ This endpoint works!")
                    elif resp.status == 401:
                        print("   ❌ 401 - Authentication failed on this endpoint")
                    else:
                        print(f"   Status: {resp.status}")
            except Exception as e:
                print(f"   ❌ Error: {e}")

async def check_rate_limits():
    """Check current rate limit status"""
    print("\n5. Checking rate limit status...")
    
    # Make a simple request and check headers
    url = f"{DAS_URL}?api-key={API_KEY}"
    payload = {"jsonrpc": "2.0", "id": 1, "method": "getHealth"}
    
    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload) as resp:
            print(f"   Status: {resp.status}")
            
            # Look for rate limit headers
            interesting_headers = [
                "x-ratelimit-limit",
                "x-ratelimit-remaining", 
                "x-ratelimit-reset",
                "ratelimit-limit",
                "ratelimit-remaining",
                "ratelimit-reset",
                "x-rate-limit-limit",
                "x-rate-limit-remaining",
                "x-rate-limit-reset"
            ]
            
            print("   Rate limit headers:")
            for header in resp.headers:
                if any(h in header.lower() for h in ["rate", "limit"]):
                    print(f"     {header}: {resp.headers[header]}")

async def main():
    """Run all tests"""
    
    if not all([DB_URL, API_KEY, DAS_URL]):
        print("❌ Missing required environment variables")
        return
    
    # Get a real swap from database
    swap_data = await get_real_swap()
    if not swap_data:
        print("\n⚠️  No swap data to test with. Adding a test transaction signature...")
        swap_data = {
            "id": 0,
            "tx_sig": "5JQ7Ycmw4FD1PLndMWJhmD8dNQnUWVGmgvgKKPWRNaQzHvZUJQXvVZyEHXHN5oYJh47EKgswt4tacc8p5SX7JTTL",
            "wallet_pk": "7uGJYhLqd5Y5SdcsoLGQzkHmdLmr9tBq3wt9Q1PjzGzE",
            "mint_out": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
            "block_time": datetime.now()
        }
    
    async with aiohttp.ClientSession() as session:
        # Test raw getTransaction
        success, working_config, tx_data = await test_getTransaction_raw(session, swap_data['tx_sig'])
        
        # Test price worker logic
        await test_price_worker_logic(session, swap_data)
        
        # Test alternative endpoints
        await test_alternative_endpoints()
        
        # Check rate limits
        await check_rate_limits()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    if not success:
        print("❌ ALL API CONFIGURATIONS FAILED")
        print("\nPossible issues:")
        print("1. API key is invalid or expired")
        print("2. API key has exhausted its credits/quota")
        print("3. IP address is rate limited or blocked")
        print("4. Wrong API endpoint for this key")
        print("\nRecommended actions:")
        print("1. Check your Helius dashboard for API key status")
        print("2. Try generating a new API key")
        print("3. Contact Helius support with these test results")
        print("4. Consider using a different RPC provider temporarily")
    else:
        print("✅ API IS WORKING")
        print(f"\nWorking configuration: {working_config['name']}")
        print("\nThe issue might be:")
        print("1. Too many concurrent requests from multiple workers")
        print("2. Temporary rate limiting due to burst traffic")
        print("3. Need to use the working configuration in price workers")

if __name__ == "__main__":
    asyncio.run(main()) 