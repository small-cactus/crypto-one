import os
import asyncio
import aiohttp
import json
import logging
import asyncpg
from pprint import pprint

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Environment variables
DB_URL = os.getenv("DB_URL", "postgresql://postgres:postgres@localhost:5432/solana")
API_KEY = os.getenv("HELIUS_API_KEY", "22b14e4e-5245-4c2b-952b-c0cfa697ee24")
BASE_URL = os.getenv("HELIUS_RPC_URL", "https://rpc.helius.xyz/").rstrip("/")
if BASE_URL.endswith("/rpc"):
    BASE_URL = BASE_URL[:-4]
DAS_URL = f"{BASE_URL}/rpc"

async def fetch_swap_info():
    """Fetch a sample swap from database and analyze its token structure"""
    try:
        # Connect to the database
        conn = await asyncpg.connect(DB_URL)
        
        # Get a sample swap that's missing price data
        swaps = await conn.fetch("""
            SELECT id, mint_out
            FROM raw_swaps
            WHERE price_out_usd_at_trade IS NULL
            LIMIT 1
        """)
        
        print("\n--- SWAPS FROM DATABASE ---\n")
        for swap in swaps:
            print(swap)
        print("\n--- END SWAPS ---\n")
        
        if not swaps:
            print("No swaps found without prices.")
            return
            
        # Use the first swap mint for testing
        mint = swaps[0]['mint_out']
        
        # Also test with a known working token (based on logs)
        working_mint = "11UWkTuhDK4wkzJzpYu7WnztNcwocNVZFPxVyhEpump"
        
        # Close the database connection
        await conn.close()
        
        # Now test both API methods on both tokens
        async with aiohttp.ClientSession() as session:
            # Test original token
            print("\n\n==== TESTING WITH ORIGINAL TOKEN ====\n")
            # Test 1: getAsset with default parameters
            await test_get_asset(session, mint)
            
            # Test 2: getAsset with showFungible=true
            await test_get_asset_with_fungible(session, mint)
            
            # Test working token
            print("\n\n==== TESTING WITH KNOWN WORKING TOKEN ====\n")
            # Test 3: getAsset with default parameters (working token)
            await test_get_asset(session, working_mint)
            
            # Test 4: getAsset with showFungible=true (working token)
            await test_get_asset_with_fungible(session, working_mint)
            
    except Exception as e:
        logging.error(f"Error in fetch_swap_info: {e}")

async def test_get_asset(session, mint):
    """Test the getAsset method (single token)"""
    print(f"\n--- TESTING getAsset FOR {mint} ---\n")
    
    payload = {
        "jsonrpc": "2.0",
        "id": "getAsset",
        "method": "getAsset",
        "params": {
            "id": mint
        }
    }
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    async with session.post(url, json=payload, timeout=20) as r:
        text = await r.text()
        print(f"--- RAW RESPONSE FOR {mint} ---\n")
        print(text[:1000] + "..." if len(text) > 1000 else text)  # Truncate long responses
        print(f"\n--- RAW RESPONSE END FOR {mint} ---\n")
        
        try:
            data = json.loads(text)
            print(f"\n--- PARSED JSON FOR {mint} ---\n")
            print(json.dumps(data, indent=2)[:2000] + "..." if len(json.dumps(data, indent=2)) > 2000 else json.dumps(data, indent=2))  # Truncate long responses
            print(f"\n--- PARSED JSON END FOR {mint} ---\n")
            
            # Check for token_info and price fields
            if "result" in data and isinstance(data["result"], dict):
                result = data["result"]
                token_info = result.get("token_info", {})
                
                print(f"\n--- TOKEN INFO STRUCTURE ---\n")
                print("Has token_info:", "token_info" in result)
                if token_info:
                    print("token_info keys:", list(token_info.keys()))
                    
                    # Check for price info structure (both possible paths)
                    print("\nChecking price_info path:")
                    price_info = token_info.get("price_info", {})
                    print("Has price_info:", "price_info" in token_info)
                    if price_info:
                        print("price_info keys:", list(price_info.keys()))
                        print("price_per_token value:", price_info.get("price_per_token"))
                    
                    print("\nChecking priceInfo path:")
                    price_info_alt = token_info.get("priceInfo", {})
                    print("Has priceInfo:", "priceInfo" in token_info)
                    if price_info_alt:
                        print("priceInfo keys:", list(price_info_alt.keys()))
                        print("price value:", price_info_alt.get("price"))
            
            print("\n--- END TOKEN INFO STRUCTURE ---\n")
            
        except json.JSONDecodeError:
            print("Failed to parse JSON response")

async def test_get_asset_with_fungible(session, mint):
    """Test the getAsset method with showFungible=true parameter"""
    print(f"\n--- TESTING getAsset WITH showFungible=true FOR {mint} ---\n")
    
    payload = {
        "jsonrpc": "2.0",
        "id": "getAsset",
        "method": "getAsset",
        "params": {
            "id": mint,
            "displayOptions": {
                "showFungible": True
            }
        }
    }
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    async with session.post(url, json=payload, timeout=20) as r:
        text = await r.text()
        print(f"--- RAW RESPONSE WITH showFungible=true FOR {mint} ---\n")
        print(text[:1000] + "..." if len(text) > 1000 else text)  # Truncate long responses
        print(f"\n--- RAW RESPONSE END WITH showFungible=true FOR {mint} ---\n")
        
        try:
            data = json.loads(text)
            print(f"\n--- PARSED JSON WITH showFungible=true FOR {mint} ---\n")
            print(json.dumps(data, indent=2)[:2000] + "..." if len(json.dumps(data, indent=2)) > 2000 else json.dumps(data, indent=2))  # Truncate long responses
            print(f"\n--- PARSED JSON END WITH showFungible=true FOR {mint} ---\n")
            
            # Check for token_info and price fields
            if "result" in data and isinstance(data["result"], dict):
                result = data["result"]
                token_info = result.get("token_info", {})
                
                print(f"\n--- TOKEN INFO STRUCTURE WITH showFungible=true ---\n")
                print("Has token_info:", "token_info" in result)
                if token_info:
                    print("token_info keys:", list(token_info.keys()))
                    
                    # Check for price info structure (both possible paths)
                    print("\nChecking price_info path:")
                    price_info = token_info.get("price_info", {})
                    print("Has price_info:", "price_info" in token_info)
                    if price_info:
                        print("price_info keys:", list(price_info.keys()))
                        print("price_per_token value:", price_info.get("price_per_token"))
                    
                    print("\nChecking priceInfo path:")
                    price_info_alt = token_info.get("priceInfo", {})
                    print("Has priceInfo:", "priceInfo" in token_info)
                    if price_info_alt:
                        print("priceInfo keys:", list(price_info_alt.keys()))
                        print("price value:", price_info_alt.get("price"))
            
            print("\n--- END TOKEN INFO STRUCTURE WITH showFungible=true ---\n")
            
        except json.JSONDecodeError:
            print("Failed to parse JSON response")

if __name__ == "__main__":
    asyncio.run(fetch_swap_info()) 