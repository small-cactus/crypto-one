#!/usr/bin/env python
"""
Simple script to test Helius API connection
"""
import os
import asyncio
import aiohttp
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def test_helius_api():
    # Get base URL with /rpc fix
    base = os.getenv("HELIUS_RPC_URL", "").rstrip("/")
    if base.endswith("/rpc"):
        base = base[:-4]
    url = f"{base}/rpc?api-key={os.getenv('HELIUS_API_KEY')}"
    
    # Test asset (SOL)
    sol_mint = "So11111111111111111111111111111111111111112"
    
    # Test getAsset (single)
    payload_single = {
        "jsonrpc": "2.0",
        "id": "1",
        "method": "getAsset",
        "params": {"id": sol_mint}
    }
    
    # Test getAssetBatch (multiple)
    payload_batch = {
        "jsonrpc": "2.0",
        "id": "getAssetBatch",
        "method": "getAssetBatch",
        "params": {"ids": [sol_mint]}
    }
    
    logging.info(f"Testing Helius API connection to: {url}")
    
    async with aiohttp.ClientSession() as session:
        # Test single asset
        logging.info("Testing getAsset (single asset)...")
        async with session.post(url, json=payload_single) as response:
            status = response.status
            text = await response.text()
            logging.info(f"Status: {status}")
            
            try:
                data = json.loads(text)
                if "error" in data:
                    logging.error(f"Error in response: {data['error']}")
                else:
                    asset = data.get("result", {})
                    price_info = asset.get("token_info", {}).get("priceInfo", {})
                    logging.info(f"Asset found: {asset.get('id')}")
                    logging.info(f"Price: ${price_info.get('price')}")
            except Exception as e:
                logging.error(f"Error parsing response: {e}")
                logging.error(f"Response text: {text[:200]}...")
        
        # Test batch
        logging.info("Testing getAssetBatch (batch of assets)...")
        async with session.post(url, json=payload_batch) as response:
            status = response.status
            text = await response.text()
            logging.info(f"Status: {status}")
            
            try:
                data = json.loads(text)
                if "error" in data:
                    logging.error(f"Error in response: {data['error']}")
                elif data.get("result") is None:
                    logging.error("Result is null")
                    logging.error(f"Full response: {text}")
                else:
                    assets = data.get("result", [])
                    logging.info(f"Assets found: {len(assets)}")
                    for asset in assets:
                        price_info = asset.get("token_info", {}).get("priceInfo", {})
                        logging.info(f"Asset: {asset.get('id')}, Price: ${price_info.get('price')}")
            except Exception as e:
                logging.error(f"Error parsing response: {e}")
                logging.error(f"Response text: {text[:200]}...")

if __name__ == "__main__":
    if not os.getenv("HELIUS_API_KEY"):
        logging.error("HELIUS_API_KEY environment variable not set. Please set it before running this script.")
    elif not os.getenv("HELIUS_RPC_URL"):
        logging.error("HELIUS_RPC_URL environment variable not set. Please set it before running this script.")
    else:
        asyncio.run(test_helius_api()) 