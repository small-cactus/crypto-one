#!/usr/bin/env python3
"""Test WebSocket connection to Helius"""

import asyncio
import websockets
import json
import os
from dotenv import load_dotenv

load_dotenv()

async def test_connection():
    api_key = os.getenv("HELIUS_API_KEY")
    if not api_key:
        print("❌ HELIUS_API_KEY not found in environment")
        return
    
    url = f"wss://rpc.helius.xyz/?api-key={api_key}"
    print(f"🔌 Connecting to Helius WebSocket...")
    print(f"   URL: wss://rpc.helius.xyz/?api-key={api_key[:8]}...")
    
    try:
        async with websockets.connect(url, ping_interval=20) as ws:
            print("✅ Connected successfully!")
            
            # Send subscription
            sub_msg = {
                "id": 1,
                "jsonrpc": "2.0",
                "method": "logsSubscribe",
                "params": [
                    {"mentions": ["JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"]},
                    {"commitment": "finalized"}
                ]
            }
            
            print("📤 Sending subscription request...")
            await ws.send(json.dumps(sub_msg))
            
            print("⏳ Waiting for response (10 seconds)...")
            try:
                response = await asyncio.wait_for(ws.recv(), timeout=10.0)
                data = json.loads(response)
                print(f"📥 Received: {json.dumps(data, indent=2)}")
                
                if "result" in data:
                    print("✅ Subscription successful!")
                else:
                    print("⚠️  Unexpected response")
                    
            except asyncio.TimeoutError:
                print("⏱️  No response in 10 seconds (this might be normal if no swaps are happening)")
                
    except Exception as e:
        print(f"❌ Connection failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_connection()) 