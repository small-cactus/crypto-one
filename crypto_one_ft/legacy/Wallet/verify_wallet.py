#!/usr/bin/env python3

import os
import base58
import dotenv
from solders.keypair import Keypair

# Load environment
dotenv.load_dotenv()

def verify_wallet_from_b58():
    print("🔍 Verifying wallet address from B58 private key...")
    print()
    
    # Get the B58 key from environment
    key_b58 = os.getenv("PHANTOM_KEY_B58")
    if not key_b58:
        print("❌ PHANTOM_KEY_B58 not found in environment")
        return
    
    print(f"📋 B58 Private Key: {key_b58[:10]}...{key_b58[-10:]}")
    print(f"📏 Key Length: {len(key_b58)} characters")
    print()
    
    try:
        # Convert B58 to bytes
        key_bytes = base58.b58decode(key_b58)
        print(f"🔢 Decoded to {len(key_bytes)} bytes")
        
        # Create keypair from bytes
        keypair = Keypair.from_bytes(key_bytes)
        wallet_address = str(keypair.pubkey())
        
        print(f"🎯 Derived Wallet Address: {wallet_address}")
        print()
        
        expected = os.getenv("EXPECTED_WALLET_ADDRESS")
        if expected:
            if wallet_address == expected:
                print("✅ Address matches expected wallet")
            else:
                print("⚠️  Address DOES NOT match expected wallet")
                print(f"   Expected: {expected}")
                print(f"   Derived:  {wallet_address}")
        
        print()
        print("🌐 Let's check the balance of the derived address...")
        
        # Check balance using curl
        import subprocess
        import json
        
        cmd = [
            'curl', '-s', '-X', 'POST', 
            '-H', 'Content-Type: application/json',
            '-d', f'{{"jsonrpc":"2.0","id":1,"method":"getBalance","params":["{wallet_address}"]}}',
            'https://api.mainnet-beta.solana.com'
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            data = json.loads(result.stdout)
            balance_lamports = data['result']['value']
            balance_sol = balance_lamports / 1_000_000_000
            print(f"💰 Balance: {balance_sol:.6f} SOL (${balance_sol * 150:.2f} @ $150/SOL)")
            
            if balance_sol > 0:
                print("✅ This wallet has SOL! The issue was elsewhere.")
            else:
                print("❌ This wallet has no SOL.")
        else:
            print(f"❌ Error checking balance: {result.stderr}")
            
    except Exception as e:
        print(f"❌ Error converting key: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_wallet_from_b58() 
