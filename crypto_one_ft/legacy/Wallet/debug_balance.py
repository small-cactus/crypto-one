#!/usr/bin/env python3

import os
import base58
import dotenv
from solana.rpc.api import Client
from solana.rpc.types import TokenAccountOpts
from solders.keypair import Keypair
from solders.pubkey import Pubkey

# Load environment
dotenv.load_dotenv()

def _kp_from_secret(bs: bytes) -> Keypair:
    return Keypair.from_bytes(bs)

def load_phantom_keypair():
    key_b58 = os.getenv("PHANTOM_KEY_B58")
    if not key_b58:
        print("❌ PHANTOM_KEY_B58 not set")
        exit(1)
    return _kp_from_secret(base58.b58decode(key_b58))

def debug_token_balance():
    # Load wallet
    keypair = load_phantom_keypair()
    wallet_address = str(keypair.pubkey())
    token_mint = os.getenv("TEST_TOKEN_MINT", "TOKEN_MINT_HERE")
    
    print(f"🔍 Debugging token balance for:")
    print(f"   Wallet: {wallet_address}")
    print(f"   Token:  {token_mint}")
    print()
    
    # Connect to RPC
    rpc_url = os.getenv("RPC_URL")
    client = Client(rpc_url)
    print(f"📡 Connected to: {rpc_url}")
    print()
    
    try:
        # Check SOL balance first
        sol_balance = client.get_balance(keypair.pubkey())
        print(f"💰 SOL Balance: {sol_balance.value / 1_000_000_000:.6f} SOL")
        print()
        
        # Get all token accounts for this wallet  
        print("📋 Getting all token accounts...")
        try:
            all_accounts = client.get_token_accounts_by_owner(
                Pubkey.from_string(wallet_address)
            )
        except Exception as e:
            print(f"   Error getting all accounts: {e}")
            all_accounts = None
        
        if all_accounts and all_accounts.value:
            print(f"   Found {len(all_accounts.value)} total token accounts")
            
            for i, acc in enumerate(all_accounts.value):
                try:
                    balance_resp = client.get_token_account_balance(acc.pubkey)
                    mint_info = client.get_account_info(acc.pubkey)
                    print(f"   Account {i+1}: {acc.pubkey}")
                    print(f"     Balance: {balance_resp.value.amount}")
                    print(f"     Decimals: {balance_resp.value.decimals}")
                    print()
                except Exception as e:
                    print(f"   Account {i+1}: Error - {e}")
        else:
            print("   No token accounts found or error occurred")
        
        # Now specifically check for our token
        print(f"🎯 Checking specifically for token: {token_mint}")
        target_accounts = client.get_token_accounts_by_owner(
            Pubkey.from_string(wallet_address), 
            TokenAccountOpts(mint=Pubkey.from_string(token_mint))
        )
        
        print(f"   Found {len(target_accounts.value)} accounts for this token")
        
        total_balance = 0
        for acc in target_accounts.value:
            balance_resp = client.get_token_account_balance(acc.pubkey)
            amount = int(balance_resp.value.amount)
            total_balance += amount
            print(f"   Account: {acc.pubkey}")
            print(f"   Balance: {amount}")
            print(f"   Decimals: {balance_resp.value.decimals}")
        
        print(f"\n✅ Total balance for {token_mint}: {total_balance}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_token_balance() 
