#!/usr/bin/env python3
"""
Dependencies:
solana>=0.31.0
solders>=0.17.0
requests>=2.31.0

Environment variables required:
  RPC_URL      – Solana RPC endpoint (e.g. https://api.mainnet-beta.solana.com)
  SECRET_KEY   – Base-64-encoded 64-byte Solana keypair secret

Optional environment variables:
  SLIPPAGE_BPS     – Max slippage in basis points (default 50 ⇢ 0.50 %)
  AMOUNT_LAMPORTS  – Trade size in lamports (default 1 SOL = 1_000_000_000)

Usage:
  python3 solana_swap.py buy  <TOKEN_MINT>
  python3 solana_py sell <TOKEN_MINT>
"""

import argparse
import base64
import json
import logging
import os
import sys
import time
import asyncio # NEW
from typing import Dict

import requests
from solana.rpc.api import Client
from solana.rpc.types import TxOpts, TokenAccountOpts
from solana.rpc.websocket_api import connect # NEW
# pick the first path that works in this runtime
try:
    from solana.versioned.transaction import VersionedTransaction
except ImportError:
    try:
        from solana.transaction import VersionedTransaction
    except ImportError:
        from solders.transaction import VersionedTransaction        # 0.35–0.36
from solders.message import to_bytes_versioned
import base58  # NEW – for Phantom keys
import dotenv  # for .env support
from solana.rpc.commitment import Confirmed
from solders.keypair import Keypair
from solders.signature import Signature  # NEW - for debug signature
from solana.rpc.core import RPCException
from solana.exceptions import SolanaRpcException # NEW - for RPC errors
from solders.pubkey import Pubkey # NEW - for Pubkey conversion

# Configure logging first
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING) # NEW

# ---------------------------------------------------------------------------
# Config (override via environment)
# ---------------------------------------------------------------------------

RPC_URL = os.getenv("RPC_URL", "https://api.mainnet-beta.solana.com")
SECRET_KEY_B64 = os.getenv("SECRET_KEY")                # required
SLIPPAGE_BPS = int(os.getenv("SLIPPAGE_BPS", "50"))     # 0.50 % default
AMOUNT_LAMPORTS = int(os.getenv("AMOUNT_LAMPORTS", "1000000000"))  # 1 SOL

DEFAULT_SOL_MINT = "SOL_MINT_PLACEHOLDER"

JUPITER_QUOTE_URL = "https://quote-api.jup.ag/v6/quote"
JUPITER_SWAP_URL  = "https://quote-api.jup.ag/v6/swap"

# ---------------------------------------------------------------------------
# CLI & helpers
# ---------------------------------------------------------------------------

# Load .env file
dotenv.load_dotenv()

def load_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Atomic SOL⇄SPL swap via Jupiter")
    parser.add_argument("action", choices=["buy", "sell"],
                        help='buy = SOL→token,  sell = token→SOL')
    parser.add_argument("token_mint", help="SPL token mint to buy or sell")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (mock wallet and client)")
    parser.add_argument("--phantom", action="store_true", help="Use Phantom wallet (PHANTOM_KEY_B58)")
    parser.add_argument("--amount", type=float, default=None, help="Amount in SOL to buy or sell. For sell, omit to sell all.")
    return parser.parse_args()


def _kp_from_secret(bs: bytes) -> Keypair:
    # solders.Keypair expects the raw 64-byte secret-key buffer
    return Keypair.from_bytes(bs)


def load_keypair(debug: bool = False, use_phantom: bool = False) -> Keypair:
    if debug:
        class Mock:
            def pubkey(self): return DEFAULT_SOL_MINT
        return Mock()

    if use_phantom:
        key_b58 = os.getenv("PHANTOM_KEY_B58")
        if not key_b58:
            sys.exit("❌  PHANTOM_KEY_B58 not set")
        kp = _kp_from_secret(base58.b58decode(key_b58))
        logger.info(f"Loaded Phantom Keypair: {kp.pubkey()}")
        return kp

    if SECRET_KEY_B64:
        return _kp_from_secret(base64.b64decode(SECRET_KEY_B64))

    # fall-back: try Phantom even if --phantom wasn't passed
    key_b58 = os.getenv("PHANTOM_KEY_B58")
    if key_b58:
        return _kp_from_secret(base58.b58decode(key_b58))

    sys.exit("❌  No valid wallet secret found")


def get_quote(input_mint: str, output_mint: str,
              amount: int = AMOUNT_LAMPORTS,
              slippage_bps: int = SLIPPAGE_BPS) -> str:
    params = {
        "inputMint":  input_mint,
        "outputMint": output_mint,
        "amount":     amount,
        "slippageBps": slippage_bps,
    }
    r = requests.get(JUPITER_QUOTE_URL, params=params, timeout=10)
    try:
        r.raise_for_status()
    except requests.exceptions.HTTPError as e:
        print(f"[ERROR] Jupiter API returned {r.status_code}: {r.text}")
        raise
    return r.text  # Return raw JSON string


def get_swap_tx(quote: str, user_pubkey: str, priority_fee: str = "auto") -> str:
    # quote is a raw JSON string
    body = {
        "quoteResponse":   json.loads(quote),
        "userPublicKey":   user_pubkey,
        "wrapAndUnwrapSol": True,
        "asLegacyTransaction": True,
        "prioritizationFeeLamports": priority_fee  # "auto" or specific amount like 20000
    }
    print("[DEBUG] Swap request body:", json.dumps(body, indent=2))
    r = requests.post(JUPITER_SWAP_URL, json=body, timeout=10)
    try:
        r.raise_for_status()
    except requests.exceptions.HTTPError as e:
        print(f"[ERROR] Jupiter API returned {r.status_code}: {r.text}")
        raise
    return r.json()["swapTransaction"]        # base-64 v0 tx


def sign_and_send(raw_tx_b64: str, kp: Keypair, client: Client, debug: bool = False, max_retries: int = 10, retry_delay: float = 10.0):
    """Signs and sends a transaction.

    Returns the signature if sent successfully, otherwise raises an exception.
    """
    logger.info("Signing & sending transaction …")

    if debug:
        print("[DEBUG] Dry-run; not broadcasting.")
        return "DEBUG_SIGNATURE_PLACEHOLDER"

    tx = VersionedTransaction.from_bytes(base64.b64decode(raw_tx_b64))

    # Get the message from the transaction to sign
    message_bytes = to_bytes_versioned(tx.message)

    # Create a mutable list of signatures from the transaction's current signatures (tuple)
    signatures = list(tx.signatures)

    # Sign the message and set the signature
    signatures[0] = kp.sign_message(message_bytes)

    # Set the updated signatures back to the transaction object
    tx.signatures = tuple(signatures)

    for i in range(max_retries):
        try:
            resp = client.send_raw_transaction(
                bytes(tx),
                opts=TxOpts(skip_preflight=True, preflight_commitment="finalized")
            )
            sig = resp.value
            logger.info(f"Transaction sent. Signature: {sig}")
            return sig
        except (RPCException, SolanaRpcException) as e:
            logger.warning(f"Error sending transaction (attempt {i+1}/{max_retries}): {e}")
            time.sleep(retry_delay * (i + 1)) # Exponential backoff
        except Exception as e:
            logger.error(f"An unexpected error occurred during send: {e}")
            raise

    logger.error(f"Failed to send transaction after {max_retries} retries.") # NEW
    raise RPCException("Failed to send transaction after multiple retries.")

async def wait_finalized(sig: Signature, rpc_url: str):
    """Waits for a transaction to be confirmed using websockets (not finalized for speed)."""
    wss_url = rpc_url.replace("https://", "wss://")
    logger.info(f"Attempting to confirm transaction via websocket: {sig}")
    try:
        async with connect(wss_url) as ws:
            # Use "confirmed" instead of "finalized" for much faster response (~1s vs ~13s)
            sub = await ws.signature_subscribe(sig, commitment="confirmed")
            await ws.recv()  # This returns once the transaction is confirmed
            logger.info(f"Confirmed transaction via websocket: https://solscan.io/tx/{sig}")
    except asyncio.TimeoutError:
        logger.error(f"Websocket confirmation timed out for transaction: {sig}")
        raise RPCException(f"Websocket confirmation timed out for transaction: {sig}")
    except Exception as e:
        logger.error(f"An unexpected error occurred during websocket confirmation: {e}")
        raise RPCException(f"Failed to confirm transaction via websocket: {e}")


def get_token_account_balance_helius(owner_pubkey, token_mint):
    """Alternative method using Helius API to get token balance"""
    try:
        helius_api_key = os.getenv("HELIUS_API_KEY")
        if not helius_api_key:
            return None
            
        url = f"https://api.helius.xyz/v0/addresses/{owner_pubkey}/balances?api-key={helius_api_key}"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            tokens = data.get("tokens", [])
            for token in tokens:
                if token.get("mint") == token_mint:
                    amount = int(token.get("amount", 0))
                    logger.info(f"Found balance via Helius API: {amount}")
                    return amount
            logger.info("Token not found in Helius response")
            return 0
        else:
            logger.warning(f"Helius API returned {response.status_code}: {response.text}")
            return None
    except Exception as e:
        logger.error(f"Error using Helius API: {e}")
        return None

def get_token_account_balance(client, owner_pubkey, token_mint):
    """Returns the token balance in base units (not SOL)"""
    try:
        logger.info(f"Checking token balance for mint: {token_mint}")
        logger.info(f"Owner pubkey: {owner_pubkey}")
        
        # First try Helius API if available
        helius_balance = get_token_account_balance_helius(owner_pubkey, token_mint)
        if helius_balance is not None:
            return helius_balance
        
        # Fallback to Solana RPC
        logger.info("Falling back to Solana RPC for balance check...")
        
        # Get token accounts for the owner with the specific mint
        # Use "processed" commitment to see accounts immediately after creation
        resp = client.get_token_accounts_by_owner(
            Pubkey.from_string(owner_pubkey), 
            TokenAccountOpts(mint=Pubkey.from_string(token_mint)),
            commitment="processed"
        )
        
        logger.info(f"Token accounts response: {resp}")
        
        if not resp.value:
            logger.info("No token accounts found")
            return 0
            
        # Sum all balances (in case of multiple accounts)
        total = 0
        for acc in resp.value:
            try:
                # Extract the pubkey properly - it should be in acc.pubkey
                acc_pubkey = acc.pubkey
                logger.info(f"Getting balance for account: {acc_pubkey}")
                
                # Get the token account balance
                balance_resp = client.get_token_account_balance(acc_pubkey)
                logger.info(f"Balance response: {balance_resp}")
                
                # Extract the amount from the response
                if balance_resp.value and hasattr(balance_resp.value, 'amount'):
                    amount = int(balance_resp.value.amount)
                    logger.info(f"Found balance: {amount}")
                    total += amount
                else:
                    logger.warning(f"No balance found for account {acc_pubkey}")
                    
            except Exception as e:
                logger.error(f"Error getting balance for account {acc.pubkey}: {str(e)}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
        logger.info(f"Total token balance: {total}")
        return total
        
    except Exception as e:
        logger.error(f"Error getting token account balance: {str(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 0

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

async def main() -> None: # Changed to async
    args = load_args()

    log = logger # Use the globally configured logger # NEW

    debug = getattr(args, "debug", False)
    use_phantom = getattr(args, "phantom", False)
    keypair = load_keypair(debug, use_phantom)
    client  = None if debug else Client(RPC_URL)

    if args.action == "buy":
        input_mint, output_mint = DEFAULT_SOL_MINT, args.token_mint
        # Amount in lamports
        if args.amount is not None:
            amount_lamports = int(args.amount * 1_000_000_000)
        else:
            amount_lamports = AMOUNT_LAMPORTS
    else:
        input_mint, output_mint = args.token_mint, DEFAULT_SOL_MINT
        if args.amount is not None:
            amount_lamports = int(args.amount * 1_000_000_000)
        else:
            # Sell all: get token balance (no retries needed with processed commitment)
            owner_pubkey = str(keypair.pubkey())
            amount_lamports = get_token_account_balance(client, owner_pubkey, args.token_mint)
            
            if amount_lamports == 0:
                log.error("No balance for token %s", args.token_mint)
                log.info("This might be because:")
                log.info("1. You don't own any of this token")
                log.info("2. The transaction creating the token account hasn't been processed yet")
                log.info("3. Try again in a moment or specify an amount with --amount")
                sys.exit(1)

    log.info("Fetching quote %s → %s", input_mint, output_mint)
    quote = get_quote(input_mint, output_mint, amount=amount_lamports)

    log.info("Requesting swap transaction from Jupiter …")
    raw_tx_b64 = get_swap_tx(quote, str(keypair.pubkey()))

    signature = sign_and_send(raw_tx_b64, keypair, client, debug)
    if not debug:
        await wait_finalized(signature, RPC_URL) # Use the new websocket confirmation
    else:
        log.info("Skipping websocket confirmation in debug mode")
    log.info("✅  Sent: https://explorer.solana.com/tx/%s", signature)

    # For output, parse quote as dict
    quote_dict = json.loads(quote)
    print(json.dumps({
        "signature": str(signature),
        "action":    args.action,
        "input_mint":  input_mint,
        "output_mint": output_mint,
        "in_amount":   quote_dict.get("inAmount"),
        "out_amount":  quote_dict.get("outAmount"),
        "price_impact_pct": quote_dict.get("priceImpactPct"),
        "debug": debug
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
