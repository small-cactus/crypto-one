#!/usr/bin/env python3
"""
Token Analyzer using the Inference Server (DexScreener Only)

USAGE:
  Run from crypto-one directory:
    cd /path/to/crypto-one
    python crypto_one_ft/scripts/token_analyzer_inference_server.py
  
  Or from crypto_one_ft directory:
    cd crypto_one_ft
    python scripts/token_analyzer_inference_server.py

FEATURES:
- Starts the inference server automatically with sell threshold of 70% confidence
- Waits for server health and handles restarts
- Prompts for token address via a rich interface
- Fetches required features from DexScreener API ONLY
- Shows BOTH buy and sell model predictions side by side with analysis
- Offers single prediction or continuous watch mode
- Uses AI sell model for intelligent exit timing (prevents sell loops)
- Paper trading with adaptive stop loss and comprehensive logging
- **NEW: Real trading mode with actual buy/sell execution on Solana**
- **NEW: Pipeline trading - Buy next opportunity immediately when sell is initiated**
- **NEW: Automatic retry of failed sells at next sell signal (not rapid retries)**
- **NEW: Optional delays for both paper and real trades (simulates network conditions)**
- Provides market analysis combining both model insights
- Cleans up server process on exit

SAFE DEFAULTS:
- Sell model threshold: 70% confidence required (matches test model performance)
- Temperature scaling: 1.2 (reduces extreme predictions)
- Minimum hold time: 10 seconds (prevents sell loops)
"""
import os
import sys
import time
import subprocess
import requests # For initial server health check
import asyncio
import httpx # For DexScreener
import json
import logging # Import the logging module
from pathlib import Path
import shutil
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime
from math import log1p

# Rich library for UI enhancements
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.logging import RichHandler
from rich.table import Table
from rich.text import Text
from rich.live import Live
from rich.layout import Layout  # Import Layout instead of Group

# Add parent directory to path
script_dir = Path(__file__).parent.resolve()
project_root = script_dir.parent.parent # crypto-one-ft -> crypto-one
sys.path.append(str(project_root))
sys.path.append(str(script_dir.parent)) # for models/features if they are in crypto_one_ft

# Import real trading functionality
import base64
import base58
from solana.rpc.api import Client
from solana.rpc.types import TxOpts, TokenAccountOpts
from solana.rpc.websocket_api import connect
from solana.rpc.commitment import Confirmed
from solders.keypair import Keypair
from solders.signature import Signature
from solana.rpc.core import RPCException
from solana.exceptions import SolanaRpcException
from solders.pubkey import Pubkey
try:
    from solana.versioned.transaction import VersionedTransaction
except ImportError:
    try:
        from solana.transaction import VersionedTransaction
    except ImportError:
        from solders.transaction import VersionedTransaction
from solders.message import to_bytes_versioned

# Analytics imports
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import numpy as np
from collections import defaultdict, deque
import statistics
import math

# Try to import NUM_COLS from various possible locations
NUM_COLS = None

try:
    # Try from train_sell.py first (most likely to be correct)
    from crypto_one_ft.models.train_sell import NUMERIC_FEATURES
    NUM_COLS = NUMERIC_FEATURES
    print(f"✓ Imported NUMERIC_FEATURES from train_sell.py: {len(NUM_COLS)} features")
except ImportError:
    try:
        # Fallback to train.py
        from crypto_one_ft.models.train import NUM_COLS
        print(f"✓ Imported NUM_COLS from train.py: {len(NUM_COLS)} features")
    except ImportError:
        try:
            # Try from models directory directly
            sys.path.append(str(script_dir.parent / "models"))
            from train_sell import NUMERIC_FEATURES
            NUM_COLS = NUMERIC_FEATURES
            print(f"✓ Imported NUMERIC_FEATURES from models/train_sell.py: {len(NUM_COLS)} features")
        except ImportError:
            print("Warning: Could not import NUM_COLS from any source. Using fallback.")
            # Fallback NUM_COLS - updated to match the 17 features the model expects
            NUM_COLS = [
                # Fast metrics
                "price", "volume_m5", "trend5m", "trend15m", "rsi14", 
                "macd_fast", "macd_slow", "macd_hist", "buys_per_min", "buyer_sell_gap",
                # Slow metrics
                "liquidity", "buyers_total", "sellers_total", "age_min",
                "buyers_total_log", "pair_age_log", "sellers_total_log"
            ]
            print(f"Warning: Using fallback NUM_COLS with {len(NUM_COLS)} features")

# Ensure we have NUM_COLS defined
if NUM_COLS is None:
    NUM_COLS = [
        "price", "volume_m5", "trend5m", "trend15m", "rsi14", 
        "macd_fast", "macd_slow", "macd_hist", "buys_per_min", "buyer_sell_gap",
        "liquidity", "buyers_total", "sellers_total", "age_min",
        "buyers_total_log", "pair_age_log", "sellers_total_log"
    ]
    print(f"Final fallback: Using hardcoded NUM_COLS with {len(NUM_COLS)} features")


from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Trade logging configuration
TRADES_LOG_FILE = Path("crypto_one_ft_trades.json")
MAX_TRADES_IN_LOG = 100  # Keep last 100 trades in persistent log

# --- Real Trading Configuration ---
DEFAULT_SOL_MINT = "So11111111111111111111111111111111111111112"
JUPITER_QUOTE_URL = "https://quote-api.jup.ag/v6/quote"
JUPITER_SWAP_URL = "https://quote-api.jup.ag/v6/swap"

# Trading defaults from environment
RPC_URL = os.getenv("RPC_URL", "https://api.mainnet-beta.solana.com")
SLIPPAGE_BPS = int(os.getenv("SLIPPAGE_BPS", "100"))  # 1% default
DEFAULT_BUY_AMOUNT_SOL = float(os.getenv("DEFAULT_BUY_AMOUNT_SOL", "0.1"))  # 0.1 SOL default
PRIORITY_FEE = os.getenv("PRIORITY_FEE", "200000")  # 200k microlamports (0.0002 SOL) for sub-second execution

# --- Real Trading Functions ---
def _kp_from_secret(bs: bytes) -> Keypair:
    """Create Keypair from secret bytes"""
    return Keypair.from_bytes(bs)

def load_trading_keypair() -> Optional[Keypair]:
    """Load wallet keypair from environment"""
    # Try base64 first
    secret_b64 = os.getenv("SECRET_KEY")
    if secret_b64:
        try:
            return _kp_from_secret(base64.b64decode(secret_b64))
        except Exception as e:
            logger.error(f"Failed to load base64 keypair: {e}")
    
    # Try Phantom base58
    key_b58 = os.getenv("PHANTOM_KEY_B58")
    if key_b58:
        try:
            return _kp_from_secret(base58.b58decode(key_b58))
        except Exception as e:
            logger.error(f"Failed to load Phantom keypair: {e}")
    
    return None

async def get_jupiter_quote(input_mint: str, output_mint: str, amount: int, slippage_bps: int = SLIPPAGE_BPS) -> Optional[str]:
    """Get quote from Jupiter for swap"""
    params = {
        "inputMint": input_mint,
        "outputMint": output_mint,
        "amount": amount,
        "slippageBps": slippage_bps,
    }
    
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(JUPITER_QUOTE_URL, params=params, timeout=10)
            r.raise_for_status()
            return r.text  # Return raw JSON string
        except Exception as e:
            logger.error(f"Failed to get Jupiter quote: {e}")
            return None

async def get_jupiter_swap_tx(quote: str, user_pubkey: str, priority_fee: str = "auto") -> Optional[str]:
    """Get swap transaction from Jupiter"""
    body = {
        "quoteResponse": json.loads(quote),
        "userPublicKey": user_pubkey,
        "wrapAndUnwrapSol": True,
        "dynamicComputeUnitLimit": True  # Use dynamic compute units
    }
    
    # Handle priority fee - Jupiter v6 expects either a number or "auto" string in the request
    if priority_fee == "auto":
        body["prioritizationFeeLamports"] = "auto"
    else:
        try:
            # Convert to integer if it's a string number
            body["prioritizationFeeLamports"] = int(priority_fee)
        except (ValueError, TypeError):
            # Default to auto if invalid
            body["prioritizationFeeLamports"] = "auto"
    
    async with httpx.AsyncClient() as client:
        try:
            r = await client.post(JUPITER_SWAP_URL, json=body, timeout=10)
            if r.status_code == 422:
                # Log the error details for debugging
                logger.error(f"Jupiter API validation error: {r.text}")
            r.raise_for_status()
            return r.json()["swapTransaction"]  # base64 tx
        except Exception as e:
            logger.error(f"Failed to get swap transaction: {e}")
            return None

async def sign_and_send_tx(raw_tx_b64: str, kp: Keypair, client: Client, max_retries: int = 3) -> Optional[Signature]:
    """Sign and send transaction to Solana"""
    try:
        tx = VersionedTransaction.from_bytes(base64.b64decode(raw_tx_b64))
        
        # Get the message and sign
        message_bytes = to_bytes_versioned(tx.message)
        signatures = list(tx.signatures)
        signatures[0] = kp.sign_message(message_bytes)
        tx.signatures = tuple(signatures)
        
        # Send with retries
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
                if i < max_retries - 1:
                    await asyncio.sleep(2 ** i)  # Exponential backoff
                else:
                    raise
    except Exception as e:
        logger.error(f"Failed to sign and send transaction: {e}")
        return None

async def wait_for_confirmation(sig: Signature, rpc_url: str, timeout: int = 5) -> bool:
    """Wait for transaction confirmation (using 'confirmed' for speed)"""
    wss_url = rpc_url.replace("https://", "wss://")
    try:
        async with connect(wss_url) as ws:
            # Use 'confirmed' instead of 'finalized' - much faster (~1s vs ~13s)
            sub = await ws.signature_subscribe(sig, commitment="confirmed")
            await asyncio.wait_for(ws.recv(), timeout=timeout)
            logger.info(f"Transaction confirmed: https://solscan.io/tx/{sig}")
            return True
    except asyncio.TimeoutError:
        # Timeout is less critical with 'confirmed' - transaction is likely already on-chain
        logger.warning(f"Confirmation timeout, but transaction likely succeeded: {sig}")
        return True  # Assume success since we're using 'confirmed' commitment
    except Exception as e:
        logger.error(f"Error confirming transaction: {e}")
        return False

async def get_token_balance(client: Client, owner_pubkey: str, token_mint: str) -> int:
    """Get token balance in base units"""
    try:
        # Use 'processed' commitment to see accounts immediately after creation
        resp = client.get_token_accounts_by_owner(
            Pubkey.from_string(owner_pubkey),
            TokenAccountOpts(mint=Pubkey.from_string(token_mint)),
            commitment="processed"
        )
        
        if not resp.value:
            return 0
        
        total = 0
        for acc in resp.value:
            balance_resp = client.get_token_account_balance(acc.pubkey)
            if balance_resp.value and hasattr(balance_resp.value, 'amount'):
                total += int(balance_resp.value.amount)
        
        return total
    except Exception as e:
        logger.error(f"Error getting token balance: {e}")
        return 0

async def execute_real_buy(
    keypair: Keypair, 
    client: Client, 
    token_mint: str, 
    amount_sol: float,
    slippage_bps: int = SLIPPAGE_BPS
) -> Optional[Dict[str, Any]]:
    """Execute a real buy transaction"""
    try:
        amount_lamports = int(amount_sol * 1_000_000_000)
        
        # Get quote
        logger.info(f"Getting quote for {amount_sol} SOL -> {token_mint[:8]}...")
        quote = await get_jupiter_quote(DEFAULT_SOL_MINT, token_mint, amount_lamports, slippage_bps)
        if not quote:
            logger.error("Failed to get quote")
            return None
        
        quote_dict = json.loads(quote)
        out_amount = int(quote_dict.get("outAmount", 0))
        price_impact = float(quote_dict.get("priceImpactPct", 0))
        
        logger.info(f"Quote: {amount_sol} SOL -> {out_amount} tokens (impact: {price_impact:.2f}%)")
        
        # Get swap transaction with priority fee
        raw_tx = await get_jupiter_swap_tx(quote, str(keypair.pubkey()), PRIORITY_FEE)
        if not raw_tx:
            logger.error("Failed to get swap transaction")
            return None
        
        # Sign and send
        sig = await sign_and_send_tx(raw_tx, keypair, client)
        if not sig:
            logger.error("Failed to send transaction")
            return None
        
        # Wait for confirmation
        confirmed = await wait_for_confirmation(sig, RPC_URL)
        if not confirmed:
            logger.warning("Transaction sent but confirmation timed out")
        
        return {
            "signature": str(sig),
            "in_amount": amount_lamports,
            "out_amount": out_amount,
            "price_impact": price_impact,
            "confirmed": confirmed
        }
        
    except Exception as e:
        logger.error(f"Failed to execute buy: {e}")
        return None

async def execute_real_sell(
    keypair: Keypair,
    client: Client,
    token_mint: str,
    amount: Optional[int] = None,  # If None, sell all
    slippage_bps: int = SLIPPAGE_BPS
) -> Optional[Dict[str, Any]]:
    """Execute a real sell transaction"""
    try:
        # Get balance if selling all
        if amount is None:
            amount = await get_token_balance(client, str(keypair.pubkey()), token_mint)
            if amount == 0:
                logger.error("No tokens to sell")
                return None
            logger.info(f"Selling all {amount} tokens")
        
        # Get quote
        logger.info(f"Getting quote for {token_mint[:8]} -> SOL...")
        quote = await get_jupiter_quote(token_mint, DEFAULT_SOL_MINT, amount, slippage_bps)
        if not quote:
            logger.error("Failed to get quote")
            return None
        
        quote_dict = json.loads(quote)
        out_amount = int(quote_dict.get("outAmount", 0))
        out_amount_sol = out_amount / 1_000_000_000
        price_impact = float(quote_dict.get("priceImpactPct", 0))
        
        logger.info(f"Quote: {amount} tokens -> {out_amount_sol:.6f} SOL (impact: {price_impact:.2f}%)")
        
        # Get swap transaction with priority fee
        raw_tx = await get_jupiter_swap_tx(quote, str(keypair.pubkey()), PRIORITY_FEE)
        if not raw_tx:
            logger.error("Failed to get swap transaction")
            return None
        
        # Sign and send
        sig = await sign_and_send_tx(raw_tx, keypair, client)
        if not sig:
            logger.error("Failed to send transaction")
            return None
        
        # Wait for confirmation
        confirmed = await wait_for_confirmation(sig, RPC_URL)
        if not confirmed:
            logger.warning("Transaction sent but confirmation timed out")
        
        return {
            "signature": str(sig),
            "in_amount": amount,
            "out_amount": out_amount,
            "out_amount_sol": out_amount_sol,
            "price_impact": price_impact,
            "confirmed": confirmed
        }
        
    except Exception as e:
        logger.error(f"Failed to execute sell: {e}")
        return None

# --- Rich Console and Logging Configuration ---
console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)]
)
logger = logging.getLogger("rich") # Use rich logger

# --- Modern UI Helper Functions ---
def show_spinner(message: str, style: str = "cyan") -> None:
    """Show a simple spinner with message"""
    console.print(f"[{style}]⠋[/{style}] {message}...", end="\r")

def complete_step(message: str) -> None:
    """Show a completed step with checkmark"""
    console.print(f"[green]✓[/green] [dim]{message}[/dim]")

def fail_step(message: str) -> None:
    """Show a failed step with X"""
    console.print(f"[red]✗[/red] {message}")

def show_header() -> None:
    """Show minimal header in Expo style"""
    console.clear()
    console.print()
    console.print("[bold]Crypto One FT - Token Analyzer[/bold]")
    console.print("[dim]AI-powered token analysis with safe thresholds[/dim]")
    console.print()

# --- Trade Logging Functions ---
def load_trades_from_log() -> List[Dict[str, Any]]:
    """Load trades from persistent log file"""
    if not TRADES_LOG_FILE.exists():
        return []
    
    try:
        with open(TRADES_LOG_FILE, 'r') as f:
            data = json.load(f)
            trades = data.get('trades', [])
            
            # Convert timestamp strings back to datetime objects
            for trade in trades:
                if 'timestamp' in trade and isinstance(trade['timestamp'], str):
                    trade['timestamp'] = datetime.fromisoformat(trade['timestamp'])
            
            return trades
    except Exception as e:
        logger.error(f"Failed to load trades from log: {e}")
        return []

def save_trades_to_log(trades: List[Dict[str, Any]]) -> None:
    """Save trades to persistent log file"""
    try:
        # Keep only the last MAX_TRADES_IN_LOG trades
        trades_to_save = trades[-MAX_TRADES_IN_LOG:] if len(trades) > MAX_TRADES_IN_LOG else trades
        
        # Convert datetime objects to strings for JSON serialization
        serializable_trades = []
        for trade in trades_to_save:
            trade_copy = dict(trade)
            if 'timestamp' in trade_copy and hasattr(trade_copy['timestamp'], 'isoformat'):
                trade_copy['timestamp'] = trade_copy['timestamp'].isoformat()
            serializable_trades.append(trade_copy)
        
        data = {
            'trades': serializable_trades,
            'last_updated': datetime.now().isoformat(),
            'total_trades_logged': len(serializable_trades)
        }
        
        # Write to temporary file first, then rename (atomic operation)
        temp_file = TRADES_LOG_FILE.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        temp_file.rename(TRADES_LOG_FILE)
        logger.debug(f"Saved {len(serializable_trades)} trades to log file")
        
    except Exception as e:
        logger.error(f"Failed to save trades to log: {e}")

def add_trade_to_log(trade_info: Dict[str, Any]) -> None:
    """Add a single trade to the persistent log"""
    try:
        # Load existing trades
        all_trades = load_trades_from_log()
        
        # Add new trade
        all_trades.append(trade_info)
        
        # Save back to file
        save_trades_to_log(all_trades)
        
    except Exception as e:
        logger.error(f"Failed to add trade to log: {e}")

def get_trade_statistics() -> Dict[str, Any]:
    """Get summary statistics from trade log"""
    trades = load_trades_from_log()
    sell_trades = [t for t in trades if t.get('type') == 'SELL']
    
    if not sell_trades:
        return {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0,
            'total_roi': 0,
            'avg_roi': 0
        }
    
    total_trades = len(sell_trades)
    winning_trades = len([t for t in sell_trades if t.get('roi_percent', 0) > 0])
    losing_trades = total_trades - winning_trades
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    total_roi = sum(t.get('roi_percent', 0) for t in sell_trades)
    avg_roi = total_roi / total_trades if total_trades > 0 else 0
    
    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'win_rate': win_rate,
        'total_roi': total_roi,
        'avg_roi': avg_roi
    }

# --- Sell v89 Model Integration (assets + feature order) ---
SELL_V89_DIR = script_dir.parent / "features" / "sell_v89"
SELL_V89_META_PATH = SELL_V89_DIR / "meta.json"
SELL_MODEL_DST = script_dir.parent / "models" / "ft_sell.pt"
SELL_SCALER_DST = script_dir.parent / "features" / "sell_scaler.pkl"
SELL_V89_FEATURE_NAMES: Optional[List[str]] = None

class HistoricalDataBuffer:
    """Maintains a rolling buffer of market data for technical indicator calculations"""
    
    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self.timestamps = deque(maxlen=max_size)
        self.prices = deque(maxlen=max_size)
        self.volumes = deque(maxlen=max_size)
        self.buys = deque(maxlen=max_size)
        self.sells = deque(maxlen=max_size)
        self.liquidity = deque(maxlen=max_size)
        self.price_changes = deque(maxlen=max_size)
        
        # Calculated indicators
        self.rsi_values = deque(maxlen=max_size)
        self.macd_fast = deque(maxlen=max_size)
        self.macd_slow = deque(maxlen=max_size)
        self.macd_hist = deque(maxlen=max_size)
        self.ema_12 = None
        self.ema_26 = None
        self.rsi_gain_avg = None
        self.rsi_loss_avg = None
    
    def add_data_point(self, timestamp: float, price: float, volume: float, 
                      buys: int, sells: int, liquidity: float, price_change: float):
        """Add a new data point and calculate technical indicators"""
        self.timestamps.append(timestamp)
        self.prices.append(price)
        self.volumes.append(volume)
        self.buys.append(buys)
        self.sells.append(sells)
        self.liquidity.append(liquidity)
        self.price_changes.append(price_change)
        
        # Calculate indicators
        self._calculate_rsi()
        self._calculate_macd()
    
    def _calculate_rsi(self, period: int = 14) -> float:
        """Calculate RSI indicator"""
        if len(self.prices) < period + 1:
            self.rsi_values.append(50.0)  # Neutral RSI for insufficient data
            return 50.0
            
        # Calculate price changes
        price_list = list(self.prices)
        changes = [price_list[i] - price_list[i-1] for i in range(1, len(price_list))]
        
        if len(changes) < period:
            self.rsi_values.append(50.0)
            return 50.0
            
        gains = [max(0, change) for change in changes[-period:]]
        losses = [max(0, -change) for change in changes[-period:]]
        
        # Use Wilder's smoothing
        if self.rsi_gain_avg is None:
            self.rsi_gain_avg = sum(gains) / period
            self.rsi_loss_avg = sum(losses) / period
        else:
            self.rsi_gain_avg = (self.rsi_gain_avg * (period - 1) + gains[-1]) / period
            self.rsi_loss_avg = (self.rsi_loss_avg * (period - 1) + losses[-1]) / period
        
        if self.rsi_loss_avg == 0:
            rsi = 100.0
        else:
            rs = self.rsi_gain_avg / self.rsi_loss_avg
            rsi = 100 - (100 / (1 + rs))
            
        self.rsi_values.append(rsi)
        return rsi
    
    def _calculate_macd(self):
        """Calculate MACD indicators (12, 26, 9)"""
        if len(self.prices) < 2:
            self.macd_fast.append(0.0)
            self.macd_slow.append(0.0)
            self.macd_hist.append(0.0)
            return
            
        current_price = self.prices[-1]
        
        # Calculate EMAs
        alpha_12 = 2.0 / (12 + 1)
        alpha_26 = 2.0 / (26 + 1)
        
        if self.ema_12 is None:
            self.ema_12 = current_price
            self.ema_26 = current_price
        else:
            self.ema_12 = alpha_12 * current_price + (1 - alpha_12) * self.ema_12
            self.ema_26 = alpha_26 * current_price + (1 - alpha_26) * self.ema_26
        
        macd_line = self.ema_12 - self.ema_26
        
        # MACD signal line (9-period EMA of MACD line)
        alpha_9 = 2.0 / (9 + 1)
        if len(self.macd_fast) == 0:
            signal_line = macd_line
        else:
            prev_signal = self.macd_fast[-1] if self.macd_fast else macd_line
            signal_line = alpha_9 * macd_line + (1 - alpha_9) * prev_signal
        
        histogram = macd_line - signal_line
        
        self.macd_fast.append(macd_line)
        self.macd_slow.append(signal_line)
        self.macd_hist.append(histogram)
    
    def get_current_rsi(self) -> float:
        return self.rsi_values[-1] if self.rsi_values else 50.0
    
    def get_current_macd(self) -> Tuple[float, float, float]:
        macd = self.macd_fast[-1] if self.macd_fast else 0.0
        signal = self.macd_slow[-1] if self.macd_slow else 0.0
        hist = self.macd_hist[-1] if self.macd_hist else 0.0
        return macd, signal, hist
    
    def get_price_velocity_3s(self) -> float:
        """Calculate price velocity over 3 seconds (3 data points)"""
        if len(self.prices) < 4:
            return 0.0
        recent_prices = list(self.prices)[-4:]
        recent_times = list(self.timestamps)[-4:]
        
        # Calculate average velocity over 3-second window
        velocities = []
        for i in range(1, len(recent_prices)):
            time_diff = recent_times[i] - recent_times[i-1]
            if time_diff > 0:
                price_diff = recent_prices[i] - recent_prices[i-1]
                velocity = price_diff / time_diff
                velocities.append(velocity)
        
        return sum(velocities) / len(velocities) if velocities else 0.0
    
    def get_price_acceleration(self) -> float:
        """Calculate price acceleration"""
        if len(self.prices) < 5:
            return 0.0
            
        recent_prices = list(self.prices)[-5:]
        recent_times = list(self.timestamps)[-5:]
        
        # Calculate velocities
        velocities = []
        for i in range(1, len(recent_prices)):
            time_diff = recent_times[i] - recent_times[i-1]
            if time_diff > 0:
                price_diff = recent_prices[i] - recent_prices[i-1]
                velocity = price_diff / time_diff
                velocities.append(velocity)
        
        if len(velocities) < 2:
            return 0.0
            
        # Calculate acceleration as change in velocity
        accel_sum = 0.0
        for i in range(1, len(velocities)):
            accel_sum += velocities[i] - velocities[i-1]
        
        return accel_sum / (len(velocities) - 1)
    
    def get_drawdown_5s(self) -> float:
        """Calculate maximum drawdown over 5 seconds"""
        if len(self.prices) < 5:
            return 0.0
            
        recent_prices = list(self.prices)[-5:]
        max_price = max(recent_prices)
        current_price = recent_prices[-1]
        
        if max_price == 0:
            return 0.0
            
        drawdown = ((max_price - current_price) / max_price) * 100.0
        return max(0.0, drawdown)
    
    def get_volume_acceleration(self) -> float:
        """Calculate volume acceleration"""
        if len(self.volumes) < 3:
            return 0.0
            
        recent_volumes = list(self.volumes)[-3:]
        if len(recent_volumes) < 3:
            return 0.0
        
        # Simple acceleration: second derivative
        v1, v2, v3 = recent_volumes
        accel = (v3 - 2*v2 + v1)
        return accel

    def _get_price_velocity_at_timestep(self, timestep_index: int) -> float:
        """Calculate price velocity at a specific timestep"""
        if len(self.prices) < 4 or timestep_index < 3:
            return 0.0
        
        # Get 4 prices ending at timestep_index
        if timestep_index < 0:
            end_idx = len(self.prices) + timestep_index + 1
        else:
            end_idx = timestep_index + 1
        
        if end_idx < 4:
            return 0.0
            
        prices_slice = list(self.prices)[end_idx-4:end_idx]
        times_slice = list(self.timestamps)[end_idx-4:end_idx] if len(self.timestamps) >= end_idx else None
        
        if not times_slice:
            return 0.0
            
        # Calculate average velocity over 3-timestep window
        velocities = []
        for i in range(1, len(prices_slice)):
            time_diff = times_slice[i] - times_slice[i-1]
            if time_diff > 0:
                price_diff = prices_slice[i] - prices_slice[i-1]
                velocity = price_diff / time_diff
                velocities.append(velocity)
        
        return sum(velocities) / len(velocities) if velocities else 0.0

    def _get_price_acceleration_at_timestep(self, timestep_index: int) -> float:
        """Calculate price acceleration at a specific timestep"""
        if len(self.prices) < 5 or timestep_index < 4:
            return 0.0
            
        # For simplicity, return 0.0 for now - can be enhanced later
        return 0.0

    def _get_drawdown_at_timestep(self, timestep_index: int) -> float:
        """Calculate maximum drawdown at a specific timestep"""
        if len(self.prices) < 5 or timestep_index < 4:
            return 0.0
            
        # Get 5 prices ending at timestep_index
        if timestep_index < 0:
            end_idx = len(self.prices) + timestep_index + 1
        else:
            end_idx = timestep_index + 1
            
        if end_idx < 5:
            return 0.0
            
        recent_prices = list(self.prices)[end_idx-5:end_idx]
        max_price = max(recent_prices)
        current_price = recent_prices[-1]
        
        if max_price == 0:
            return 0.0
            
        drawdown = ((max_price - current_price) / max_price) * 100.0
        return max(0.0, drawdown)

    def _get_volume_acceleration_at_timestep(self, timestep_index: int) -> float:
        """Calculate volume acceleration at a specific timestep"""
        if len(self.volumes) < 3 or timestep_index < 2:
            return 0.0
            
        # Get 3 volumes ending at timestep_index  
        if timestep_index < 0:
            end_idx = len(self.volumes) + timestep_index + 1
        else:
            end_idx = timestep_index + 1
            
        if end_idx < 3:
            return 0.0
            
        volumes_slice = list(self.volumes)[end_idx-3:end_idx]
        if len(volumes_slice) < 3:
            return 0.0
        
        # Simple acceleration: second derivative
        v1, v2, v3 = volumes_slice
        accel = (v3 - 2*v2 + v1)
        return accel
    
    def build_feature_row(self, buy_features: Dict[str, Any], seconds_elapsed: float, timestep_index: int = -1) -> List[float]:
        """Build a complete feature row matching SELL_V89_FEATURE_NAMES order
        
        Args:
            buy_features: Buy-time feature values
            seconds_elapsed: Seconds since buy
            timestep_index: Index into historical data (-1 for latest, 0 for oldest)
        """
        if not SELL_V89_FEATURE_NAMES:
            return []
            
        # Use historical data from specific timestep instead of always latest
        current_price = self.prices[timestep_index] if self.prices else 0.0
        current_volume = self.volumes[timestep_index] if self.volumes else 0.0
        current_buys = self.buys[timestep_index] if self.buys else 0.0
        current_sells = self.sells[timestep_index] if self.sells else 0.0
        current_liquidity = self.liquidity[timestep_index] if self.liquidity else 0.0
        current_price_change = self.price_changes[timestep_index] if self.price_changes else 0.0
        
        # Calculate derived metrics using historical data at timestep
        rsi = self.rsi_values[timestep_index] if self.rsi_values else 50.0
        macd_line = self.macd_fast[timestep_index] if self.macd_fast else 0.0
        macd_signal = self.macd_slow[timestep_index] if self.macd_slow else 0.0
        macd_histogram = self.macd_hist[timestep_index] if self.macd_hist else 0.0
        
        # Calculate velocity/acceleration at this timestep
        price_velocity = self._get_price_velocity_at_timestep(timestep_index)
        price_accel = self._get_price_acceleration_at_timestep(timestep_index)
        drawdown = self._get_drawdown_at_timestep(timestep_index)
        volume_accel = self._get_volume_acceleration_at_timestep(timestep_index)
        
        # Calculate deltas from buy time (not from previous timestep)
        buy_rsi = buy_features.get("rsi14", 50.0) if buy_features else 50.0
        buy_macd_hist = buy_features.get("macd_hist", 0.0) if buy_features else 0.0
        rsi_delta = rsi - buy_rsi
        macd_hist_delta = macd_histogram - buy_macd_hist
        
        # Calculate trends
        trend5m = current_price_change  # Use 5-minute price change
        trend15m = 0.0  # Would need 15m data, use 0 for now
        
        # Calculate buys per minute
        buys_per_min = current_buys / 5.0 if current_buys > 0 else 0.0
        
        # Calculate buyer/seller gap
        total_txns = current_buys + current_sells
        buyer_sell_gap = (current_buys - current_sells) / total_txns if total_txns > 0 else 0.0
        
        # Build feature row
        row = []
        for feature_name in SELL_V89_FEATURE_NAMES:
            if feature_name == "price":
                row.append(current_price)
            elif feature_name == "volume_m5":
                row.append(current_volume)
            elif feature_name == "trend5m":
                row.append(trend5m / 100.0)  # Convert percentage to decimal
            elif feature_name == "trend15m":
                row.append(trend15m / 100.0)
            elif feature_name == "buys_per_min":
                row.append(buys_per_min)
            elif feature_name == "buyer_sell_gap":
                row.append(buyer_sell_gap)
            elif feature_name == "liquidity":
                row.append(current_liquidity)
            elif feature_name == "buyers_total":
                row.append(current_buys)
            elif feature_name == "sellers_total":
                row.append(current_sells)
            elif feature_name == "age_min":
                row.append(0.0)  # Not available from API
            elif feature_name == "buyers_total_log":
                row.append(math.log1p(current_buys))
            elif feature_name == "pair_age_log":
                row.append(0.0)  # Not available from API
            elif feature_name == "sellers_total_log":
                row.append(math.log1p(current_sells))
            elif feature_name == "rsi14":
                row.append(rsi / 100.0)  # Normalize to 0-1
            elif feature_name == "macd_fast":
                row.append(macd_line)
            elif feature_name == "macd_slow":
                row.append(macd_signal)
            elif feature_name == "macd_hist":
                row.append(macd_histogram)
            elif feature_name == "seconds_elapsed":
                row.append(seconds_elapsed)
            elif feature_name == "price_delta_pct":
                prev_price = self.prices[-2] if len(self.prices) >= 2 else current_price
                delta_pct = ((current_price - prev_price) / prev_price * 100.0) if prev_price > 0 else 0.0
                row.append(delta_pct)
            elif feature_name == "price_velocity_3s":
                row.append(price_velocity)
            elif feature_name == "price_accel":
                row.append(price_accel)
            elif feature_name == "rsi14_delta":
                row.append(rsi_delta)
            elif feature_name == "macd_hist_delta":
                row.append(macd_hist_delta)
            elif feature_name == "drawdown_5s":
                row.append(drawdown)
            elif feature_name == "volume_accel":
                row.append(volume_accel)
            elif feature_name == "vwap_distance":
                row.append(0.0)  # Would need VWAP calculation, use 0 for now
            elif feature_name.startswith("buy_"):
                # Map to buy features
                buy_feature = feature_name[4:]  # Remove "buy_" prefix
                row.append(buy_features.get(buy_feature, 0.0))
            else:
                row.append(0.0)  # Default for unknown features
                
        return row

# Global historical data buffer
historical_buffer = HistoricalDataBuffer()

def prepare_sell_v89_assets() -> None:
    """Ensure the inference server uses sell_v89 weights and a compatible scaler.

    - Copies ft_sell.pt from sell_v89 to models/ft_sell.pt when present
    - Builds an sklearn StandardScaler from scaler_mean.npy and scaler_std.npy
      and writes it to features/sell_scaler.pkl (used by the server)
    - Loads and exposes feature_names from meta.json for correct ordering
    """
    global SELL_V89_FEATURE_NAMES
    try:
        if SELL_V89_META_PATH.exists():
            with open(SELL_V89_META_PATH, "r") as f:
                meta = json.load(f)
                names = meta.get("feature_names")
                if isinstance(names, list) and names:
                    SELL_V89_FEATURE_NAMES = names
                    logger.info(f"Sell v89 feature set detected: {len(names)} features")
        # Copy model file if available
        src_model = SELL_V89_DIR / "ft_sell.pt"
        if src_model.exists():
            # Copy/replace only if different or dest missing
            try:
                if not SELL_MODEL_DST.exists() or src_model.stat().st_size != SELL_MODEL_DST.stat().st_size:
                    SELL_MODEL_DST.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_model, SELL_MODEL_DST)
                    logger.info("Updated sell model to v89: models/ft_sell.pt")
            except Exception as e:
                logger.warning(f"Could not copy sell model: {e}")

        # Build scaler from npy files if possible
        mean_path = SELL_V89_DIR / "scaler_mean.npy"
        std_path = SELL_V89_DIR / "scaler_std.npy"
        if mean_path.exists() and std_path.exists():
            try:
                import numpy as np  # Lazy import
                try:
                    from sklearn.preprocessing import StandardScaler
                    import joblib
                except Exception as e:
                    logger.warning(f"sklearn/joblib unavailable for scaler export: {e}")
                    StandardScaler = None
                    joblib = None

                mean = np.load(mean_path)
                std = np.load(std_path)
                if mean.shape == std.shape and mean.ndim == 1 and (len(mean) == len(SELL_V89_FEATURE_NAMES) if SELL_V89_FEATURE_NAMES else True):
                    if 'StandardScaler' in globals() or 'StandardScaler' in locals():
                        try:
                            scaler = StandardScaler()
                            # Manually set internals to avoid fitting
                            scaler.mean_ = mean.astype(float)
                            scaler.scale_ = std.astype(float)
                            scaler.var_ = (std.astype(float) ** 2)
                            scaler.n_features_in_ = mean.shape[0]
                            scaler.n_samples_seen_ = 1
                            # Write to features/sell_scaler.pkl (server expects this path)
                            SELL_SCALER_DST.parent.mkdir(parents=True, exist_ok=True)
                            joblib.dump(scaler, SELL_SCALER_DST)
                            logger.info(f"Exported sell scaler from v89 to {SELL_SCALER_DST}")
                        except Exception as e:
                            logger.warning(f"Failed to build/export StandardScaler from npy: {e}")
                else:
                    logger.warning("Sell v89 scaler shapes look unexpected; skipping scaler export")
            except Exception as e:
                logger.warning(f"Could not prepare sell v89 scaler: {e}")
    except Exception as e:
        logger.warning(f"Sell v89 integration skipped due to error: {e}")

def build_sell_row_from_snapshot(snapshot: Dict[str, Any], fallback_features: Optional[Dict[str, Any]] = None) -> Optional[List[float]]:
    """Map a raw API snapshot to a sell_v89-ordered numeric row.

    - Uses SELL_V89_FEATURE_NAMES order when available.
    - Falls back to values from fallback_features if a key is missing.
    - Returns None if feature names are unavailable.
    """
    if not SELL_V89_FEATURE_NAMES:
        return None
    row: List[float] = []
    for name in SELL_V89_FEATURE_NAMES:
        if name in snapshot and snapshot[name] is not None:
            val = snapshot[name]
        elif fallback_features and name in fallback_features:
            val = fallback_features[name]
        else:
            val = 0.0
        try:
            row.append(float(val))
        except Exception:
            row.append(0.0)
    return row

async def fetch_sell_snapshot(token_mint: str) -> Optional[Dict[str, Any]]:
    """Fetch a single-timestep sell snapshot containing all sell_v89 features from the public API."""
    url = DEX_URL.format(token_mint)
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(url, timeout=6)
            if r.status_code != 200:
                return None
            data = r.json()
            if isinstance(data, dict):
                return data
            return None
    except Exception:
        return None

# --- Server and API Configuration ---
INFERENCE_SERVER_HOST = "localhost"
INFERENCE_SERVER_PORT = 8000
INFERENCE_SERVER_URL = f"http://{INFERENCE_SERVER_HOST}:{INFERENCE_SERVER_PORT}"

# Point directly to the actual inference server script
SERVER_SCRIPT = project_root / "crypto_one_ft" / "models" / "inference_server.py"
if not SERVER_SCRIPT.exists():
    # Try alternative path relative to this script (if running from scripts/)
    alt_server_script = script_dir.parent / "models" / "inference_server.py"
    if alt_server_script.exists():
        SERVER_SCRIPT = alt_server_script
    else:
        # Try from current working directory
        alt_server_script2 = Path("crypto_one_ft/models/inference_server.py")
        if alt_server_script2.exists():
            SERVER_SCRIPT = alt_server_script2.resolve()
        else:
            logger.error(f"Could not find inference_server.py at any expected location")
            logger.error(f"Tried: {SERVER_SCRIPT}, {alt_server_script}, {alt_server_script2}")
            logger.error(f"Current working directory: {Path.cwd()}")
            logger.error(f"Project root: {project_root}")
            logger.error(f"Script directory: {script_dir}")

# Metrics API (replaces DexScreener). Can be overridden via METRICS_API_URL env var.
# Expected endpoint pattern: http://host:port/token/{mint}
DEX_URL = os.getenv(
    "METRICS_API_URL",
    "http://47.195.49.37:3001/token/{}",
)

# Separate URL for DexScreener (symbol lookup)
DEXSCREENER_SYMBOL_URL = os.getenv(
    "DEXSCREENER_SYMBOL_URL",
    "https://api.dexscreener.com/latest/dex/tokens/{}",
)

# Unit handling for metrics API values: "SOL" or "USD"
METRICS_UNIT = os.getenv("METRICS_UNIT", "SOL").upper()

# Optional post-conversion multipliers to align with external definitions
VOLUME_MULTIPLIER = float(os.getenv("VOLUME_MULTIPLIER", "1.0"))
LIQUIDITY_MULTIPLIER = float(os.getenv("LIQUIDITY_MULTIPLIER", "1.0"))

# SOL/USD price feed (for SOL→USD conversion)
SOL_USD_FEED_URL = os.getenv(
    "SOL_USD_FEED_URL",
    "https://api.coingecko.com/api/v3/simple/price?ids=solana&vs_currencies=usd",
)

# Additional SOL/USD sources (for median aggregation)
BINANCE_SOL_TICKER_URL = os.getenv(
    "BINANCE_SOL_TICKER_URL",
    "https://api.binance.com/api/v3/ticker/price?symbol=SOLUSDT",
)
COINBASE_SOL_TICKER_URL = os.getenv(
    "COINBASE_SOL_TICKER_URL",
    "https://api.exchange.coinbase.com/products/SOL-USD/ticker",
)

# Simple in-process cache for SOL price
_sol_usd_price_cache: Optional[float] = None
_sol_usd_price_cache_time: Optional[float] = None
_SOL_PRICE_TTL_SECONDS = 30.0

# Dex calibration control
METRICS_CALIBRATE_WITH_DEX = os.getenv("METRICS_CALIBRATE_WITH_DEX", "true").lower() == "true"
CALIBRATION_MAX_FACTOR = float(os.getenv("CALIBRATION_MAX_FACTOR", "1.10"))  # ±10% bounds
CALIBRATION_TTL_SECONDS = float(os.getenv("CALIBRATION_TTL_SECONDS", "30"))

# Simple per-token cache for calibration factors
_calibration_cache: Dict[str, Tuple[float, float, float, float]] = {}
_calibration_cache_time: Dict[str, float] = {}

# Model selection configuration
MODELS_DIR = project_root / "crypto_one_ft" / "models"
AVAILABLE_MODELS = {
    "standard": {
        "file": "ft.pt",
        "name": "Standard Training",
        "description": "Standard training with default parameters"
    },
    "capped": {
        "file": "ft_capped.pt",
        "name": "Class-Capped Training",
        "description": "All classes capped to smallest class size"
    },
    "balanced": {
        "file": "ft_balanced.pt",
        "name": "⚖️ SMOTE Balanced Training",
        "description": "Advanced balancing with SMOTE - 59.2% F1, 75% profit recall"
    },
    "optuna": {
        "file": "ft_optuna.pt", 
        "name": "Optuna-Optimized",
        "description": "Hyperparameters optimized with Optuna"
    },
    "ensemble": {
        "file": "ft_ensemble.pt",
        "name": "🎯 5-Fold Ensemble",
        "description": "Stable 5-fold ensemble for consistency"
    },
    "focal": {
        "file": "ft_focal.pt",
        "name": "Focal Loss Training",
        "description": "Specialized for imbalanced data with focal loss"
    }
}

_cprint = console.print  # use this everywhere for rich markup

# --- Model Selection Functions ---
def scan_available_models() -> Dict[str, Dict[str, Any]]:
    """Scan for available model files and return info about them"""
    available = {}
    
    for model_key, model_info in AVAILABLE_MODELS.items():
        model_path = MODELS_DIR / model_info["file"]
        if model_path.exists():
            # Get file modification time for additional info
            mod_time = datetime.fromtimestamp(model_path.stat().st_mtime)
            file_size = model_path.stat().st_size / (1024 * 1024)  # Size in MB
            
            available[model_key] = {
                **model_info,
                "path": model_path,
                "modified": mod_time,
                "size_mb": file_size,
                "exists": True
            }
        else:
            available[model_key] = {
                **model_info,
                "path": model_path,
                "exists": False
            }
    
    return available

def display_model_selection_menu() -> str:
    """Display model selection menu and return selected model key"""
    # Helper function to format time ago
    def format_time_ago(modified_time: datetime) -> str:
        now = datetime.now()
        delta = now - modified_time
        
        if delta.days > 0:
            if delta.days == 1:
                return "1 day ago"
            else:
                return f"{delta.days} days ago"
        elif delta.seconds >= 3600:
            hours = delta.seconds // 3600
            if hours == 1:
                return "1 hour ago"
            else:
                return f"{hours} hours ago"
        elif delta.seconds >= 60:
            minutes = delta.seconds // 60
            if minutes == 1:
                return "1 minute ago"
            else:
                return f"{minutes} minutes ago"
        else:
            return "just now"
    
    available_models = scan_available_models()
    existing_models = {k: v for k, v in available_models.items() if v["exists"]}
    
    if not existing_models:
        fail_step("No trained models found in the models directory!")
        console.print("[dim]Please train a model first using:[/dim]")
        console.print("  [cyan]./start_training.sh[/cyan]")
        sys.exit(1)
    
    # Simple numbered menu (cleaner approach)
    console.print("[bold]Select Model:[/bold]")
    console.print()
    
    model_keys = list(existing_models.keys())
    for i, (model_key, model_info) in enumerate(existing_models.items(), 1):
        time_ago_str = format_time_ago(model_info["modified"])
        size_str = f"{model_info['size_mb']:.1f} MB"
        
        console.print(f"  [bold]{i})[/bold] {model_info['name']}")
        console.print(f"     [dim]{model_info['description']}[/dim]")
        console.print(f"     [dim]{time_ago_str} • {size_str}[/dim]")
        console.print()
    
    # Get user selection
    while True:
        try:
            choice = Prompt.ask(
                f"Enter choice (1-{len(existing_models)})",
                choices=[str(i) for i in range(1, len(existing_models) + 1)],
                default="1"
            )
            selected_index = int(choice) - 1
            selected_model_key = model_keys[selected_index]
            selected_model = existing_models[selected_model_key]
            
            console.print()
            complete_step(f"Selected: {selected_model['name']}")
            return selected_model_key
                
        except (ValueError, IndexError):
            console.print("[red]✗[/red] Invalid selection. Please try again.", style="bold red")

"""
API-based Feature Fetching (Custom Metrics API)

We keep the function name for minimal disruption, but this now calls the custom
metrics API instead of DexScreener. It implements retries with exponential
backoff and returns the decoded JSON dict on success.
"""
async def fetch_dex_data(
    client: httpx.AsyncClient, token_mint: str, retry_count: int = 0
) -> Optional[dict]:
    """Fetch data from custom metrics API with retry logic.

    Args:
        client: Shared httpx AsyncClient instance.
        token_mint: The token mint address.
        retry_count: Current retry attempt (for backoff).

    Returns:
        Parsed JSON dictionary on success, otherwise None.
    """
    try:
        r = await client.get(DEX_URL.format(token_mint), timeout=10)

        if r.status_code == 200:
            return r.json()
        elif r.status_code in (429, 503, 502):
            if retry_count < 3:
                wait_time = (retry_count + 1) * 2
                logger.warning(
                    (
                        f"Metrics API rate/availability issue for "
                        f"[cyan]{token_mint[:8]}[/cyan]... waiting {wait_time}s "
                        f"(retry {retry_count + 1})"
                    ),
                    extra={"markup": True},
                )
                await asyncio.sleep(wait_time)
                return await fetch_dex_data(client, token_mint, retry_count + 1)
            else:
                logger.warning(
                    f"Max retries reached for Metrics API [cyan]{token_mint[:8]}[/cyan]...",
                    extra={"markup": True},
                )
        else:
            logger.warning(
                (
                    f"Metrics API returned {r.status_code} for "
                    f"[cyan]{token_mint[:8]}[/cyan]..."
                ),
                extra={"markup": True},
            )
    except httpx.TimeoutException:
        logger.error(
            f"Timeout fetching metrics for [cyan]{token_mint[:8]}[/cyan].",
            extra={"markup": True},
        )
    except Exception as e:
        logger.error(
            f"Error fetching metrics for [cyan]{token_mint[:8]}[/cyan]: {e}",
            extra={"markup": True},
        )
    return None


async def fetch_symbol_from_dexscreener(
    client: httpx.AsyncClient, token_mint: str, retry_count: int = 0
) -> Optional[str]:
    """Fetch token symbol from DexScreener for display purposes.

    Args:
        client: Shared httpx AsyncClient instance.
        token_mint: Token mint address.
        retry_count: Current retry attempt for backoff.

    Returns:
        The symbol string if available; otherwise None.
    """
    try:
        r = await client.get(DEXSCREENER_SYMBOL_URL.format(token_mint), timeout=10)
        if r.status_code == 200:
            data = r.json()
            pairs = data.get("pairs") or []
            if pairs:
                try:
                    pairs_sorted = sorted(
                        pairs,
                        key=lambda x: float(x.get("liquidity", {}).get("usd", 0)),
                        reverse=True,
                    )
                except Exception:
                    pairs_sorted = pairs
                best = pairs_sorted[0]
                sym = (
                    (best.get("baseToken") or {}).get("symbol")
                    if isinstance(best, dict)
                    else None
                )
                if isinstance(sym, str) and sym.strip():
                    return sym
        elif r.status_code in (429, 503, 502):
            if retry_count < 3:
                wait_time = (retry_count + 1) * 2
                logger.warning(
                    (
                        f"DexScreener rate/availability issue for "
                        f"[cyan]{token_mint[:8]}[/cyan]... waiting {wait_time}s "
                        f"(retry {retry_count + 1})"
                    ),
                    extra={"markup": True},
                )
                await asyncio.sleep(wait_time)
                return await fetch_symbol_from_dexscreener(
                    client, token_mint, retry_count + 1
                )
        # Other statuses fall through to None
    except httpx.TimeoutException:
        logger.debug(
            f"Timeout fetching symbol for [cyan]{token_mint[:8]}[/cyan]",
            extra={"markup": True},
        )
    except Exception as e:
        logger.debug(
            f"Error fetching symbol for [cyan]{token_mint[:8]}[/cyan]: {e}",
            extra={"markup": True},
        )
    return None


async def fetch_pair_age_from_dexscreener(
    client: httpx.AsyncClient, token_mint: str, retry_count: int = 0
) -> Optional[Tuple[float, float]]:
    """Fetch pair age (minutes) and log1p(age) from DexScreener.

    Returns (age_min, pair_age_log) or None if unavailable.
    """
    try:
        r = await client.get(DEXSCREENER_SYMBOL_URL.format(token_mint), timeout=10)
        if r.status_code == 200:
            data = r.json()
            pairs = data.get("pairs") or []
            if pairs:
                try:
                    pairs_sorted = sorted(
                        pairs,
                        key=lambda x: float(x.get("liquidity", {}).get("usd", 0)),
                        reverse=True,
                    )
                except Exception:
                    pairs_sorted = pairs
                best = pairs_sorted[0]
                created_ms = best.get("pairCreatedAt")
                if created_ms:
                    try:
                        created_s = float(created_ms) / 1000.0
                        now_s = datetime.utcnow().timestamp()
                        age_min = max(0.0, (now_s - created_s) / 60.0)
                        return age_min, float(log1p(age_min))
                    except Exception:
                        return None
        elif r.status_code in (429, 503, 502):
            if retry_count < 3:
                wait_time = (retry_count + 1) * 2
                await asyncio.sleep(wait_time)
                return await fetch_pair_age_from_dexscreener(
                    client, token_mint, retry_count + 1
                )
    except Exception:
        return None
    return None


async def fetch_dex_reference_values(
    client: httpx.AsyncClient, token_mint: str
) -> Optional[Tuple[Optional[float], Optional[float], Optional[float]]]:
    """Fetch DexScreener reference values (priceUsd, volume_m5 USD, liquidity_usd).

    Returns a tuple (price_usd, volume_m5_usd, liquidity_usd). Missing fields are None.
    """
    try:
        r = await client.get(DEXSCREENER_SYMBOL_URL.format(token_mint), timeout=8)
        if r.status_code == 200:
            data = r.json()
            pairs = data.get("pairs") or []
            if not pairs:
                return None
            try:
                pairs_sorted = sorted(
                    pairs,
                    key=lambda x: float(x.get("liquidity", {}).get("usd", 0)),
                    reverse=True,
                )
            except Exception:
                pairs_sorted = pairs
            best = pairs_sorted[0] if pairs_sorted else None
            if not isinstance(best, dict):
                return None
            price_usd = None
            volume_m5_usd = None
            liquidity_usd = None
            try:
                price_usd = float(best.get("priceUsd")) if best.get("priceUsd") is not None else None
            except Exception:
                price_usd = None
            try:
                vol = best.get("volume", {})
                volume_m5_usd = float(vol.get("m5")) if vol and vol.get("m5") is not None else None
            except Exception:
                volume_m5_usd = None
            try:
                liq = best.get("liquidity", {})
                liquidity_usd = float(liq.get("usd")) if liq and liq.get("usd") is not None else None
            except Exception:
                liquidity_usd = None
            return price_usd, volume_m5_usd, liquidity_usd
    except Exception:
        return None
    return None


async def get_sol_usd_price(client: httpx.AsyncClient) -> Optional[float]:
    """Get SOL/USD spot price using median of multiple sources, cached briefly."""
    global _sol_usd_price_cache, _sol_usd_price_cache_time
    now = time.time()
    if (
        _sol_usd_price_cache is not None
        and _sol_usd_price_cache_time is not None
        and (now - _sol_usd_price_cache_time) < _SOL_PRICE_TTL_SECONDS
    ):
        return _sol_usd_price_cache

    async def _fetch_coingecko() -> Optional[float]:
        try:
            r = await client.get(SOL_USD_FEED_URL, timeout=5)
            if r.status_code == 200:
                data = r.json()
                val = data.get("solana", {}).get("usd") if isinstance(data, dict) else None
                return float(val) if val is not None else None
        except Exception:
            return None
        return None

    async def _fetch_binance() -> Optional[float]:
        try:
            r = await client.get(BINANCE_SOL_TICKER_URL, timeout=5)
            if r.status_code == 200:
                data = r.json()
                price_str = data.get("price") if isinstance(data, dict) else None
                return float(price_str) if price_str is not None else None
        except Exception:
            return None
        return None

    async def _fetch_coinbase() -> Optional[float]:
        try:
            r = await client.get(COINBASE_SOL_TICKER_URL, timeout=5)
            if r.status_code == 200:
                data = r.json()
                price_str = data.get("price") if isinstance(data, dict) else None
                return float(price_str) if price_str is not None else None
        except Exception:
            return None
        return None

    try:
        results = await asyncio.gather(
            _fetch_coingecko(), _fetch_binance(), _fetch_coinbase(), return_exceptions=True
        )
        prices: list[float] = []
        for res in results:
            try:
                if isinstance(res, (int, float)):
                    prices.append(float(res))
            except Exception:
                pass
        if prices:
            median_price = statistics.median(prices)
            _sol_usd_price_cache = float(median_price)
            _sol_usd_price_cache_time = now
            return _sol_usd_price_cache
    except Exception:
        return _sol_usd_price_cache
    return _sol_usd_price_cache

async def fetch_features_for_token(
    token_mint: str,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Fetch and map features from the custom metrics API.

    Returns a tuple of (features_dict, token_symbol_str). The symbol is not
    provided by the metrics API, so this returns "N/A" unless we add another
    symbol source later.
    """
    def _to_float(val: Any, default: float = 0.0) -> float:
        try:
            if val is None:
                return default
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, str) and val.strip() != "":
                return float(val)
            return default
        except Exception:
            return default

    features: Dict[str, Any] = {col: 0.0 for col in NUM_COLS}
    features["token_mint"] = token_mint
    token_symbol: Optional[str] = "N/A"

    async with httpx.AsyncClient() as client:
        # Fetch metrics from custom API
        metrics = await fetch_dex_data(client, token_mint)

        # Fetch symbol separately from DexScreener for UI
        sym = await fetch_symbol_from_dexscreener(client, token_mint)
        if isinstance(sym, str) and sym.strip():
            token_symbol = sym

        if metrics:
            # Optional SOL->USD conversion if metrics are in SOL
            sol_usd: Optional[float] = None
            if METRICS_UNIT == "SOL":
                sol_usd = await get_sol_usd_price(client)

            # Core model features (keep names consistent with NUM_COLS)
            price_val = _to_float(metrics.get("price"))
            if METRICS_UNIT == "SOL" and sol_usd:
                features["price"] = price_val * sol_usd
            else:
                features["price"] = price_val

            # API returns volume_5m
            vol5_val = _to_float(metrics.get("volume_5m"))
            if METRICS_UNIT == "SOL" and sol_usd:
                features["volume_m5"] = vol5_val * sol_usd * VOLUME_MULTIPLIER
            else:
                features["volume_m5"] = vol5_val * VOLUME_MULTIPLIER
            features["trend5m"] = _to_float(metrics.get("trend5m"))
            features["trend15m"] = _to_float(metrics.get("trend15m"))
            features["rsi14"] = _to_float(metrics.get("rsi14"), 50.0)
            features["macd_fast"] = _to_float(metrics.get("macd_fast"))
            features["macd_slow"] = _to_float(metrics.get("macd_slow"))
            features["macd_hist"] = _to_float(metrics.get("macd_hist"))
            features["buys_per_min"] = _to_float(metrics.get("buys_per_min"))
            features["buyer_sell_gap"] = _to_float(metrics.get("buyer_sell_gap"))
            liq_val = _to_float(metrics.get("liquidity"))
            if METRICS_UNIT == "SOL" and sol_usd:
                features["liquidity"] = liq_val * sol_usd * LIQUIDITY_MULTIPLIER
            else:
                features["liquidity"] = liq_val * LIQUIDITY_MULTIPLIER
            features["buyers_total"] = _to_float(metrics.get("buyers_total"))
            features["sellers_total"] = _to_float(metrics.get("sellers_total"))

            # Logs may be provided; otherwise derive from totals if available
            buyers_total_log = metrics.get("buyers_total_log")
            sellers_total_log = metrics.get("sellers_total_log")
            if buyers_total_log is None:
                buyers_total_log = log1p(max(0.0, features["buyers_total"]))
            if sellers_total_log is None:
                sellers_total_log = log1p(max(0.0, features["sellers_total"]))
            features["buyers_total_log"] = _to_float(buyers_total_log)
            features["sellers_total_log"] = _to_float(sellers_total_log)

            # Age metrics may be missing (null) in the API
            age_min = metrics.get("age_min")
            pair_age_log = metrics.get("pair_age_log")
            if age_min is None or pair_age_log is None:
                # Try to fetch from DexScreener
                age_tuple = await fetch_pair_age_from_dexscreener(client, token_mint)
                if age_tuple is not None:
                    features["age_min"], features["pair_age_log"] = age_tuple
                else:
                    # Default to 1 day age if unknown
                    features["age_min"] = 1440.0
                    features["pair_age_log"] = log1p(1440)
            else:
                features["age_min"] = _to_float(age_min)
                features["pair_age_log"] = _to_float(pair_age_log)

            # Extra fields from API (not necessarily used by the model but useful for UI/analytics)
            extra_fields = [
                "vwap_distance",
                "volume_accel",
                "price_delta_pct",
                "price_velocity_3s",
                "price_accel",
                "rsi14_delta",
                "macd_hist_delta",
                "drawdown_5s",
                "seconds_elapsed",
            ]
            for key in extra_fields:
                features[key] = _to_float(metrics.get(key))

            # Optional Dex-based calibration to nudge values toward DexScreener (within bounds)
            if METRICS_CALIBRATE_WITH_DEX:
                now = time.time()
                cached = _calibration_cache.get(token_mint)
                ts = _calibration_cache_time.get(token_mint)
                if not cached or not ts or (now - ts) > CALIBRATION_TTL_SECONDS:
                    dex_refs = await fetch_dex_reference_values(client, token_mint)
                    if dex_refs:
                        dex_price_usd, dex_vol_m5_usd, dex_liq_usd = dex_refs
                        # Compute multiplicative factors with safety bounds
                        def bounded_factor(target: Optional[float], current: float) -> float:
                            try:
                                if target is None or current <= 0:
                                    return 1.0
                                factor = float(target) / float(current)
                                upper = CALIBRATION_MAX_FACTOR
                                lower = 1.0 / CALIBRATION_MAX_FACTOR
                                return max(lower, min(upper, factor))
                            except Exception:
                                return 1.0

                        price_factor = bounded_factor(dex_price_usd, features.get("price", 0.0))
                        vol_factor = bounded_factor(dex_vol_m5_usd, features.get("volume_m5", 0.0))
                        liq_factor = bounded_factor(dex_liq_usd, features.get("liquidity", 0.0))
                        _calibration_cache[token_mint] = (
                            price_factor,
                            vol_factor,
                            liq_factor,
                            now,
                        )
                        _calibration_cache_time[token_mint] = now
                        # Apply calibration
                        features["price"] *= price_factor
                        features["volume_m5"] *= vol_factor
                        features["liquidity"] *= liq_factor
                else:
                    price_factor, vol_factor, liq_factor, _ = cached
                    features["price"] *= price_factor
                    features["volume_m5"] *= vol_factor
                    features["liquidity"] *= liq_factor

            logger.info(
                (
                    "Successfully fetched data from Metrics API for "
                    f"[cyan]{token_mint[:8]} ({token_symbol})[/cyan]."
                ),
                extra={"markup": True},
            )
        else:
            logger.warning(
                (
                    f"No Metrics API data found for [cyan]{token_mint[:8]}[/cyan]. "
                    "Using default values."
                ),
                extra={"markup": True},
            )
            # Sensible defaults for missing data
            features["rsi14"] = 50.0
            features["age_min"] = 1440.0
            features["pair_age_log"] = log1p(1440)

    # Log population coverage for visibility
    populated_count = sum(1 for col in NUM_COLS if features.get(col, 0.0) != 0.0)
    logger.info(
        (
            f"Populated [bold green]{populated_count}/{len(NUM_COLS)}[/bold green] "
            f"features for [cyan]{token_mint[:8]} ({token_symbol})[/cyan]."
        ),
        extra={"markup": True},
    )

    # Update historical buffer with current data point for sequence building
    try:
        current_time = time.time()
        price = features.get("price", 0.0)
        volume = features.get("volume_m5", 0.0)
        buys = features.get("buyers_total", 0.0)
        sells = features.get("sellers_total", 0.0)
        liquidity = features.get("liquidity", 0.0)
        price_change = features.get("trend5m", 0.0)
        
        historical_buffer.add_data_point(
            timestamp=current_time,
            price=price,
            volume=volume,
            buys=buys,
            sells=sells,
            liquidity=liquidity,
            price_change=price_change
        )
        
        logger.debug(f"Added data point to historical buffer: price={price:.6f}, buffer_size={len(historical_buffer.prices)}")
    except Exception as e:
        logger.warning(f"Failed to update historical buffer: {e}")

    return features, token_symbol

# --- Inference Server Management ---
def is_server_running() -> bool:
    try:
        resp = requests.get(f"{INFERENCE_SERVER_URL}/health", timeout=2)
        return resp.status_code == 200 and resp.json().get("status") == "healthy"
    except requests.exceptions.ConnectionError:
        return False
    except Exception as e:
        logger.debug(f"Server health check failed: {e}")
        return False

async def are_both_models_ready(test_features: Dict[str, Any]) -> bool:
    """Test that both buy and sell models are ready and responding"""
    try:
        # Test buy model
        buy_prediction = await fetch_prediction(test_features)
        if not buy_prediction:
            logger.debug("Buy model not ready - no prediction returned")
            return False
            
        # Test sell model with minimal data
        sell_prediction = await fetch_sell_prediction(
            test_features, test_features, 5.0,
            [test_features.get("price", 0.0)],
            [test_features.get("rsi14", 50.0)],
            [test_features.get("macd_hist", 0.0)]
        )
        if not sell_prediction:
            logger.debug("Sell model not ready - no prediction returned")
            return False
            
        logger.debug("Both buy and sell models are ready")
        return True
    except Exception as e:
        logger.debug(f"Models readiness check failed: {e}")
        return False

def kill_existing_server():
    """Kill any existing inference server process on the port."""
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        # Use lsof to find process using the port
        try:
            result = subprocess.run(
                ["lsof", "-ti", f":{INFERENCE_SERVER_PORT}"],
                capture_output=True,
                text=True
            )
            if result.returncode == 0 and result.stdout.strip():
                pids = result.stdout.strip().split('\n')
                for pid in pids:
                    try:
                        os.kill(int(pid), 9)
                        logger.info(f"Killed existing process {pid} on port {INFERENCE_SERVER_PORT}")
                    except (ValueError, ProcessLookupError):
                        pass
        except FileNotFoundError:
            # lsof not available, try netstat
            pass
    # For Windows, would need different approach using netstat

def start_inference_server(model_key: str = "standard") -> Optional[subprocess.Popen]:
    logger.info("Attempting to start inference server...")
    
    # Kill any existing server first to avoid port conflicts
    kill_existing_server()
    time.sleep(0.5)  # Give OS time to free the port
    
    if not SERVER_SCRIPT.exists():
        logger.error(f"[bold red]Error: Inference server script not found at {SERVER_SCRIPT}. Cannot start server.[/bold red]", extra={"markup":True})
        return None
    try:
        # Set working directory to crypto_one_ft for proper imports
        working_dir = SERVER_SCRIPT.parent.parent  # Go to crypto_one_ft directory
        
        # Ensure the working directory exists and is correct
        if not working_dir.exists():
            logger.error(f"[bold red]Working directory does not exist: {working_dir}[/bold red]", extra={"markup":True})
            return None
            
        env = os.environ.copy()

        # Set up environment with sell threshold of 0.7 to match test model performance
        env.update({
            "SELL_THRESHOLD_SHORT": "0.7",    # 70% confidence threshold
            "SELL_THRESHOLD_MEDIUM": "0.7",   # 70% confidence threshold  
            "SELL_THRESHOLD_LONG": "0.7",     # 70% confidence threshold
            "SELL_TEMPERATURE": "1.2"          # Reduce extreme predictions
        })

        # Prepare sell v89 assets before the server starts (weights + scaler)
        try:
            prepare_sell_v89_assets()
        except Exception as e:
            logger.warning(f"Sell v89 preparation warning: {e}")
        
        # Ensure PYTHONPATH includes the project directories
        python_path = str(project_root)
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = f"{python_path}{os.pathsep}{env['PYTHONPATH']}"
        else:
            env["PYTHONPATH"] = python_path
            
        logger.info(f"Starting server from directory: {working_dir}")
        logger.info(f"Using Python: {sys.executable}")
        logger.info(f"Selected model: {model_key}")
        logger.info("🎯 Sell threshold set to 0.7 (70% confidence) to match test model performance")
        
        # Get the model file path
        model_info = AVAILABLE_MODELS.get(model_key, AVAILABLE_MODELS["standard"])
        model_file = model_info["file"]
        
        # Use the absolute path to the server script
        server_script_abs = SERVER_SCRIPT.resolve()
        
        proc = subprocess.Popen(
            [sys.executable, str(server_script_abs), "--model", model_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(working_dir),  # Run from crypto_one_ft directory
            env=env
        )
        logger.info(f"Inference server process started (PID: {proc.pid}). Waiting for it to become healthy...")
        
        # Check if process started successfully
        time.sleep(2)  # Give it more time to start
        if proc.poll() is not None:
            # Process already terminated
            stdout, stderr = proc.communicate()
            logger.error(f"[bold red]Server process terminated immediately.[/bold red]", extra={"markup":True})
            if stdout:
                logger.error(f"Server stdout: {stdout}")
            if stderr:
                logger.error(f"Server stderr: {stderr}")
            logger.error(f"[bold red]Working directory was: {working_dir}[/bold red]", extra={"markup":True})
            logger.error(f"[bold red]Server script path: {server_script_abs}[/bold red]", extra={"markup":True})
            return None
            
        return proc
    except Exception as e:
        logger.error(f"[bold red]Failed to start inference server: {e}[/bold red]", extra={"markup":True})
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return None


async def wait_for_server(timeout: int = 30, server_proc: Optional[subprocess.Popen] = None):
    logger.info("Waiting for inference server to become healthy...")
    for i in range(timeout):
        # Check if server process died
        if server_proc and server_proc.poll() is not None:
            stdout, stderr = server_proc.communicate()
            logger.error("❌ [bold red]Server process died during startup.[/bold red]", extra={"markup":True})
            if stdout:
                logger.error(f"Server stdout: {stdout}")
            if stderr:
                logger.error(f"Server stderr: {stderr}")
            return False
            
        if is_server_running():
            logger.info("✅ [bold green]Inference server is healthy![/bold green]", extra={"markup":True})
            return True
        if i % 5 == 0 and i > 0: # Log a waiting message periodically
            logger.info(f"Still waiting for server... ({i}/{timeout}s)")
        await asyncio.sleep(1)
    logger.error("❌ [bold red]Inference server did not become healthy in time.[/bold red]", extra={"markup":True})
    return False

async def fetch_prediction(features: Dict[str, Any], retry_count: int = 0) -> Optional[Dict[str, Any]]:
    url = f"{INFERENCE_SERVER_URL}/predict"
    max_retries = 2
    
    # Using httpx for async consistency
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(url, json=features, timeout=10)
            resp.raise_for_status() # Raises HTTPStatusError for 4xx/5xx
            return resp.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"Server error during prediction: {e.response.status_code} - {e.response.text}", extra={"markup":True})
            # Don't retry on 4xx client errors, only on 5xx server errors
            if e.response.status_code >= 500 and retry_count < max_retries:
                wait_time = (retry_count + 1) * 2  # 2, 4 seconds
                logger.warning(f"Retrying prediction in {wait_time}s... (attempt {retry_count + 1}/{max_retries})")
                await asyncio.sleep(wait_time)
                return await fetch_prediction(features, retry_count + 1)
        except httpx.RequestError as e:
            logger.error(f"Request error during prediction: {e}", extra={"markup":True})
            # Retry on connection errors
            if retry_count < max_retries:
                wait_time = (retry_count + 1) * 2  # 2, 4 seconds
                logger.warning(f"Retrying prediction in {wait_time}s... (attempt {retry_count + 1}/{max_retries})")
                await asyncio.sleep(wait_time)
                return await fetch_prediction(features, retry_count + 1)
        except json.JSONDecodeError:
            logger.error("Failed to decode JSON response from server.", extra={"markup":True})
        except Exception as e:
            logger.error(f"Unexpected error during prediction: {e}", extra={"markup":True})
        return None

async def fetch_sell_prediction(
    features: Dict[str, Any], 
    buy_features: Dict[str, Any],
    seconds_elapsed: float,
    price_history: List[float],
    rsi_history: List[float],
    macd_hist_history: List[float],
    retry_count: int = 0,
    feature_sequence: List[Dict[str, Any]] = None,
    elapsed_sequence: List[float] = None
) -> Optional[Dict[str, Any]]:
    """Fetch sell prediction from the inference server - supports both single snapshot and sequences"""
    url = f"{INFERENCE_SERVER_URL}/predict_sell"
    max_retries = 2
    
    # Calculate derived features
    price_delta_pct = 0.0
    price_velocity_3s = 0.0
    price_accel = 0.0
    rsi14_delta = 0.0
    macd_hist_delta = 0.0
    
    # Calculate price delta from buy
    if buy_features.get("price") and features.get("price"):
        price_delta_pct = ((features["price"] - buy_features["price"]) / buy_features["price"]) * 100
    
    # Calculate velocity if we have enough price history (need 4 points for 3 intervals)
    if len(price_history) >= 4:
        # Price velocity over last 3 intervals (each interval is 0.4s)
        recent_prices = price_history[-4:]
        if recent_prices[0] > 0:
            price_velocity_3s = ((recent_prices[-1] - recent_prices[0]) / recent_prices[0]) * 100
        
        # Calculate acceleration if we have enough data
        if len(price_history) >= 7:
            # Calculate velocity at two different times
            older_prices = price_history[-7:-4]
            if older_prices[0] > 0:
                older_velocity = ((older_prices[-1] - older_prices[0]) / older_prices[0]) * 100
                price_accel = price_velocity_3s - older_velocity
    
    # Calculate RSI delta
    if rsi_history and len(rsi_history) > 0:
        buy_rsi = rsi_history[0] if rsi_history[0] > 0 else 50.0
        current_rsi = features.get("rsi14", buy_rsi)
        rsi14_delta = current_rsi - buy_rsi
    
    # Calculate MACD histogram delta
    if macd_hist_history and len(macd_hist_history) > 0:
        buy_macd_hist = macd_hist_history[0] if macd_hist_history[0] != 0 else 0.0
        current_macd_hist = features.get("macd_hist", buy_macd_hist)
        macd_hist_delta = current_macd_hist - buy_macd_hist
    
    # --- Prefer API-provided 256-step sequences for the new sell model ---
    use_sequence = True  # default to sequence mode for v89+

    async def _fetch_sequence_from_api(token_mint: str) -> Tuple[Optional[List[List[float]]], Optional[List[float]], Optional[List[str]]]:
        """Get full sell sequence from the public API.

        Tries common endpoint variants and returns (sequence_features, elapsed_seconds_sequence, feature_names).
        """
        base = DEX_URL.format(token_mint)
        # Try a few likely patterns
        candidates = [
            f"{base}/sequence?len=256",
            f"{base}/sequence?seq_len=256",
            f"{base}/sequence",
        ]
        # If base matches .../token/{mint}, also try .../sequence/{mint}
        if "/token/" in DEX_URL:
            root = DEX_URL.split("/token/")[0].rstrip('/')
            candidates.extend([
                f"{root}/sequence/{token_mint}?len=256",
                f"{root}/sequence/{token_mint}"
            ])
        async with httpx.AsyncClient() as client:
            for url in candidates:
                try:
                    r = await client.get(url, timeout=8)
                    if r.status_code != 200:
                        continue
                    data = r.json()
                    # Flexible key handling
                    seq = data.get('sequence_features') or data.get('sequence') or data.get('sequences') or data.get('seq')
                    if isinstance(seq, list) and seq and isinstance(seq[0], list):
                        elapsed_seq = data.get('elapsed_seconds_sequence') or data.get('elapsed')
                        feat_names = data.get('feature_names')
                        return seq, elapsed_seq, feat_names
                except Exception:
                    continue
        return None, None, None
    
    if use_sequence:
        # Build sequence from historical buffer instead of using single snapshots
        try:
            if len(historical_buffer.prices) >= 10:  # Need at least 10 data points for meaningful sequence
                # Build sequence from historical buffer
                sequence_features = []
                elapsed_seq_out = []
                buffer_size = len(historical_buffer.prices)
                
                # Get the last 256 data points (or all available if less)
                seq_len = min(256, buffer_size)
                
                # Build feature rows for each timestep
                for i in range(buffer_size - seq_len, buffer_size):
                    # Calculate seconds elapsed from start of sequence
                    timestep_elapsed = seconds_elapsed * (i - (buffer_size - seq_len) + 1) / seq_len
                    
                    # Build feature row using historical buffer data at specific timestep
                    feature_row = historical_buffer.build_feature_row(buy_features, timestep_elapsed, timestep_index=i)
                    if feature_row:
                        sequence_features.append(feature_row)
                        elapsed_seq_out.append(timestep_elapsed)
                
                seconds_elapsed_for_threshold = elapsed_seq_out[-1] if elapsed_seq_out else seconds_elapsed
                logger.debug(f"Built sequence from historical buffer: {len(sequence_features)} timesteps, buffer_size={buffer_size}")
            else:
                # Fall back to single timestep if not enough historical data
                logger.warning(f"Insufficient historical data ({len(historical_buffer.prices)} points), using single timestep")
                feature_row = historical_buffer.build_feature_row(buy_features, seconds_elapsed, timestep_index=-1)
                sequence_features = [feature_row] if feature_row else []
                elapsed_seq_out = [seconds_elapsed] if feature_row else None
                seconds_elapsed_for_threshold = seconds_elapsed
        except Exception as e:
            logger.error(f"Failed to build sequence from historical buffer: {e}")
            # Fall back to single snapshot
            built = build_sell_row_from_snapshot(features) if 'build_sell_row_from_snapshot' in globals() else []
            sequence_features = [built] if built else []
            elapsed_seq_out = [seconds_elapsed] if built else None
            seconds_elapsed_for_threshold = seconds_elapsed
            
        # If we failed to build any sequence rows, fall back to snapshot path
        if not sequence_features:
            use_sequence = False

        # Helper to compute dynamic fields per timestep
        def compute_dynamic_fields(idx: int, hist: Dict[str, Any]) -> Dict[str, float]:
            # seconds_elapsed per step
            step_elapsed = float(elapsed_sequence[-8:][idx] if elapsed_sequence and len(elapsed_sequence) >= 8 else seconds_elapsed)
            # price delta from buy
            buy_p = float(buy_features.get("price", 0.0) or 0.0)
            cur_p = float(hist.get("price", buy_p) or buy_p)
            delta_pct = ((cur_p - buy_p) / buy_p * 100.0) if buy_p > 0 else 0.0
            # velocity vs 3 steps back
            vel_3 = 0.0
            if idx >= 3:
                p3 = float(sliced_sequence[idx-3].get("price", 0.0) or 0.0)
                if p3 > 0:
                    vel_3 = ((cur_p - p3) / p3) * 100.0
            # simple accel (leave as 0.0 for stability)
            accel = 0.0
            # deltas
            rsi_delta = float(hist.get("rsi14", 50.0) or 50.0) - float(buy_features.get("rsi14", 50.0) or 50.0)
            macd_delta = float(hist.get("macd_hist", 0.0) or 0.0) - float(buy_features.get("macd_hist", 0.0) or 0.0)
            return {
                "seconds_elapsed": step_elapsed,
                "price_delta_pct": float(delta_pct),
                "price_velocity_3s": float(vel_3),
                "price_accel": float(accel),
                "rsi14_delta": float(rsi_delta),
                "macd_hist_delta": float(macd_delta),
            }

        # Debug feature count
        if sequence_features:
            fc = len(sequence_features[0])
            expected = len(SELL_V89_FEATURE_NAMES) if SELL_V89_FEATURE_NAMES else fc
            if fc != expected:
                logger.warning(f"Sell sequence feature count: got {fc}, expected {expected}")

        sell_features = {
            "token_mint": features.get("token_mint", ""),
            "seconds_elapsed": seconds_elapsed_for_threshold,
            "sequence_features": sequence_features,
            "elapsed_seconds_sequence": elapsed_seq_out,
        }
    else:
        # Fallback to single snapshot request (backward compatibility)
        logger.debug(f"Using single snapshot sell prediction (sequence length: {len(feature_sequence) if feature_sequence else 0})")
        
        sell_features = {
            "token_mint": features.get("token_mint", ""),
            # Current metrics (ensure all NUM_COLS features are included)
            **{k: features.get(k, 0.0) for k in NUM_COLS},
            # Additional sell features
            "seconds_elapsed": seconds_elapsed,
            "price_delta_pct": price_delta_pct,
            "price_velocity_3s": price_velocity_3s,
            "price_accel": price_accel,
            "rsi14_delta": rsi14_delta,
            "macd_hist_delta": macd_hist_delta,
            # Buy metrics (all the ones the sell model expects)
            "buy_price": buy_features.get("price", 0.0),
            "buy_volume_m5": buy_features.get("volume_m5", 0.0),
            "buy_trend5m": buy_features.get("trend5m", 0.0),
            "buy_trend15m": buy_features.get("trend15m", 0.0),
            "buy_buys_per_min": buy_features.get("buys_per_min", 0.0),
            "buy_buyer_sell_gap": buy_features.get("buyer_sell_gap", 0.0),
        }
    
    # Debug log for sell prediction features (occasionally)
    import random
    if random.random() < 0.05:  # 5% chance to debug log
        logger.debug(f"Sell prediction features: {len(sell_features)} total, seconds_elapsed: {seconds_elapsed:.1f}, price_delta: {price_delta_pct:.2f}%")
    
    # Using httpx for async consistency
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(url, json=sell_features, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"Server error during sell prediction: {e.response.status_code} - {e.response.text}", extra={"markup":True})
            if e.response.status_code >= 500 and retry_count < max_retries:
                wait_time = (retry_count + 1) * 2
                logger.warning(f"Retrying sell prediction in {wait_time}s... (attempt {retry_count + 1}/{max_retries})")
                await asyncio.sleep(wait_time)
                return await fetch_sell_prediction(features, buy_features, seconds_elapsed, 
                                                 price_history, rsi_history, macd_hist_history, 
                                                 retry_count + 1)
        except Exception as e:
            logger.error(f"Error during sell prediction: {e}", extra={"markup":True})
            if retry_count < max_retries:
                wait_time = (retry_count + 1) * 2
                logger.warning(f"Retrying sell prediction in {wait_time}s... (attempt {retry_count + 1}/{max_retries})")
                await asyncio.sleep(wait_time)
                return await fetch_sell_prediction(features, buy_features, seconds_elapsed,
                                                 price_history, rsi_history, macd_hist_history,
                                                 retry_count + 1)
        return None

# --- Main Application Logic with Rich UI ---
async def process_token_once(
    token_mint: str,
    token_symbol: Optional[str], # Symbol is fetched by the caller (main or single mode logic)
    model_key: str = "standard"
) -> None: # Returns None as it now only prints for single mode
    """
    Fetches features, gets predictions from both buy and sell models, and displays results for Single Prediction mode.
    """
    display_name = f"{token_symbol} ({token_mint[:8]})" if token_symbol and token_symbol != "N/A" else token_mint[:8]
    
    console.print()
    show_spinner(f"Fetching features for {display_name}")

    current_features, actual_symbol = await fetch_features_for_token(token_mint)
    display_token_symbol = actual_symbol if actual_symbol else token_symbol
    
    # Get both buy and sell predictions
    show_spinner("Getting buy model prediction")
    buy_prediction = await fetch_prediction(current_features)
    
    show_spinner("Getting sell model prediction")
    # For sell prediction, build minimal 1-step sequence row using API snapshot when available
    api_snap = await fetch_sell_snapshot(token_mint)
    sell_row = build_sell_row_from_snapshot(api_snap or current_features, fallback_features=current_features)
    sell_prediction = await fetch_sell_prediction(
        current_features,
        current_features,
        5.0,
        [current_features.get("price", 0.0)],
        [current_features.get("rsi14", 50.0)],
        [current_features.get("macd_hist", 0.0)],
        feature_sequence=[sell_row] if sell_row else None,
        elapsed_sequence=[5.0] if sell_row else None
    )

    console.print()
    console.print("[dim]─" * 60 + "[/dim]")
    console.print()
    
    # Token header
    title_name = f"{display_token_symbol} ({token_mint})" if display_token_symbol and display_token_symbol != "N/A" else token_mint
    console.print(f"[bold]Token Analysis: {title_name}[/bold]")
    console.print()
    
    # Key metrics in a clean format
    console.print("[bold]Key Metrics:[/bold]")
    key_metrics = [
        ("Price", f"${current_features.get('price', 0):.6f}"),
        ("Liquidity", f"${current_features.get('liquidity', 0):,.0f}"),
        ("Volume (5m)", f"${current_features.get('volume_m5', 0):,.0f}"),
        ("Trend (5m)", f"{current_features.get('trend5m', 0):.2f}%"),
        ("RSI", f"{current_features.get('rsi14', 50):.1f}"),
        ("Buyers/min", f"{current_features.get('buys_per_min', 0):.1f}")
    ]
    
    for metric, value in key_metrics:
        console.print(f"  {metric}: [cyan]{value}[/cyan]")
    
    console.print()
    console.print("[bold]Model Predictions:[/bold]")
    console.print()
    
    # Buy prediction
    if buy_prediction:
        class_name = buy_prediction.get("class_name", "N/A")
        conf = buy_prediction.get("conf", 0.0)
        pred_color = "green" if class_name.lower() == "profit" else "red" if class_name.lower() == "loss" else "yellow"
        
        console.print("  [bold]Buy Model (Entry Signal):[/bold]")
        console.print(f"    Signal: [{pred_color}]{class_name.upper()}[/{pred_color}]")
        console.print(f"    Confidence: [cyan]{conf:.1%}[/cyan]")
        
        # Show probabilities if available
        probs = buy_prediction.get("probabilities", {})
        if probs:
            console.print(f"    Profit: {probs.get('profit', 0):.1%} | Loss: {probs.get('loss', 0):.1%} | Neutral: {probs.get('neutral', 0):.1%}")
    else:
        console.print("  [bold]Buy Model:[/bold] [red]Prediction failed[/red]")
    
    console.print()
    
    # Sell prediction
    if sell_prediction:
        sell_now = sell_prediction.get("sell_now", False)
        sell_prob = sell_prediction.get("sell_probability", 0.0)
        roi_pred = sell_prediction.get("roi_prediction", 0.0)
        threshold = sell_prediction.get("threshold_used", 0.5)
        
        pred_color = "red" if sell_now else "green"
        signal = "SELL NOW" if sell_now else "HOLD"
        
        console.print("  [bold]Sell Model (Exit Signal):[/bold]")
        console.print(f"    Signal: [{pred_color}]{signal}[/{pred_color}]")
        console.print(f"    Sell Probability: [cyan]{sell_prob:.1%}[/cyan]")
        console.print(f"    ROI Prediction: [cyan]{roi_pred:+.1f}%[/cyan]")
        console.print(f"    Threshold: {threshold:.0%}")
    else:
        console.print("  [bold]Sell Model:[/bold] [red]Prediction failed[/red]")
    
    console.print()
    console.print("[bold]AI Analysis:[/bold]")
    
    # Interpretation
    if buy_prediction and sell_prediction:
        buy_class = buy_prediction.get("class_name", "").lower()
        buy_conf = buy_prediction.get("conf", 0.0)
        sell_now = sell_prediction.get("sell_now", False)
        sell_prob = sell_prediction.get("sell_probability", 0.0)
        roi_pred = sell_prediction.get("roi_prediction", 0.0)
        
        if buy_class == "profit" and buy_conf > 0.8:
            if sell_now:
                console.print("  [yellow]⚠️  CONFLICTING SIGNALS[/yellow]")
                console.print("  [dim]Buy model suggests profit but sell model recommends exit.[/dim]")
                console.print("  [dim]Consider market volatility and risk tolerance.[/dim]")
            else:
                console.print("  [green]✅ BULLISH SETUP[/green]")
                console.print("  [dim]Strong profit signal with positive exit outlook.[/dim]")
                console.print("  [dim]Good entry opportunity.[/dim]")
        elif buy_class == "loss" or buy_conf < 0.5:
            if sell_now:
                console.print("  [red]🚨 BEARISH CONSENSUS[/red]")
                console.print("  [dim]Both models suggest avoiding this position.[/dim]")
                console.print("  [dim]High probability of losses.[/dim]")
            else:
                console.print("  [yellow]⚖️  MIXED SIGNALS[/yellow]")
                console.print("  [dim]Weak buy signal but sell model suggests holding.[/dim]")
                console.print("  [dim]Proceed with caution.[/dim]")
        else:  # neutral
            console.print("  [white]😐 NEUTRAL OUTLOOK[/white]")
            console.print("  [dim]No strong directional bias detected.[/dim]")
            if sell_now:
                console.print("  [dim]Sell model leans bearish.[/dim]")
            else:
                console.print("  [dim]Sell model suggests patience.[/dim]")
        
        # Add ROI insight if meaningful
        if abs(roi_pred) > 0.5:
            roi_color = "green" if roi_pred > 0 else "red"
            console.print(f"  [dim]Expected ROI: [{roi_color}]{roi_pred:+.1f}%[/{roi_color}][/dim]")
    
    console.print()
    console.print("[dim]─" * 60 + "[/dim]")


# --- New Display Function for Watch Mode ---
def _build_watch_mode_layout(
    token_mint: str,
    token_symbol: Optional[str],
    current_features: Dict[str, Any],
    current_prediction: Optional[Dict[str, Any]],
    current_sell_prediction: Optional[Dict[str, Any]],
    previous_features: Optional[Dict[str, Any]],
    previous_prediction: Optional[Dict[str, Any]],
    previous_sell_prediction: Optional[Dict[str, Any]],
    is_holding: bool,
    buy_price: Optional[float],
    buy_confidence: Optional[float],
    buy_timestamp: Optional[datetime],
    current_price_for_roi: Optional[float],
    session_trades: List[Dict[str, Any]],
    cumulative_session_roi: float,
    highest_price_while_holding: Optional[float] = None,
    stop_loss_percentage: float = 0.0,
    stop_loss_enabled: bool = False,
    model_key: str = "standard",
    server_status: str = "healthy",
    na_grace_remaining: Optional[float] = None,
    highest_sell_prob_while_holding: Optional[float] = None,
    current_sell_prob: Optional[float] = None,
    buy_sell_threshold: Optional[float] = None,
    pending_sell: Optional[Dict[str, Any]] = None,
    sell_initiated_but_not_confirmed: bool = False,
    sell_sequence_rows: Optional[List[List[float]]] = None,
    sell_elapsed_rows: Optional[List[float]] = None,
    buy_features: Optional[Dict[str, Any]] = None
) -> Layout:
    """Constructs the Rich Layout for watch mode."""
    layout = Layout(name="root")
    layout.split_column(
        Layout(name="features_and_predictions", ratio=2),
        Layout(name="sell_and_features", ratio=1, size=15),  # Increased from 8 to 15 for more feature visibility
        Layout(name="trading_status", ratio=1, size=7),
        Layout(name="session_and_log", ratio=2)
    )
    
    # Split sell analysis row to have sell details on left and features on right
    layout["sell_and_features"].split_row(
        Layout(name="sell_analysis", ratio=2),
        Layout(name="feature_analysis", ratio=1)
    )

    display_name = f"{token_symbol} ({token_mint[:8]})" if token_symbol and token_symbol != "N/A" else token_mint[:8]
    
    # Add server status indicator to title
    server_indicator = ""
    if server_status == "restarting":
        server_indicator = " [🔄 Server Restarting...]"
    elif server_status == "initializing":
        server_indicator = " [⏳ Models Loading...]"
    elif server_status == "down":
        server_indicator = " [❌ Server Down]"
    elif server_status == "healthy":
        server_indicator = " [✅ Server OK]"

    def format_buy_prediction_panel(prediction_data: Optional[Dict[str, Any]], title_prefix: str = "") -> Panel:
        if prediction_data:
            class_name = prediction_data.get("class_name", "N/A")
            conf = prediction_data.get("conf", 0.0)
            pred_color = "green" if class_name.lower() == "profit" else "red" if class_name.lower() == "loss" else "yellow"
            
            # Get probabilities if available  
            probs = prediction_data.get("probabilities", {})
            prob_text = ""
            if probs:
                profit_prob = probs.get('profit', 0)
                prob_text = f"\nProfit: {profit_prob:.1%}"
            
            return Panel(
                Text(f"Signal: {class_name.upper()}\nConfidence: {conf:.1%}{prob_text}", style=f"bold {pred_color}", justify="center"),
                title=f"{title_prefix}💰 Buy Model",
                border_style="bold blue"
            )
        return Panel(Text("Buy prediction N/A", style="bold red"), title=f"{title_prefix}💰 Buy Model", border_style="red")

    def format_sell_prediction_panel(prediction_data: Optional[Dict[str, Any]], title_prefix: str = "") -> Panel:
        if prediction_data:
            sell_now = prediction_data.get("sell_now", False)
            sell_prob = prediction_data.get("sell_probability", 0.0)
            roi_pred = prediction_data.get("roi_prediction", 0.0)
            threshold = prediction_data.get("threshold_used", 0.5)
            model_type = prediction_data.get("model_type", "sequence")
            
            pred_color = "red" if sell_now else "green"
            signal = "SELL" if sell_now else "HOLD"
            
            content = f"Signal: {signal}\n"
            content += f"Probability: {sell_prob:.6f} ({sell_prob:.2%})\n"
            content += f"ROI Prediction: {roi_pred:+.6f}%\n"
            content += f"Threshold: {threshold:.6f}\n"
            content += f"Model Type: {model_type}"
            
            return Panel(
                Text(content, style=f"bold {pred_color}", justify="left"),
                title=f"{title_prefix}🎯 Sell Model Details",
                border_style="bold yellow"
            )
        return Panel(Text("Sell prediction N/A", style="bold red"), title=f"{title_prefix}🎯 Sell Model", border_style="red")
    
    # Create side-by-side prediction layout
    from rich.columns import Columns
    
    # Compact features table
    compact_feature_table = Table(title=f"📊 Key Features for {display_name} [Refreshed: {datetime.now().strftime('%H:%M:%S')}]{server_indicator}", 
                                  show_header=True, header_style="bold magenta", show_lines=False)
    compact_feature_table.add_column("Feature", style="dim cyan", width=12)
    compact_feature_table.add_column("Value", style="green", width=12)
    compact_feature_table.add_column("Change", style="blue", width=10)

    # Show only key features for compact view
    key_features = ["price", "volume_m5", "trend5m", "rsi14", "liquidity", "buys_per_min"]
    for k in key_features:
        current_val = current_features.get(k, 0.0)
        current_val_str = f"{current_val:.4f}" if isinstance(current_val, float) else str(current_val)
        prev_val = previous_features.get(k, 0.0) if previous_features else 0.0
        
        if isinstance(current_val, (int, float)) and isinstance(prev_val, (int, float)):
            diff = current_val - prev_val
            if abs(diff) > 0.0001:  # Only show significant changes
                change_str = f"[green]+{diff:.3f}[/green]" if diff > 0 else f"[red]{diff:.3f}[/red]"
            else:
                change_str = "─"
        else:
            change_str = "─"
        
        compact_feature_table.add_row(k, current_val_str, Text.from_markup(change_str))

    # Prediction panels side by side
    current_predictions = Columns([
        format_buy_prediction_panel(current_prediction, ""),
        format_sell_prediction_panel(current_sell_prediction, "")
    ], equal=True)
    
    # Features and predictions layout
    features_layout = Layout(name="features_predictions")
    features_layout.split_row(
        Layout(renderable=compact_feature_table, ratio=1),
        Layout(renderable=current_predictions, ratio=2)
    )
    
    layout["features_and_predictions"].update(features_layout)

    # NEW: Enhanced Sell Analysis Panel
    sell_analysis_text = Text()
    
    if current_sell_prediction and is_holding:
        sell_prob = current_sell_prediction.get("sell_probability", 0.0)
        sell_now = current_sell_prediction.get("sell_now", False)
        threshold = current_sell_prediction.get("threshold_used", 0.5)
        model_type = current_sell_prediction.get("model_type", "snapshot")
        roi_pred = current_sell_prediction.get("roi_prediction", 0.0)
        
        # Calculate elapsed time from buy
        elapsed_seconds = (datetime.now() - buy_timestamp).total_seconds() if buy_timestamp else 0.0
        
        # Header with detailed sell model metrics
        prob_color = "red" if sell_prob > 0.7 else "yellow" if sell_prob > 0.4 else "green"
        sell_analysis_text.append("🎯 SELL ANALYSIS (DETAILED)\n", style="bold cyan")
        sell_analysis_text.append(f"Current Probability: ", style="white")
        sell_analysis_text.append(f"{sell_prob:.8f} ({sell_prob:.3%})", style=f"bold {prob_color}")
        sell_analysis_text.append(f"\nROI Prediction: {roi_pred:+.6f}%\n", style="white")
        sell_analysis_text.append(f"Model Type: {model_type}\n", style="white")
        sell_analysis_text.append(f"Elapsed: {elapsed_seconds:.2f}s\n", style="white")
        sell_analysis_text.append(f"Rolling Window: {len(sell_sequence_rows) if sell_sequence_rows else 0}/256 sequences\n", style="white")
        sell_analysis_text.append(f"Elapsed Window: {len(sell_elapsed_rows) if sell_elapsed_rows else 0} points\n", style="white")
        
        # Show detailed buy features being used
        if buy_features:
            sell_analysis_text.append("\n📊 BUY REFERENCE FEATURES:\n", style="bold yellow")
            buy_price_val = buy_features.get("price", 0.0)
            current_price_val = current_features.get("price", 0.0)
            price_delta = ((current_price_val - buy_price_val) / buy_price_val * 100) if buy_price_val > 0 else 0.0
            
            sell_analysis_text.append(f"Buy Price: {buy_price_val:.12f}\n", style="white")
            sell_analysis_text.append(f"Current Price: {current_price_val:.12f}\n", style="white")
            sell_analysis_text.append(f"Price Delta: {price_delta:+.8f}%\n", style="white")
            sell_analysis_text.append(f"Buy RSI14: {buy_features.get('rsi14', 0.0):.8f}\n", style="white")
            sell_analysis_text.append(f"Buy MACD Hist: {buy_features.get('macd_hist', 0.0):.8f}\n", style="white")
            sell_analysis_text.append(f"Buy Volume M5: {buy_features.get('volume_m5', 0.0):.8f}\n", style="white")
        
        # Show current features being passed
        sell_analysis_text.append("\n📈 CURRENT FEATURES:\n", style="bold yellow")
        sell_analysis_text.append(f"RSI14: {current_features.get('rsi14', 0.0):.8f}\n", style="white")
        sell_analysis_text.append(f"MACD Hist: {current_features.get('macd_hist', 0.0):.8f}\n", style="white")
        sell_analysis_text.append(f"Volume M5: {current_features.get('volume_m5', 0.0):.8f}\n", style="white")
        sell_analysis_text.append(f"Trend5m: {current_features.get('trend5m', 0.0):.8f}\n", style="white")
        sell_analysis_text.append(f"Buys/min: {current_features.get('buys_per_min', 0.0):.8f}\n", style="white")
        

        # Show sequence information
        if sell_sequence_rows and len(sell_sequence_rows) > 0:
            sell_analysis_text.append(f"\n🔄 SEQUENCE INFO:\n", style="bold yellow")
            sell_analysis_text.append(f"Latest seq row length: {len(sell_sequence_rows[-1])}\n", style="white")
            
            # Entry quality indicator - count identical sequences
            try:
                from collections import Counter
                sequence_tuples = [tuple(row) for row in sell_sequence_rows]
                sequence_counts = Counter(sequence_tuples)
                total_sequences = len(sell_sequence_rows)
                identical_sequences = sum(count - 1 for count in sequence_counts.values() if count > 1)
                
                sell_analysis_text.append(f"(entry quality indicator) {identical_sequences}/{total_sequences}\n", style="dim yellow")
            except Exception as e:
                sell_analysis_text.append(f"(entry quality indicator) error\n", style="dim red")
            
            if sell_elapsed_rows and len(sell_elapsed_rows) > 0:
                sell_analysis_text.append(f"Latest elapsed: {sell_elapsed_rows[-1]:.2f}s\n", style="white")
                sell_analysis_text.append(f"Oldest elapsed: {sell_elapsed_rows[0]:.2f}s\n", style="white")
        
        # Show peak tracking if available
        if highest_sell_prob_while_holding is not None:
            drop = (highest_sell_prob_while_holding - sell_prob) * 100
            sell_analysis_text.append(f"Buy Probability: {highest_sell_prob_while_holding:.1%}", style="bright_cyan")
            if drop > 0:
                sell_analysis_text.append(f" (now -{drop:.0f}pp)\n", style="yellow")
            else:
                sell_analysis_text.append(" (at buy level)\n", style="green")
        else:
            sell_analysis_text.append("\n")
        
        # Show threshold info
        threshold_color = "yellow" if sell_prob >= threshold else "green"
        sell_analysis_text.append(f"Current Threshold: ", style="dim")
        sell_analysis_text.append(f"{threshold:.0%}", style=threshold_color)
        if sell_prob >= threshold:
            sell_analysis_text.append(" ✗ EXCEEDED", style="bold red")
        else:
            remaining = threshold - sell_prob
            sell_analysis_text.append(f" (+{remaining:.1%} buffer)", style="green")
        sell_analysis_text.append("\n")
        
        sell_analysis_text.append("\n")
        
        # Sell criteria status
        sell_analysis_text.append("📋 SELL CRITERIA STATUS:\n", style="bold yellow")
        
        # 1. Model says sell now
        if sell_now:
            sell_analysis_text.append("✗ Model Signal: SELL NOW\n", style="bold red")
        else:
            sell_analysis_text.append("✓ Model Signal: HOLD\n", style="green")
        
        # 2. 20pp drop from buy
        if highest_sell_prob_while_holding is not None:
            drop_from_buy = (highest_sell_prob_while_holding - sell_prob) * 100
            if drop_from_buy >= 20:
                sell_analysis_text.append("✗ 20pp Drop: SELL TRIGGER\n", style="bold red")
            elif drop_from_buy >= 5:
                remaining_drop = 20 - drop_from_buy
                sell_analysis_text.append(f"⚠️ Near 20pp Drop: {drop_from_buy:.0f}pp (-{remaining_drop:.0f}pp to trigger)\n", style="yellow")
            else:
                sell_analysis_text.append(f"✓ Drop Check: {drop_from_buy:.0f}pp from buy\n", style="green")
        else:
            sell_analysis_text.append("─ Drop Check: No buy data\n", style="dim")
            
    elif current_sell_prediction and not is_holding:
        # Show sell analysis for non-holding state with detailed metrics
        sell_prob = current_sell_prediction.get("sell_probability", 0.0)
        roi_pred = current_sell_prediction.get("roi_prediction", 0.0)
        threshold = current_sell_prediction.get("threshold_used", 0.5)
        model_type = current_sell_prediction.get("model_type", "sequence")
        prob_color = "green" if sell_prob > 0.7 else "yellow" if sell_prob > 0.5 else "red"
        
        sell_analysis_text.append("🎯 ENTRY ANALYSIS\n", style="bold cyan")
        sell_analysis_text.append("Sell Model Check: ", style="white")
        sell_analysis_text.append(f"{sell_prob:.6f} ({sell_prob:.2%})", style=f"bold {prob_color}")
        sell_analysis_text.append("\n", style="white")
        sell_analysis_text.append(f"ROI Prediction: {roi_pred:+.6f}%\n", style="white")
        sell_analysis_text.append(f"Threshold: {threshold:.6f}\n", style="white")
        sell_analysis_text.append(f"Model Type: {model_type}\n", style="white")
        sell_analysis_text.append(f"Rolling Window: {len(sell_sequence_rows) if sell_sequence_rows else 0}/256 sequences\n", style="white")
        sell_analysis_text.append(f"Elapsed Steps: {len(sell_elapsed_rows) if sell_elapsed_rows else 0} points\n", style="white")
        
        sell_analysis_text.append("(Entry quality indicator)\n", style="dim")
    else:
        sell_analysis_text.append("🎯 SELL ANALYSIS\n", style="bold cyan")
        sell_analysis_text.append("No sell prediction available", style="dim")
    
    sell_panel = Panel(sell_analysis_text, title="🎯 Sell Model Intelligence", border_style="yellow")
    layout["sell_analysis"].update(sell_panel)

    # Create dedicated Feature Analysis Panel
    feature_analysis_text = Text()
    
    # Count non-zero features and create detailed breakdown
    expected_features = NUM_COLS if NUM_COLS else []
    current_nonzero = 0
    current_nonzero_names = []
    missing_features = []
    
    for feature in expected_features:
        value = current_features.get(feature, 0.0)
        if isinstance(value, (int, float)) and abs(value) > 0.0000001:  # Non-zero with precision tolerance
            current_nonzero += 1
            current_nonzero_names.append(f"{feature}: {value:.12f}")
        else:
            missing_features.append(feature)
    
    feature_analysis_text.append("🔍 FEATURE STATUS\n", style="bold cyan")
    feature_analysis_text.append(f"Non-zero: {current_nonzero}/{len(expected_features)} ({current_nonzero/len(expected_features)*100:.1f}%)\n\n", style="white")
    
    if current_nonzero_names:
        feature_analysis_text.append("✅ NON-ZERO FEATURES:\n", style="bold green")
        for feature_line in current_nonzero_names:
            feature_analysis_text.append(f"{feature_line}\n", style="white")
    
    if missing_features:
        feature_analysis_text.append(f"\n❌ ZERO/MISSING ({len(missing_features)}):\n", style="bold red")
        for feature in missing_features:
            value = current_features.get(feature, 0.0)
            feature_analysis_text.append(f"{feature}: {value:.12f}\n", style="dim")
    
    feature_panel = Panel(feature_analysis_text, title="📊 Feature Analysis", border_style="blue")
    layout["feature_analysis"].update(feature_panel)

    # Trading Status Panel
    status_text = Text()
    if is_holding and buy_price is not None and current_price_for_roi is not None:
        status_text.append("Status: ", style="white")
        status_text.append("HOLDING\n", style="bold green")
        status_text.append_text(Text.from_markup(f"Buy Price: [yellow]{buy_price:.6f}[/yellow] ({buy_timestamp.strftime('%H:%M:%S') if buy_timestamp else 'N/A'})\n"))
        if buy_confidence is not None:
            status_text.append_text(Text.from_markup(f"Buy Confidence: [yellow]{buy_confidence:.1%}[/yellow]\n"))
        status_text.append_text(Text.from_markup(f"Current Price: [cyan]{current_price_for_roi:.6f}[/cyan]\n"))
        
        # Show highest price reached and stop loss info
        if highest_price_while_holding is not None:
            status_text.append_text(Text.from_markup(f"Highest Price: [bright_green]{highest_price_while_holding:.6f}[/bright_green]\n"))
            if stop_loss_enabled and stop_loss_percentage > 0:
                stop_loss_price = highest_price_while_holding * (1 - stop_loss_percentage / 100)
                status_text.append_text(Text.from_markup(f"Stop Loss: [red]{stop_loss_price:.6f}[/red] (-{stop_loss_percentage}%)\n"))
        
        unrealized_pnl = ((current_price_for_roi - buy_price) / buy_price) * 100
        pnl_color = "green" if unrealized_pnl >= 0 else "red"
        status_text.append_text(Text.from_markup(f"Real-time ROI: [{pnl_color}]{unrealized_pnl:+.2f}%[/{pnl_color}]"))
        
        # Show N/A grace period warning if active
        if na_grace_remaining is not None and na_grace_remaining > 0:
            status_text.append_text(Text.from_markup(f"\n⏳ [yellow]N/A Grace Period: {na_grace_remaining:.0f}s remaining[/yellow]"))
    else:
        status_text.append("Status: ", style="white")
        status_text.append("NOT HOLDING", style="bold red")
        if stop_loss_enabled:
            status_text.append_text(Text.from_markup(f"\nStop Loss: [yellow]{stop_loss_percentage}%[/yellow] (Adaptive)"))
    
    # Show pending sell info
    if pending_sell is not None:
        status_text.append_text(Text.from_markup(f"\n\n⏳ [yellow]PENDING SELL[/yellow]\n"))
        status_text.append_text(Text.from_markup(f"Tokens: [cyan]{pending_sell['token_amount']}[/cyan]\n"))
        status_text.append_text(Text.from_markup(f"Reason: [dim]{pending_sell['original_reason'][:30]}...[/dim]"))
    elif sell_initiated_but_not_confirmed:
        status_text.append_text(Text.from_markup(f"\n\n🔄 [yellow]Pipeline Mode: Sell pending, new buys allowed[/yellow]"))
    
    layout["trading_status"].update(Panel(status_text, title="📈 Trading Position", border_style="green"))

    # Session Summary and Trade Log side by side
    summary_text = Text()
    roi_color = 'green' if cumulative_session_roi >= 0 else 'red'
    summary_text.append_text(Text.from_markup(f"Session ROI: [bold {roi_color}]{cumulative_session_roi:.2f}%[/bold {roi_color}]\n"))
    
    # Add some session stats
    total_trades = len([t for t in session_trades if t.get("type") == "SELL"])
    winning_trades = len([t for t in session_trades if t.get("type") == "SELL" and t.get("roi_percent", 0) > 0])
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    
    summary_text.append_text(Text.from_markup(f"Trades: {total_trades} | Win Rate: {win_rate:.0f}%\n"))
    
    # Add info about persistent log and session data
    log_stats = get_trade_statistics()
    if log_stats['total_trades'] > 0:
        summary_text.append_text(Text.from_markup(f"[dim]Log: {log_stats['total_trades']} trades • Session: {len(session_trades)}/20[/dim]\n"))
    elif len(session_trades) >= 2:
        summary_text.append_text(Text.from_markup(f"[dim](Storing trades to persistent log)[/dim]\n"))
    
    if session_trades:
        last_trade = session_trades[-1]
        trade_type = last_trade.get("type", "N/A").upper()
        trade_roi = last_trade.get("roi_percent", 0.0)
        trade_color = "green" if trade_roi >=0 else "red" if trade_type == "SELL" else "white"
        if trade_type == "BUY":
            last_trade_str = f"Last: BUY @ {last_trade.get('price',0):.6f}"
        else:
            last_trade_str = f"Last: [{trade_color}]{trade_roi:.2f}%[/{trade_color}] @ {last_trade.get('price',0):.6f}"
        summary_text.append_text(Text.from_markup(last_trade_str))
    else:
        summary_text.append("No trades yet", style="dim")
    
    session_panel = Panel(summary_text, title="💰 Session Performance", border_style="blue")

    # Trade log
    if session_trades:
        trade_log_table = Table(show_header=True, header_style="bold magenta", show_lines=False)
        trade_log_table.add_column("Time", style="dim", width=8)
        trade_log_table.add_column("Action", width=5)
        trade_log_table.add_column("Price", style="yellow", width=10)
        trade_log_table.add_column("Result", style="green", width=8)
        trade_log_table.add_column("Sell%", style="cyan", width=6)
        trade_log_table.add_column("Exec", style="magenta", width=5)  # Execution time
        
        # Show last 8 trades (but we store 20 for analytics)
        for trade in reversed(session_trades[-8:]):
            ts = trade.get('timestamp')
            time_str = ts.strftime('%H:%M:%S') if isinstance(ts, datetime) else str(ts)
            trade_type = trade.get('type', 'N/A')
            price_str = f"{trade.get('price', 0.0):.6f}"
            
            sell_conf = trade.get('sell_confidence')
            sell_conf_str = f"{sell_conf:.0f}%" if sell_conf is not None else "─"
            
            # Execution time (for real trades only)
            exec_time = trade.get('execution_time')
            if exec_time is not None and trade.get('real', False):
                exec_time_str = f"{exec_time:.1f}s"
            else:
                exec_time_str = "─"
            
            if trade_type == "SELL":
                roi = trade.get('roi_percent', 0.0)
                dex_roi = trade.get('dex_roi_percent')
                is_real = trade.get('real', False)
                
                # For real trades, show both ROI values; for paper trades, show single ROI
                if is_real and dex_roi is not None and abs(roi - dex_roi) > 0.1:
                    # Show both when they differ significantly
                    result_str = f"[{'green' if roi >= 0 else 'red'}]{roi:+.1f}%[/{'green' if roi >= 0 else 'red'}] ([dim]{dex_roi:+.1f}%[/dim])"
                else:
                    # Show single ROI (actual for real, DexScreener for paper)
                    result_str = f"[{'green' if roi >= 0 else 'red'}]{roi:+.1f}%[/{'green' if roi >= 0 else 'red'}]"
            elif trade_type == "BUY":
                conf = trade.get('confidence', 0.0)
                result_str = f"[cyan]{conf:.0%}[/cyan]"
            else:
                result_str = "─"
                
            trade_log_table.add_row(time_str, trade_type, price_str, Text.from_markup(result_str), sell_conf_str, exec_time_str)
        trade_log_panel = Panel(trade_log_table, title="📜 Recent Trades", border_style="magenta")
    else:
        trade_log_panel = Panel(Text("No trades yet in this session.", justify="center"), title="📜 Recent Trades", border_style="dim")
    
    # Combine session and log side by side
    session_log_layout = Layout(name="session_log")
    session_log_layout.split_row(
        Layout(renderable=session_panel, ratio=1),
        Layout(renderable=trade_log_panel, ratio=2)
    )
    
    layout["session_and_log"].update(session_log_layout)
    return layout

def generate_trading_analytics(session_trades: Optional[List[Dict[str, Any]]] = None, save_path: Optional[Path] = None) -> None:
    """Generate comprehensive analytics and graphs from trading data
    
    Now includes 16 charts with enhanced DexScreener vs Real price analysis:
    - Cumulative ROI comparison (real vs DexScreener)
    - Price difference analysis at execution times
    - Price slippage timeline showing trends
    - Real vs expected DexScreener price analysis (calculated from ROI differences)
    """
    # Use persistent log data if no session trades provided
    if session_trades is None:
        session_trades = load_trades_from_log()
    
    if len(session_trades) < 2:
        console.print("[yellow]⚠️ Not enough trades for analytics (need at least 2)[/yellow]")
        return
    
    # Separate buy and sell trades
    buy_trades = [t for t in session_trades if t.get("type") == "BUY"]
    sell_trades = [t for t in session_trades if t.get("type") == "SELL"]
    
    if not sell_trades:
        console.print("[yellow]⚠️ No completed trades (sells) to analyze[/yellow]")
        return
    
    # Create figure with subplots - expanded to 4x4 for new charts
    fig = plt.figure(figsize=(24, 32))
    fig.suptitle('Trading Session Analytics - Enhanced with Real vs DexScreener Analysis', fontsize=18, fontweight='bold')
    
    # 1. ROI Distribution (Actual vs DexScreener)
    ax1 = plt.subplot(4, 4, 1)
    actual_rois = [t.get('roi_percent', 0) for t in sell_trades]
    dex_rois = [t.get('dex_roi_percent', t.get('roi_percent', 0)) for t in sell_trades]
    
    x = np.arange(len(sell_trades))
    width = 0.35
    ax1.bar(x - width/2, actual_rois, width, label='Actual ROI', color='darkgreen', alpha=0.7)
    ax1.bar(x + width/2, dex_rois, width, label='DexScreener ROI', color='lightgreen', alpha=0.7)
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Trade #')
    ax1.set_ylabel('ROI %')
    ax1.set_title('ROI Comparison: Actual vs DexScreener')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Hold Time Analysis
    ax2 = plt.subplot(4, 4, 2)
    hold_times_profit = []
    hold_times_loss = []
    
    for i, sell in enumerate(sell_trades):
        # Find corresponding buy
        buy_time = None
        for j in range(i, -1, -1):
            if session_trades[j].get('type') == 'BUY':
                buy_time = session_trades[j].get('timestamp')
                break
        
        if buy_time and sell.get('timestamp'):
            hold_time = (sell['timestamp'] - buy_time).total_seconds() / 60  # in minutes
            if sell.get('roi_percent', 0) >= 0:
                hold_times_profit.append(hold_time)
            else:
                hold_times_loss.append(hold_time)
    
    if hold_times_profit or hold_times_loss:
        labels = []
        values = []
        if hold_times_profit:
            labels.append(f'Profit ({len(hold_times_profit)})')
            values.append(statistics.mean(hold_times_profit))
        if hold_times_loss:
            labels.append(f'Loss ({len(hold_times_loss)})')
            values.append(statistics.mean(hold_times_loss))
        
        bars = ax2.bar(labels, values, color=['green', 'red'][:len(labels)])
        ax2.set_ylabel('Average Hold Time (minutes)')
        ax2.set_title('Average Hold Time: Profit vs Loss')
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{val:.1f}m', ha='center', va='bottom')
    
    # 3. Slippage Analysis (DexScreener vs Actual ROI)
    ax3 = plt.subplot(4, 4, 3)
    slippages = []
    for trade in sell_trades:
        actual = trade.get('roi_percent', 0)
        dex = trade.get('dex_roi_percent', actual)
        slippage = actual - dex
        slippages.append(slippage)
    
    ax3.hist(slippages, bins=10, color='orange', alpha=0.7, edgecolor='black')
    ax3.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Slippage % (Actual - DexScreener)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Slippage Distribution')
    mean_slippage = statistics.mean(slippages) if slippages else 0
    ax3.text(0.95, 0.95, f'Mean: {mean_slippage:.2f}%', 
             transform=ax3.transAxes, ha='right', va='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 4. Win Rate Over Time
    ax4 = plt.subplot(4, 4, 4)
    cumulative_wins = []
    cumulative_total = []
    win_count = 0
    total_count = 0
    
    for trade in session_trades:
        if trade.get('type') == 'SELL':
            total_count += 1
            if trade.get('roi_percent', 0) > 0:
                win_count += 1
            win_rate = (win_count / total_count) * 100 if total_count > 0 else 0
            cumulative_wins.append(win_rate)
            cumulative_total.append(total_count)
    
    if cumulative_wins:
        ax4.plot(cumulative_total, cumulative_wins, marker='o', color='blue', linewidth=2)
        ax4.fill_between(cumulative_total, cumulative_wins, alpha=0.3, color='blue')
        ax4.set_xlabel('Number of Trades')
        ax4.set_ylabel('Win Rate %')
        ax4.set_title('Cumulative Win Rate')
        ax4.grid(True, alpha=0.3)
        ax4.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
        # Add final win rate text
        if cumulative_wins:
            ax4.text(0.95, 0.05, f'Final: {cumulative_wins[-1]:.1f}%', 
                     transform=ax4.transAxes, ha='right', va='bottom',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # 5. Execution Time Analysis (Real trades only)
    ax5 = plt.subplot(4, 4, 5)
    exec_times_buy = []
    exec_times_sell = []
    
    for trade in session_trades:
        if trade.get('real') and trade.get('execution_time') is not None:
            if trade.get('type') == 'BUY':
                exec_times_buy.append(trade['execution_time'])
            else:
                exec_times_sell.append(trade['execution_time'])
    
    if exec_times_buy or exec_times_sell:
        data_to_plot = []
        labels = []
        if exec_times_buy:
            data_to_plot.append(exec_times_buy)
            labels.append(f'Buy ({len(exec_times_buy)})')
        if exec_times_sell:
            data_to_plot.append(exec_times_sell)
            labels.append(f'Sell ({len(exec_times_sell)})')
        
        bp = ax5.boxplot(data_to_plot, labels=labels, patch_artist=True)
        colors = ['lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
            patch.set_facecolor(color)
        
        ax5.set_ylabel('Execution Time (seconds)')
        ax5.set_title('Transaction Execution Times')
        ax5.grid(True, alpha=0.3, axis='y')
    else:
        ax5.text(0.5, 0.5, 'No real trades executed', ha='center', va='center', 
                transform=ax5.transAxes, fontsize=12, color='gray')
    
    # 6. Profit/Loss Distribution
    ax6 = plt.subplot(4, 4, 6)
    profits = [t['roi_percent'] for t in sell_trades if t.get('roi_percent', 0) > 0]
    losses = [abs(t['roi_percent']) for t in sell_trades if t.get('roi_percent', 0) < 0]
    
    labels = [f'Profits ({len(profits)})', f'Losses ({len(losses)})']
    sizes = [len(profits), len(losses)]
    colors = ['green', 'red']
    
    if sum(sizes) > 0:
        wedges, texts, autotexts = ax6.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                           startangle=90, textprops={'fontsize': 10})
        ax6.set_title('Trade Outcome Distribution')
    
    # 7. ROI by Hour of Day
    ax7 = plt.subplot(4, 4, 7)
    roi_by_hour = defaultdict(list)
    
    for trade in sell_trades:
        if trade.get('timestamp'):
            hour = trade['timestamp'].hour
            roi_by_hour[hour].append(trade.get('roi_percent', 0))
    
    if roi_by_hour:
        hours = sorted(roi_by_hour.keys())
        avg_rois = [statistics.mean(roi_by_hour[h]) for h in hours]
        
        ax7.bar(hours, avg_rois, color=['green' if r >= 0 else 'red' for r in avg_rois])
        ax7.set_xlabel('Hour of Day')
        ax7.set_ylabel('Average ROI %')
        ax7.set_title('Average ROI by Hour')
        ax7.set_xticks(range(24))
        ax7.grid(True, alpha=0.3, axis='y')
    
    # 8. Cumulative ROI Over Time (Original - Actual ROI)
    ax8 = plt.subplot(4, 4, 8)
    cumulative_roi = 0
    cumulative_rois = []
    timestamps = []
    
    for trade in session_trades:
        if trade.get('type') == 'SELL':
            cumulative_roi += trade.get('roi_percent', 0)
            cumulative_rois.append(cumulative_roi)
            timestamps.append(trade.get('timestamp'))
    
    if cumulative_rois and timestamps:
        ax8.plot(timestamps, cumulative_rois, marker='o', color='purple', linewidth=2, label='Actual ROI')
        ax8.fill_between(timestamps, cumulative_rois, alpha=0.3, color='purple')
        ax8.set_xlabel('Time')
        ax8.set_ylabel('Cumulative ROI %')
        ax8.set_title('Cumulative ROI Over Time (Actual)')
        ax8.grid(True, alpha=0.3)
        ax8.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        plt.setp(ax8.xaxis.get_majorticklabels(), rotation=45)
        ax8.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax8.legend()
    
    # 9. Summary Statistics
    ax9 = plt.subplot(4, 4, 9)
    ax9.axis('off')
    
    # Calculate statistics
    total_trades = len(sell_trades)
    winning_trades = len([t for t in sell_trades if t.get('roi_percent', 0) > 0])
    losing_trades = total_trades - winning_trades
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    
    avg_win = statistics.mean([t['roi_percent'] for t in sell_trades if t.get('roi_percent', 0) > 0]) if winning_trades > 0 else 0
    avg_loss = statistics.mean([t['roi_percent'] for t in sell_trades if t.get('roi_percent', 0) < 0]) if losing_trades > 0 else 0
    
    total_roi = sum(t.get('roi_percent', 0) for t in sell_trades)
    
    # Real vs Paper trades
    real_trades = len([t for t in sell_trades if t.get('real', False)])
    paper_trades = total_trades - real_trades
    
    # Average slippage
    avg_slippage = mean_slippage
    
    # Create summary text
    summary_text = f"""Trading Session Summary
    
Total Trades: {total_trades}
Winning Trades: {winning_trades} ({win_rate:.1f}%)
Losing Trades: {losing_trades} ({100-win_rate:.1f}%)

Average Win: {avg_win:+.2f}%
Average Loss: {avg_loss:.2f}%
Total ROI: {total_roi:+.2f}%

Real Trades: {real_trades}
Paper Trades: {paper_trades}

Avg Slippage: {avg_slippage:.2f}%
"""
    
    ax9.text(0.1, 0.9, summary_text, transform=ax9.transAxes, 
             fontsize=11, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    # 10. Sell Reason Analysis
    ax10 = plt.subplot(4, 4, 10)
    sell_reasons = defaultdict(int)
    
    for trade in sell_trades:
        reason = trade.get('reason', 'Unknown')
        # Simplify reason for categorization
        if 'AI sell signal' in reason:
            sell_reasons['AI Signal'] += 1
        elif 'Stop loss' in reason:
            sell_reasons['Stop Loss'] += 1
        elif '20pp drop' in reason or '25pp drop' in reason:
            sell_reasons['Probability Drop'] += 1
        elif 'Prediction changed' in reason:
            sell_reasons['Prediction Change'] += 1
        elif 'confidence' in reason.lower():
            sell_reasons['Low Confidence'] += 1
        elif 'N/A' in reason or 'unavailable' in reason:
            sell_reasons['N/A Prediction'] += 1
        else:
            sell_reasons['Other'] += 1
    
    if sell_reasons:
        reasons = list(sell_reasons.keys())
        counts = list(sell_reasons.values())
        colors_map = {
            'AI Signal': 'blue',
            'Stop Loss': 'red',
            'Probability Drop': 'orange',
            'Prediction Change': 'yellow',
            'Low Confidence': 'pink',
            'N/A Prediction': 'gray',
            'Other': 'lightgray'
        }
        bar_colors = [colors_map.get(r, 'gray') for r in reasons]
        
        bars = ax10.bar(reasons, counts, color=bar_colors, alpha=0.7)
        ax10.set_xlabel('Sell Reason')
        ax10.set_ylabel('Count')
        ax10.set_title('Sell Trigger Distribution')
        plt.setp(ax10.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            ax10.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                     str(count), ha='center', va='bottom')
    
    # 11. Price vs Execution Time Correlation (Real trades only)
    ax11 = plt.subplot(4, 4, 11)
    real_prices = []
    real_exec_times = []
    real_rois = []
    
    for trade in session_trades:
        if trade.get('real') and trade.get('execution_time') is not None:
            real_prices.append(trade.get('price', 0))
            real_exec_times.append(trade['execution_time'])
            if trade.get('type') == 'SELL':
                real_rois.append(trade.get('roi_percent', 0))
    
    if real_exec_times and real_prices:
        scatter = ax11.scatter(real_exec_times, real_prices, 
                              c=['green' if t.get('type') == 'BUY' else 'red' 
                                for t in session_trades if t.get('real')],
                              alpha=0.6, s=100)
        ax11.set_xlabel('Execution Time (seconds)')
        ax11.set_ylabel('Price')
        ax11.set_title('Price vs Execution Time')
        ax11.grid(True, alpha=0.3)
        
        # Add trend line if enough data
        if len(real_exec_times) > 3:
            z = np.polyfit(real_exec_times, real_prices, 1)
            p = np.poly1d(z)
            ax11.plot(real_exec_times, p(real_exec_times), "b--", alpha=0.5)
    else:
        ax11.text(0.5, 0.5, 'No real trades with execution data', 
                 ha='center', va='center', transform=ax11.transAxes, 
                 fontsize=12, color='gray')
    
    # 12. Buy Signal Accuracy
    ax12 = plt.subplot(4, 4, 12)
    buy_confidences = []
    buy_outcomes = []
    
    # Match buys with their sell outcomes
    for i, trade in enumerate(session_trades):
        if trade.get('type') == 'BUY':
            buy_conf = trade.get('confidence', 0)
            # Find next sell
            for j in range(i+1, len(session_trades)):
                if session_trades[j].get('type') == 'SELL':
                    roi = session_trades[j].get('roi_percent', 0)
                    buy_confidences.append(buy_conf * 100)  # Convert to percentage
                    buy_outcomes.append(1 if roi > 0 else 0)
                    break
    
    if buy_confidences:
        # Group by confidence ranges
        conf_ranges = [(80, 85), (85, 90), (90, 95), (95, 100)]
        range_wins = []
        range_totals = []
        range_labels = []
        
        for low, high in conf_ranges:
            wins = sum(1 for conf, outcome in zip(buy_confidences, buy_outcomes) 
                      if low <= conf < high and outcome == 1)
            total = sum(1 for conf in buy_confidences if low <= conf < high)
            if total > 0:
                range_wins.append(wins)
                range_totals.append(total)
                range_labels.append(f'{low}-{high}%')
        
        if range_totals:
            win_rates = [(w/t)*100 for w, t in zip(range_wins, range_totals)]
            bars = ax12.bar(range_labels, win_rates, color='skyblue', alpha=0.7)
            
            # Add count labels
            for bar, total, wins in zip(bars, range_totals, range_wins):
                ax12.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                         f'{wins}/{total}', ha='center', va='bottom', fontsize=9)
            
            ax12.set_xlabel('Buy Confidence Range')
            ax12.set_ylabel('Win Rate %')
            ax12.set_title('Buy Signal Accuracy by Confidence')
            ax12.set_ylim(0, 100)
            ax12.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
            ax12.grid(True, alpha=0.3, axis='y')
    else:
        ax12.text(0.5, 0.5, 'No completed buy-sell pairs', 
                 ha='center', va='center', transform=ax12.transAxes, 
                 fontsize=12, color='gray')
    
    # 13. NEW: Real vs DexScreener ROI Over Time (Cumulative Comparison)
    ax13 = plt.subplot(4, 4, 13)
    
    # Calculate cumulative ROI for both actual and DexScreener
    cumulative_actual = 0
    cumulative_dex = 0
    cumulative_actuals = []
    cumulative_dexs = []
    timestamps_roi_compare = []
    
    for trade in session_trades:
        if trade.get('type') == 'SELL':
            cumulative_actual += trade.get('roi_percent', 0)
            cumulative_dex += trade.get('dex_roi_percent', trade.get('roi_percent', 0))
            cumulative_actuals.append(cumulative_actual)
            cumulative_dexs.append(cumulative_dex)
            timestamps_roi_compare.append(trade.get('timestamp'))
    
    if cumulative_actuals and timestamps_roi_compare:
        ax13.plot(timestamps_roi_compare, cumulative_actuals, marker='o', color='darkgreen', 
                 linewidth=2, label='Actual ROI', markersize=8)
        ax13.plot(timestamps_roi_compare, cumulative_dexs, marker='s', color='lightgreen', 
                 linewidth=2, label='DexScreener ROI', markersize=6, linestyle='--')
        
        # Fill between the lines to show difference
        ax13.fill_between(timestamps_roi_compare, cumulative_actuals, cumulative_dexs, 
                         where=(np.array(cumulative_actuals) >= np.array(cumulative_dexs)), 
                         color='green', alpha=0.2, label='Actual > DexScreener')
        ax13.fill_between(timestamps_roi_compare, cumulative_actuals, cumulative_dexs, 
                         where=(np.array(cumulative_actuals) < np.array(cumulative_dexs)), 
                         color='red', alpha=0.2, label='Actual < DexScreener')
        
        ax13.set_xlabel('Time')
        ax13.set_ylabel('Cumulative ROI %')
        ax13.set_title('Real vs DexScreener ROI Over Time')
        ax13.grid(True, alpha=0.3)
        ax13.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        plt.setp(ax13.xaxis.get_majorticklabels(), rotation=45)
        ax13.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax13.legend(loc='best')
        
        # Add final difference text
        final_diff = cumulative_actuals[-1] - cumulative_dexs[-1]
        ax13.text(0.95, 0.05, f'Final Diff: {final_diff:+.2f}%', 
                 transform=ax13.transAxes, ha='right', va='bottom',
                 bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
        # 14. NEW: Price Difference at Buy/Sell Times
    ax14 = plt.subplot(4, 4, 14)
    
    # Collect price differences for buys and sells
    buy_price_diffs_real = []
    sell_price_diffs_real = []
    buy_price_diffs_paper = []
    sell_price_diffs_paper = []
    
    for trade in session_trades:
        exec_price = trade.get('price', 0)
        dex_price = trade.get('dex_price', exec_price)
        
        if exec_price > 0 and dex_price > 0:
            # Calculate percentage difference: (actual - dex) / dex * 100
            price_diff = ((exec_price - dex_price) / dex_price) * 100
            
            if trade.get('real'):  # Real trades
                if trade.get('type') == 'BUY':
                    buy_price_diffs_real.append(price_diff)
                else:  # SELL
                    sell_price_diffs_real.append(price_diff)
            else:  # Paper trades
                if trade.get('type') == 'BUY':
                    buy_price_diffs_paper.append(price_diff)
                else:  # SELL
                    sell_price_diffs_paper.append(price_diff)
    
    # Create box plots for price differences
    data_to_plot = []
    labels = []
    colors = []
    
    # Add real trade data
    if buy_price_diffs_real:
        data_to_plot.append(buy_price_diffs_real)
        labels.append(f'Buy Real ({len(buy_price_diffs_real)})')
        colors.append('darkgreen')
    if sell_price_diffs_real:
        data_to_plot.append(sell_price_diffs_real)
        labels.append(f'Sell Real ({len(sell_price_diffs_real)})')
        colors.append('darkred')
    
    # Add paper trade data
    if buy_price_diffs_paper:
        data_to_plot.append(buy_price_diffs_paper)
        labels.append(f'Buy Paper ({len(buy_price_diffs_paper)})')
        colors.append('lightgreen')
    if sell_price_diffs_paper:
        data_to_plot.append(sell_price_diffs_paper)
        labels.append(f'Sell Paper ({len(sell_price_diffs_paper)})')
        colors.append('lightcoral')
    
    if data_to_plot:
        bp = ax14.boxplot(data_to_plot, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        # Add mean values
        for i, data in enumerate(data_to_plot):
            if data:  # Only if there's data
                mean_val = np.mean(data)
                ax14.scatter(i+1, mean_val, color='black', s=100, zorder=3, marker='D')
                ax14.text(i+1, mean_val, f'{mean_val:.2f}%', ha='center', va='bottom', fontsize=8)
        
        ax14.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax14.set_ylabel('Price Difference %')
        ax14.set_title('Execution Price vs DexScreener Price')
        ax14.grid(True, alpha=0.3, axis='y')
        plt.setp(ax14.xaxis.get_majorticklabels(), rotation=15, ha='right')
        
        # Add explanation
        ax14.text(0.5, 0.95, 'Shows price difference at execution time', 
                 transform=ax14.transAxes, ha='center', va='top', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    else:
        ax14.text(0.5, 0.5, 'No trades to analyze', 
                 ha='center', va='center', transform=ax14.transAxes, 
                 fontsize=12, color='gray')
    
    # 15. NEW: Price Slippage Scatter Plot
    ax15 = plt.subplot(4, 4, 15)
    
    # Create scatter plot showing price slippage for each trade
    trade_numbers = []
    price_slippages = []
    trade_types = []
    trade_colors = []
    trade_markers = []  # Different markers for real vs paper
    
    trade_num = 0
    for trade in session_trades:
        trade_num += 1
        
        # Calculate slippage based on ROI differences for SELL trades
        if trade.get('type') == 'SELL':
            # For sells, we can infer slippage from ROI difference
            actual_roi = trade.get('roi_percent', 0)
            dex_roi = trade.get('dex_roi_percent', actual_roi)
            
            if trade.get('real'):
                # Real trades may have slippage
                slippage = actual_roi - dex_roi
                trade_numbers.append(trade_num)
                price_slippages.append(slippage)
                trade_types.append('SELL')
                trade_markers.append('o')
                trade_colors.append('darkgreen' if actual_roi > 0 else 'darkred')
            else:
                # Paper trades have no slippage by design
                trade_numbers.append(trade_num)
                price_slippages.append(0.0)
                trade_types.append('SELL')
                trade_markers.append('^')
                trade_colors.append('lightgreen' if actual_roi > 0 else 'lightcoral')
        elif trade.get('type') == 'BUY':
            # For buys, we don't have slippage data in current structure
            # Show zero for all buys
            trade_numbers.append(trade_num)
            price_slippages.append(0.0)
            trade_types.append('BUY')
            trade_markers.append('o' if trade.get('real') else '^')
            trade_colors.append('darkgreen' if trade.get('real') else 'lightgreen')
    
    if trade_numbers:
        # Create scatter plot with different markers
        for i, (num, slip, color, marker) in enumerate(zip(trade_numbers, price_slippages, trade_colors, trade_markers)):
            ax15.scatter(num, slip, c=color, marker=marker, s=100, alpha=0.7, 
                        edgecolors='black', linewidth=1)
        
        # Add zero line
        ax15.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # Add trend line for all trades
        if len(trade_numbers) > 1:
            z = np.polyfit(trade_numbers, price_slippages, 1)
            p = np.poly1d(z)
            ax15.plot(trade_numbers, p(trade_numbers), "b--", alpha=0.5, label=f'Trend: {z[0]:.3f}')
        
        # Add labels for extreme slippages
        for i, (num, slip, typ) in enumerate(zip(trade_numbers, price_slippages, trade_types)):
            if abs(slip) > 0.5:  # Label if slippage > 0.5% ROI
                ax15.annotate(f'{typ[0]}{num}: {slip:+.2f}%', (num, slip), 
                            xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax15.set_xlabel('Trade Number')
        ax15.set_ylabel('ROI Slippage %')
        ax15.set_title('ROI Slippage Timeline (Actual - DexScreener)')
        ax15.grid(True, alpha=0.3)
        
        # Add legend with markers
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='darkgreen', markersize=8, label='Real Buy'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='lightgreen', markersize=8, label='Paper Buy'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='darkred', markersize=8, label='Real Loss'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='lightcoral', markersize=8, label='Paper Loss'),
        ]
        ax15.legend(handles=legend_elements, loc='upper right', fontsize=8)
        
        # Add average slippage text for real trades only
        real_slippages = [slip for slip, marker in zip(price_slippages, trade_markers) if marker == 'o']
        if real_slippages:
            avg_real_slip = np.mean(real_slippages)
            ax15.text(0.05, 0.95, f'Real Avg: {avg_real_slip:+.3f}%', 
                     transform=ax15.transAxes, ha='left', va='top',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        # Add overall average
        avg_slip = np.mean(price_slippages)
        ax15.text(0.05, 0.85, f'All Avg: {avg_slip:+.3f}%', 
                 transform=ax15.transAxes, ha='left', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    else:
        ax15.text(0.5, 0.5, 'No trades to analyze', 
                 ha='center', va='center', transform=ax15.transAxes, 
                 fontsize=12, color='gray')
    
    # 16. NEW: DexScreener vs Actual Price Over Time (Percentage Difference)
    ax16 = plt.subplot(4, 4, 16)
    
    # Collect price differences over time for all trades
    timestamps_price_diff = []
    price_differences = []
    trade_types_time = []
    trade_colors_time = []
    trade_markers_time = []
    trade_labels = []  # For annotations
    
    for trade in session_trades:
        if trade.get('timestamp'):
            is_real_trade = trade.get('real', False)
            trade_type = trade.get('type')
            
            if trade_type == 'SELL':
                # For sells, we can calculate price difference from ROI difference
                actual_roi = trade.get('roi_percent', 0)
                dex_roi = trade.get('dex_roi_percent', actual_roi)
                buy_price = trade.get('buy_price', 0)
                dex_sell_price = trade.get('price', 0)  # This is the DexScreener price at sell time
                
                if is_real_trade and buy_price > 0 and abs(actual_roi - dex_roi) > 0.01:
                    # Calculate what the actual execution price must have been based on actual ROI
                    # actual_roi = ((actual_price - buy_price) / buy_price) * 100
                    # So: actual_price = buy_price * (1 + actual_roi / 100)
                    actual_exec_price = buy_price * (1 + actual_roi / 100)
                    
                    # Debug: Log ROI differences for real trades
                    logger.debug(f"Real trade slippage - Actual ROI: {actual_roi:.2f}%, DexScreener ROI: {dex_roi:.2f}%, Diff: {actual_roi - dex_roi:.2f}%")
                    
                    # Price difference is: (actual execution - DexScreener) / DexScreener * 100
                    if dex_sell_price > 0:
                        price_diff = ((actual_exec_price - dex_sell_price) / dex_sell_price) * 100
                        logger.debug(f"Price difference: {price_diff:.2f}% (Exec: {actual_exec_price:.6f}, Dex: {dex_sell_price:.6f})")
                        
                        timestamps_price_diff.append(trade['timestamp'])
                        price_differences.append(price_diff)
                        trade_types_time.append(trade_type)
                        trade_markers_time.append('o')  # Real trade
                        
                        # Color based on whether we got better or worse price
                        if price_diff > 0:
                            trade_colors_time.append('darkgreen')  # Better than DexScreener
                        else:
                            trade_colors_time.append('darkred')  # Worse than DexScreener
                        
                        # Store label for significant differences
                        if abs(price_diff) > 0.5:
                            trade_labels.append((len(timestamps_price_diff) - 1, price_diff, 'SELL'))
                        else:
                            trade_labels.append(None)
                else:
                    # Paper trades or real trades with no slippage
                    timestamps_price_diff.append(trade['timestamp'])
                    price_differences.append(0.0)
                    trade_types_time.append(trade_type)
                    trade_markers_time.append('^' if not is_real_trade else 'o')
                    trade_colors_time.append('lightcoral' if not is_real_trade else 'gray')
                    trade_labels.append(None)
                    
            elif trade_type == 'BUY':
                # For buys, we currently don't have execution vs DexScreener data
                # Show as zero for now
                timestamps_price_diff.append(trade['timestamp'])
                price_differences.append(0.0)
                trade_types_time.append(trade_type)
                trade_markers_time.append('^' if not is_real_trade else 'o')
                trade_colors_time.append('lightgreen' if not is_real_trade else 'green')
                trade_labels.append(None)
    
    if timestamps_price_diff and price_differences:
        # Create scatter plot over time with different markers
        for i, (ts, diff, color, marker) in enumerate(zip(timestamps_price_diff, price_differences, trade_colors_time, trade_markers_time)):
            ax16.scatter(ts, diff, c=color, marker=marker, s=100, alpha=0.7, 
                        edgecolors='black', linewidth=1)
        
        # Add zero line (perfect DexScreener match)
        ax16.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Perfect Match')
        
        # Add trend line if enough data points
        if len(timestamps_price_diff) > 1:
            # Convert timestamps to numeric for regression
            time_numeric = [(ts - timestamps_price_diff[0]).total_seconds() / 3600 for ts in timestamps_price_diff]  # Hours since first trade
            if len(time_numeric) > 2:
                z = np.polyfit(time_numeric, price_differences, 1)
                p = np.poly1d(z)
                trend_line = [p(t) for t in time_numeric]
                ax16.plot(timestamps_price_diff, trend_line, "b--", alpha=0.5, 
                         label=f'Trend: {z[0]:.3f}%/hr')
        
        # Format x-axis
        ax16.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax16.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax16.xaxis.get_majorticklabels(), rotation=45)
        
        ax16.set_xlabel('Time')
        ax16.set_ylabel('Execution vs DexScreener Price %')
        ax16.set_title('Actual Execution vs DexScreener Price Over Time')
        ax16.grid(True, alpha=0.3)
        
        # Add a note about the calculation
        ax16.text(0.98, 0.02, 'Calculated from ROI differences', transform=ax16.transAxes, 
                 ha='right', va='bottom', fontsize=7, style='italic', color='gray')
        
        # Add legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='darkgreen', markersize=8, label='Real Sell (Better)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='darkred', markersize=8, label='Real Sell (Worse)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8, label='Real (No Slippage)'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='lightgreen', markersize=8, label='Paper Buy'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='lightcoral', markersize=8, label='Paper Sell'),
        ]
        ax16.legend(handles=legend_elements, loc='upper right', fontsize=7)
        
        # Add statistics box - only count real trades with actual slippage
        real_diffs_with_slippage = [diff for diff, marker, color in zip(price_differences, trade_markers_time, trade_colors_time) 
                                    if marker == 'o' and abs(diff) > 0.01]
        
        if real_diffs_with_slippage:
            avg_diff = np.mean(real_diffs_with_slippage)
            std_diff = np.std(real_diffs_with_slippage)
            max_diff = max(real_diffs_with_slippage)
            min_diff = min(real_diffs_with_slippage)
            
            # Count positive vs negative slippage
            positive_count = len([d for d in real_diffs_with_slippage if d > 0])
            negative_count = len([d for d in real_diffs_with_slippage if d < 0])
            
            stats_text = f'Real Trade Slippage:\nAvg: {avg_diff:+.2f}%\nStd: {std_diff:.2f}%\nRange: {min_diff:.2f}% to {max_diff:.2f}%\nBetter: {positive_count}, Worse: {negative_count}'
            ax16.text(0.02, 0.98, stats_text, transform=ax16.transAxes, 
                     ha='left', va='top', fontsize=8,
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        else:
            # Check if we have real trades but no slippage
            real_trades_count = len([m for m in trade_markers_time if m == 'o'])
            if real_trades_count > 0:
                ax16.text(0.02, 0.98, f'{real_trades_count} real trades\nNo execution slippage detected\n(Execution matches DexScreener)', 
                         transform=ax16.transAxes, ha='left', va='top', fontsize=8,
                         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
            else:
                ax16.text(0.02, 0.98, 'No real trades to analyze', transform=ax16.transAxes, 
                         ha='left', va='top', fontsize=8,
                         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
        
        # Highlight significant deviations using stored labels
        for i, label_data in enumerate(trade_labels):
            if label_data is not None:
                idx, diff, typ = label_data
                ts = timestamps_price_diff[idx]
                color = 'green' if diff > 0 else 'red'
                ax16.annotate(f'{diff:+.1f}%', (ts, diff), 
                            xytext=(10, 10 if diff > 0 else -10), textcoords='offset points', 
                            fontsize=7, alpha=0.8, color=color,
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor=color))
    else:
        ax16.text(0.5, 0.5, 'No meaningful price differences to analyze\n(Need real trades with execution slippage)\n\nNote: This chart shows the difference between\nactual execution price and DexScreener price\ncalculated from ROI differences', 
                 ha='center', va='center', transform=ax16.transAxes, 
                 fontsize=9, color='gray')
    
    plt.tight_layout()
    
    # Save or show
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        console.print(f"[green]✓[/green] Analytics saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()
    
    # Debug: Print any trades with ROI differences
    trades_with_slippage = []
    for trade in sell_trades:
        if trade.get('real', False):
            actual_roi = trade.get('roi_percent', 0)
            dex_roi = trade.get('dex_roi_percent', 0)
            if abs(actual_roi - dex_roi) > 0.01:
                trades_with_slippage.append({
                    'timestamp': trade.get('timestamp'),
                    'actual_roi': actual_roi,
                    'dex_roi': dex_roi,
                    'difference': actual_roi - dex_roi
                })
    
    if trades_with_slippage:
        console.print(f"\n[dim]Found {len(trades_with_slippage)} real trades with execution slippage:[/dim]")
        for t in trades_with_slippage[:3]:  # Show first 3
            console.print(f"[dim]  • {t['timestamp'].strftime('%H:%M:%S') if t['timestamp'] else 'N/A'}: Actual {t['actual_roi']:+.2f}% vs Dex {t['dex_roi']:+.2f}% = {t['difference']:+.2f}% slippage[/dim]")
    else:
        console.print(f"\n[dim]No real trades with execution slippage found in {len([t for t in sell_trades if t.get('real', False)])} real trades[/dim]")
    
    # Generate comprehensive text summary comparing paper vs real trading
    console.print("\n[bold cyan]═══ PAPER VS REAL TRADING ANALYSIS ═══[/bold cyan]\n")
    
    # Separate paper and real trades
    paper_sells_all = [t for t in sell_trades if not t.get('real', False)]
    real_sells_all = [t for t in sell_trades if t.get('real', False)]
    
    # Filter to only trades with both actual and DexScreener ROI data
    paper_sells = [t for t in paper_sells_all if 'roi_percent' in t and 'dex_roi_percent' in t]
    real_sells = [t for t in real_sells_all if 'roi_percent' in t and 'dex_roi_percent' in t]
    
    # Track filtered trades
    paper_filtered = len(paper_sells_all) - len(paper_sells)
    real_filtered = len(real_sells_all) - len(real_sells)
    
    if paper_filtered > 0 or real_filtered > 0:
        console.print(f"[dim]Note: Filtered out {paper_filtered} paper and {real_filtered} real trades without complete price pair data[/dim]")
        console.print(f"[dim]Only analyzing trades with both actual and DexScreener price information[/dim]\n")
    
    if paper_sells and real_sells:
        # For real trades, use actual vs DexScreener comparison
        # For paper trades, both should be the same (using DexScreener prices)
        
        # Calculate performance metrics using DexScreener ROI for fair comparison
        paper_dex_roi_total = sum(t.get('dex_roi_percent', 0) for t in paper_sells)
        real_dex_roi_total = sum(t.get('dex_roi_percent', 0) for t in real_sells)
        paper_dex_roi_avg = paper_dex_roi_total / len(paper_sells) if paper_sells else 0
        real_dex_roi_avg = real_dex_roi_total / len(real_sells) if real_sells else 0
        
        # Also track actual ROI for real trades
        real_actual_roi_total = sum(t.get('roi_percent', 0) for t in real_sells)
        real_actual_roi_avg = real_actual_roi_total / len(real_sells) if real_sells else 0
        
        # Win rates based on DexScreener ROI
        paper_wins = len([t for t in paper_sells if t.get('dex_roi_percent', 0) > 0])
        real_wins_dex = len([t for t in real_sells if t.get('dex_roi_percent', 0) > 0])
        real_wins_actual = len([t for t in real_sells if t.get('roi_percent', 0) > 0])
        
        paper_win_rate = (paper_wins / len(paper_sells) * 100) if paper_sells else 0
        real_win_rate_dex = (real_wins_dex / len(real_sells) * 100) if real_sells else 0
        real_win_rate_actual = (real_wins_actual / len(real_sells) * 100) if real_sells else 0
        
        # Average wins and losses (DexScreener-based for fair comparison)
        paper_win_trades = [t['dex_roi_percent'] for t in paper_sells if t.get('dex_roi_percent', 0) > 0]
        paper_loss_trades = [t['dex_roi_percent'] for t in paper_sells if t.get('dex_roi_percent', 0) < 0]
        real_win_trades_dex = [t['dex_roi_percent'] for t in real_sells if t.get('dex_roi_percent', 0) > 0]
        real_loss_trades_dex = [t['dex_roi_percent'] for t in real_sells if t.get('dex_roi_percent', 0) < 0]
        
        paper_avg_win = statistics.mean(paper_win_trades) if paper_win_trades else 0
        paper_avg_loss = statistics.mean(paper_loss_trades) if paper_loss_trades else 0
        real_avg_win_dex = statistics.mean(real_win_trades_dex) if real_win_trades_dex else 0
        real_avg_loss_dex = statistics.mean(real_loss_trades_dex) if real_loss_trades_dex else 0
        
        # Slippage analysis - only for trades with both values
        real_slippages = []
        trades_with_slippage = 0
        for trade in real_sells:
            actual_roi = trade.get('roi_percent', 0)
            dex_roi = trade.get('dex_roi_percent', 0)
            # Only count if there's a meaningful difference
            if abs(actual_roi - dex_roi) > 0.01:  # More than 0.01% difference
                slippage = actual_roi - dex_roi
                real_slippages.append(slippage)
                trades_with_slippage += 1
        
        avg_real_slippage = statistics.mean(real_slippages) if real_slippages else 0
        
        # Print comparison table - using DexScreener prices for apples-to-apples comparison
        table = Table(title="Paper vs Real Trading Performance (DexScreener Price Comparison)", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", width=25)
        table.add_column("Paper Trading", style="yellow", width=20)
        table.add_column("Real (at DexScreener)", style="green", width=20)
        table.add_column("Real (Actual Execution)", style="blue", width=20)
        
        # Add rows
        table.add_row("Valid Trades Analyzed", str(len(paper_sells)), str(len(real_sells)), str(len(real_sells)))
        table.add_row("Total ROI", f"{paper_dex_roi_total:+.2f}%", f"{real_dex_roi_total:+.2f}%", f"{real_actual_roi_total:+.2f}%")
        table.add_row("Average ROI", f"{paper_dex_roi_avg:+.2f}%", f"{real_dex_roi_avg:+.2f}%", f"{real_actual_roi_avg:+.2f}%")
        table.add_row("Win Rate", f"{paper_win_rate:.1f}%", f"{real_win_rate_dex:.1f}%", f"{real_win_rate_actual:.1f}%")
        table.add_row("Winning Trades", f"{paper_wins}/{len(paper_sells)}", f"{real_wins_dex}/{len(real_sells)}", f"{real_wins_actual}/{len(real_sells)}")
        table.add_row("Average Win", f"{paper_avg_win:+.2f}%", f"{real_avg_win_dex:+.2f}%", "-")
        table.add_row("Average Loss", f"{paper_avg_loss:.2f}%", f"{real_avg_loss_dex:.2f}%", "-")
        
        console.print(table)
        
        # Show slippage summary
        if trades_with_slippage > 0:
            console.print(f"\n[bold]Execution Slippage Analysis:[/bold]")
            console.print(f"Trades with slippage: {trades_with_slippage}/{len(real_sells)} ({trades_with_slippage/len(real_sells)*100:.1f}%)")
            console.print(f"Average slippage: {avg_real_slippage:+.2f}% (actual - DexScreener)")
            
            # Breakdown positive vs negative slippage
            positive_slippage = [s for s in real_slippages if s > 0]
            negative_slippage = [s for s in real_slippages if s < 0]
            
            if positive_slippage:
                console.print(f"[green]Positive slippage:[/green] {len(positive_slippage)} trades, avg {statistics.mean(positive_slippage):+.2f}%")
            if negative_slippage:
                console.print(f"[red]Negative slippage:[/red] {len(negative_slippage)} trades, avg {statistics.mean(negative_slippage):.2f}%")
        
        # Key insights
        console.print("\n[bold]Key Insights:[/bold]")
        
        # 1. Strategy performance comparison (using DexScreener prices)
        if real_dex_roi_avg > paper_dex_roi_avg:
            console.print(f"[green]✓[/green] Real trading strategy outperformed paper by {real_dex_roi_avg - paper_dex_roi_avg:.2f}% (at DexScreener prices)")
        elif paper_dex_roi_avg > real_dex_roi_avg:
            console.print(f"[yellow]⚠[/yellow] Paper trading strategy outperformed real by {paper_dex_roi_avg - real_dex_roi_avg:.2f}% (at DexScreener prices)")
        else:
            console.print(f"[dim]•[/dim] Paper and real strategies performed similarly at DexScreener prices")
        
        # 2. Execution impact
        execution_impact = real_actual_roi_avg - real_dex_roi_avg
        if execution_impact < -0.1:
            console.print(f"[red]✗[/red] Execution reduced returns by {-execution_impact:.2f}% on average")
        elif execution_impact > 0.1:
            console.print(f"[green]✓[/green] Execution improved returns by {execution_impact:.2f}% on average")
        else:
            console.print(f"[dim]•[/dim] Minimal execution impact ({execution_impact:+.2f}%)")
        
        # 3. Win rate comparison
        win_rate_diff_actual = real_win_rate_actual - paper_win_rate
        if abs(win_rate_diff_actual) > 5:
            if win_rate_diff_actual > 0:
                console.print(f"[green]✓[/green] Real trading achieved {win_rate_diff_actual:.1f}% higher win rate after execution")
            else:
                console.print(f"[red]✗[/red] Paper trading had {-win_rate_diff_actual:.1f}% higher win rate")
        else:
            console.print(f"[dim]•[/dim] Win rates are similar (within 5%)")
        
        # 4. Risk profile comparison (at DexScreener prices)
        if abs(real_avg_loss_dex - paper_avg_loss) > 0.1:
            if real_avg_loss_dex < paper_avg_loss:
                console.print(f"[green]✓[/green] Real strategy has smaller average losses at DexScreener prices ({real_avg_loss_dex:.2f}% vs {paper_avg_loss:.2f}%)")
            else:
                console.print(f"[yellow]⚠[/yellow] Real strategy has larger average losses at DexScreener prices ({real_avg_loss_dex:.2f}% vs {paper_avg_loss:.2f}%)")
        else:
            console.print(f"[dim]•[/dim] Similar risk profiles between paper and real strategies")
        
        # 5. Execution analysis for real trades
        if real_sells:
            console.print("\n[bold]Real Trade Execution Analysis:[/bold]")
            
            # Execution times
            real_exec_times = [t.get('execution_time', 0) for t in real_sells if t.get('execution_time')]
            if real_exec_times:
                avg_exec_time = statistics.mean(real_exec_times)
                console.print(f"[dim]•[/dim] Average execution time: {avg_exec_time:.1f} seconds")
                
                fast_trades = len([t for t in real_exec_times if t < 2])
                slow_trades = len([t for t in real_exec_times if t > 5])
                console.print(f"[dim]•[/dim] Fast trades (<2s): {fast_trades}, Slow trades (>5s): {slow_trades}")
            
            # Price impact correlation
            if len(real_slippages) > 3:
                # Check if slippage correlates with ROI
                real_rois = [t.get('roi_percent', 0) for t in real_sells]
                try:
                    correlation = np.corrcoef(real_slippages, real_rois)[0, 1]
                    if abs(correlation) > 0.3:
                        if correlation > 0:
                            console.print(f"[green]✓[/green] Positive correlation ({correlation:.2f}) between slippage and ROI")
                        else:
                            console.print(f"[red]✗[/red] Negative correlation ({correlation:.2f}) between slippage and ROI")
                    else:
                        console.print(f"[dim]•[/dim] Weak correlation ({correlation:.2f}) between slippage and ROI")
                except:
                    pass
        
        # 6. Recommendations
        console.print("\n[bold]Recommendations:[/bold]")
        
        if avg_real_slippage < -0.5:
            console.print("[yellow]⚠[/yellow]  Consider using limit orders or adjusting slippage tolerance")
        
        if real_win_rate_actual < paper_win_rate - 10:
            console.print("[yellow]⚠[/yellow]  Real execution may be impacting entry/exit timing")
        
        if paper_dex_roi_avg > real_actual_roi_avg + 1:
            console.print("[yellow]⚠[/yellow]  Paper performance significantly better - review execution strategy")
        elif real_actual_roi_avg > paper_dex_roi_avg + 1:
            console.print("[green]✓[/green] Real trading outperforming paper trading - execution adding value")
        
    elif paper_sells:
        console.print("[yellow]No real trades to compare. Only paper trading data available.[/yellow]")
        paper_dex_roi_total = sum(t.get('dex_roi_percent', 0) for t in paper_sells)
        paper_dex_roi_avg = paper_dex_roi_total / len(paper_sells)
        console.print(f"Paper trading performance: {len(paper_sells)} valid trades, {paper_dex_roi_avg:+.2f}% avg ROI")
        if paper_filtered > 0:
            console.print(f"[dim]({paper_filtered} trades excluded due to missing price data)[/dim]")
    elif real_sells:
        console.print("[yellow]No paper trades to compare. Only real trading data available.[/yellow]")
        real_actual_roi_total = sum(t.get('roi_percent', 0) for t in real_sells)
        real_dex_roi_total = sum(t.get('dex_roi_percent', 0) for t in real_sells)
        real_actual_roi_avg = real_actual_roi_total / len(real_sells)
        real_dex_roi_avg = real_dex_roi_total / len(real_sells)
        
        console.print(f"Real trading performance: {len(real_sells)} valid trades")
        console.print(f"  DexScreener ROI: {real_dex_roi_avg:+.2f}% avg")
        console.print(f"  Actual ROI: {real_actual_roi_avg:+.2f}% avg")
        console.print(f"  Execution impact: {real_actual_roi_avg - real_dex_roi_avg:+.2f}%")
        
        if real_filtered > 0:
            console.print(f"[dim]({real_filtered} trades excluded due to missing price data)[/dim]")
    else:
        console.print("[red]No completed trades with valid price pairs to analyze.[/red]")
        if paper_filtered > 0 or real_filtered > 0:
            console.print(f"[dim]{paper_filtered + real_filtered} total trades were filtered out due to missing DexScreener price data[/dim]")
    
    console.print("\n[dim]═══════════════════════════════════════[/dim]\n")

async def run_watch_mode(token_mint: str, model_key: str = "standard"):
    """
    Runs continuous monitoring and paper/real trading for a token using Rich Live.
    
    Features:
    - Real trading includes execution timing from decision to confirmation
    - Paper trading with delays fetches fresh prices at execution time for accurate ROI
    - Pipeline trading: New buys are allowed immediately when sell is initiated (don't wait for confirmation)
    - Failed sells are retried at the next sell signal (not rapid retries)
    - Tracks pending sells in the UI for transparency
    """
    initial_features, initial_token_symbol = await fetch_features_for_token(token_mint)
    display_name_init = f"{initial_token_symbol} ({token_mint[:8]})" if initial_token_symbol and initial_token_symbol != "N/A" else token_mint[:8]

    # Get trading mode selection
    console.print()
    console.print("[bold]Trading Mode Selection[/bold]")
    console.print()
    console.print("  [bold]1)[/bold] Paper Trading (simulated)")
    console.print("  [bold]2)[/bold] Real Trading (actual SOL)")
    console.print()
    
    while True:
        trading_mode = Prompt.ask("Select trading mode", choices=["1", "2"], default="1")
        if trading_mode in ["1", "2"]:
            break
    
    is_real_trading = trading_mode == "2"
    trading_mode_text = "REAL" if is_real_trading else "PAPER"
    
    # Initialize trading components if real trading
    trading_keypair: Optional[Keypair] = None
    solana_client: Optional[Client] = None
    buy_amount_sol: float = DEFAULT_BUY_AMOUNT_SOL
    paper_trade_delay: float = 0.0  # Delay for paper trades in seconds
    real_trade_delay: float = 0.0  # Delay for real trades in seconds
    # Note: When delay > 0, fresh prices are fetched at execution time for accurate ROI calculation
    
    if is_real_trading:
        console.print()
        console.print("[bold yellow]⚠️  REAL TRADING MODE ⚠️[/bold yellow]")
        console.print("[dim]You will be using actual SOL to trade. Ensure you understand the risks.[/dim]")
        console.print()
        
        # Load wallet
        trading_keypair = load_trading_keypair()
        if not trading_keypair:
            fail_step("No wallet keypair found in environment!")
            console.print("[dim]Please set either SECRET_KEY (base64) or PHANTOM_KEY_B58 (base58) in your .env file[/dim]")
            return
        
        # Initialize Solana client
        solana_client = Client(RPC_URL)
        wallet_address = str(trading_keypair.pubkey())
        
        # Check SOL balance
        try:
            balance_resp = solana_client.get_balance(trading_keypair.pubkey())
            sol_balance = balance_resp.value / 1_000_000_000
            console.print(f"[green]✓[/green] Wallet: [cyan]{wallet_address[:8]}...{wallet_address[-6:]}[/cyan]")
            console.print(f"[green]✓[/green] SOL Balance: [yellow]{sol_balance:.4f} SOL[/yellow]")
            
            if sol_balance < 0.01:
                fail_step("Insufficient SOL balance (need at least 0.01 SOL for fees)")
                return
        except Exception as e:
            fail_step(f"Failed to check wallet balance: {e}")
            return
        
        # Get buy amount
        console.print()
        while True:
            try:
                amount_input = Prompt.ask(
                    f"Enter buy amount in SOL (max: {sol_balance:.4f})",
                    default=str(DEFAULT_BUY_AMOUNT_SOL)
                )
                buy_amount_sol = float(amount_input)
                if 0.001 <= buy_amount_sol <= sol_balance:
                    break
                else:
                    console.print(f"[red]✗[/red] Amount must be between 0.001 and {sol_balance:.4f} SOL")
            except ValueError:
                console.print("[red]✗[/red] Please enter a valid number")
        
        # Get real trade delay configuration
        console.print()
        console.print("[bold]Real Trading Delay Configuration[/bold]")
        console.print("[dim]Add delay to simulate network conditions or test strategies[/dim]")
        console.print()
        while True:
            try:
                delay_input = Prompt.ask(
                    "Enter delay in seconds for each real buy/sell (0 for instant, max 30)",
                    default="0"
                ).strip()
                real_trade_delay = float(delay_input)
                if 0 <= real_trade_delay <= 30:
                    break
                else:
                    console.print("[red]✗[/red] Please enter a value between 0 and 30 seconds.")
            except ValueError:
                console.print("[red]✗[/red] Please enter a valid number.")
        
        if real_trade_delay > 0:
            console.print(f"[green]✓[/green] Real trades will have a {real_trade_delay}s delay")
        
        # Confirm real trading
        console.print()
        if not Confirm.ask(f"[bold red]Confirm REAL trading with {buy_amount_sol} SOL per trade?[/bold red]", default=False):
            console.print("[dim]Switching back to paper trading mode...[/dim]")
            is_real_trading = False
            trading_mode_text = "PAPER"
    
    # Configure paper trading delay if in paper mode
    if not is_real_trading:
        console.print()
        console.print("[bold]Paper Trading Configuration[/bold]")
        console.print()
        while True:
            try:
                delay_input = Prompt.ask(
                    "Enter delay in seconds for each buy/sell (0 for instant, max 30)",
                    default="0"
                ).strip()
                paper_trade_delay = float(delay_input)
                if 0 <= paper_trade_delay <= 30:
                    break
                else:
                    console.print("[red]✗[/red] Please enter a value between 0 and 30 seconds.")
            except ValueError:
                console.print("[red]✗[/red] Please enter a valid number.")
        
        if paper_trade_delay > 0:
            console.print(f"[green]✓[/green] Paper trades will have a {paper_trade_delay}s delay")

    # Get stop loss configuration from user
    console.print()
    console.print("[bold]Stop Loss Configuration[/bold]")
    console.print()
    while True:
        try:
            stop_loss_input = Prompt.ask(
                "Enter adaptive stop loss percentage (e.g., 5 for 5%, or 0 to disable)",
                default="5"
            ).strip()
            stop_loss_percentage = float(stop_loss_input)
            if 0 <= stop_loss_percentage <= 50:  # Reasonable range
                break
            else:
                console.print("[red]✗[/red] Please enter a value between 0 and 50.")
        except ValueError:
            console.print("[red]✗[/red] Please enter a valid number.")
    
    stop_loss_enabled = stop_loss_percentage > 0
    stop_loss_text = f"{stop_loss_percentage}%" if stop_loss_enabled else "Disabled"
    
    # Ask about sell model usage
    use_sell_model = Confirm.ask("Use AI sell model for exit timing?", default=True)
    
    console.print()
    console.print("[dim]─" * 60 + "[/dim]")
    console.print()
    console.print(f"[bold]Starting {trading_mode_text} Trading Watch Mode[/bold]")
    console.print(f"Token: [cyan]{display_name_init}[/cyan]")
    console.print(f"Mode: [{'red' if is_real_trading else 'green'}]{trading_mode_text}[/{'red' if is_real_trading else 'green'}]")
    if is_real_trading:
        console.print(f"Buy Amount: [yellow]{buy_amount_sol} SOL[/yellow]")
        real_delay_text = f"{real_trade_delay}s delay" if real_trade_delay > 0 else "instant"
        console.print(f"Trade Delay: [yellow]{real_delay_text}[/yellow]")
    else:
        delay_text = f"{paper_trade_delay}s delay" if paper_trade_delay > 0 else "instant"
        console.print(f"Paper Delay: [yellow]{delay_text}[/yellow]")
    console.print(f"Stop Loss: [yellow]{stop_loss_text}[/yellow]")
    console.print(f"Sell Model: [yellow]{'Enabled' if use_sell_model else 'Disabled'}[/yellow]")
    console.print()
    console.print("[dim]Press Ctrl+C to stop (analytics auto-generated on exit with 2+ trades)[/dim]")
    console.print("[dim]─" * 60 + "[/dim]")

    is_holding: bool = False
    buy_price: Optional[float] = None
    buy_dex_price: Optional[float] = None  # Track DexScreener price at buy time
    buy_confidence: Optional[float] = None
    buy_timestamp: Optional[datetime] = None
    buy_features: Optional[Dict[str, Any]] = None  # Store buy-time features
    highest_price_while_holding: Optional[float] = None  # Track highest price for stop loss
    buy_token_amount: Optional[int] = None  # Track actual tokens bought for accurate ROI
    current_price_for_roi: Optional[float] = initial_features.get("price")
    session_trades: List[Dict[str, Any]] = []
    cumulative_session_roi: float = 0.0
    prev_class: Optional[str] = None
    prev_conf: Optional[float] = None
    
    # Track pending sells for background retry
    pending_sell: Optional[Dict[str, Any]] = None  # {"token_amount": int, "buy_price": float, "reason": str}
    sell_initiated_but_not_confirmed: bool = False  # Track if we've initiated a sell
    
    # Track data for sell model
    price_history: List[float] = []
    rsi_history: List[float] = []
    macd_hist_history: List[float] = []
    
    # Track rolling 256-step sequence for new sell model (built from API snapshots)
    sell_sequence_rows: List[List[float]] = []
    sell_elapsed_rows: List[float] = []
    
    # Track highest sell probability during holding session
    highest_sell_prob_while_holding: Optional[float] = None
    buy_sell_threshold: Optional[float] = None
    
    # Track server restart attempts
    server_restart_attempts = 0
    max_server_restart_attempts = 3
    server_proc: Optional[subprocess.Popen] = None
    
    # Track N/A prediction grace period
    na_prediction_start_time: Optional[float] = None
    na_prediction_grace_period = 10.0  # 10 seconds grace period
    
    # Track failed buy attempts to prevent infinite loops
    last_failed_buy_time: Optional[float] = None
    buy_cooldown_seconds = 2.0  # Wait 30 seconds after a failed buy before trying again
    
    # Track buy features update for sell model (every 10 seconds)
    last_buy_features_update_time: float = time.time()
    buy_features_update_interval = 10.0  # Update buy_features every 10 seconds
    
    initial_layout = _build_watch_mode_layout(
        token_mint, initial_token_symbol, initial_features, None, None, None, None, None, # None for initial predictions
        is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
        session_trades, cumulative_session_roi, highest_price_while_holding, 
        stop_loss_percentage, stop_loss_enabled, model_key, "healthy", None,
        highest_sell_prob_while_holding, None, buy_sell_threshold,
        pending_sell, sell_initiated_but_not_confirmed,
        sell_sequence_rows, sell_elapsed_rows, buy_features
    )

    refresh_interval_seconds = 0.4  # 400ms API refresh for faster updates
    ui_refresh_rate = 2.5  # Increase UI refresh rate to match faster API updates
    server_down_warning_interval = 10  # Only warn about server down every 10 seconds
    last_server_warning_time = 0
    
    current_features: Dict[str, Any] = initial_features # Start with already fetched features
    previous_features: Optional[Dict[str, Any]] = None # No previous features for the very first actual display cycle
    current_prediction: Optional[Dict[str, Any]] = None 
    current_sell_prediction: Optional[Dict[str, Any]] = None
    previous_prediction: Optional[Dict[str, Any]] = None
    previous_sell_prediction: Optional[Dict[str, Any]] = None
    server_status = "healthy"  # Track server status for UI

    with Live(initial_layout, console=console, refresh_per_second=ui_refresh_rate, vertical_overflow="visible") as live:
        try:
            # Initial fetch and display
            current_prediction = await fetch_prediction(current_features)
            # Seed sell sequence with first snapshot (best effort)
            initial_snapshot = await fetch_sell_snapshot(token_mint)
            initial_row = build_sell_row_from_snapshot(initial_snapshot or current_features, fallback_features=current_features)
            if initial_row:
                sell_sequence_rows.append(initial_row)
                sell_elapsed_rows.append(float(initial_snapshot.get('seconds_elapsed', 5.0)) if isinstance(initial_snapshot, dict) else 5.0)
            current_sell_prediction = await fetch_sell_prediction(
                current_features, current_features, 5.0,
                [current_features.get("price", 0.0)],
                [current_features.get("rsi14", 50.0)],
                [current_features.get("macd_hist", 0.0)],
                feature_sequence=sell_sequence_rows if sell_sequence_rows else None,
                elapsed_sequence=sell_elapsed_rows if sell_elapsed_rows else None
            )
            current_price_for_roi = current_features.get("price")
            # Extract current sell probability from prediction
            current_sell_prob = current_sell_prediction.get("sell_probability") if current_sell_prediction else None
            
            live.update(_build_watch_mode_layout(
                token_mint, initial_token_symbol, current_features, current_prediction, current_sell_prediction,
                previous_features, previous_prediction, previous_sell_prediction,
                is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                session_trades, cumulative_session_roi, highest_price_while_holding,
                stop_loss_percentage, stop_loss_enabled, model_key, server_status, None,
                highest_sell_prob_while_holding, current_sell_prob, buy_sell_threshold,
                pending_sell, sell_initiated_but_not_confirmed,
                sell_sequence_rows, sell_elapsed_rows, buy_features
            ))

            while True:
                previous_features = current_features
                previous_prediction = current_prediction
                previous_sell_prediction = current_sell_prediction
                # allow either {"class_name": ...} or {"class": ...}, same for confidence
                if current_prediction:
                    prev_class = current_prediction.get("class_name") or current_prediction.get("class")
                    prev_conf = (
                        current_prediction.get("conf")
                        if current_prediction.get("conf") is not None
                        else current_prediction.get("confidence", 0.0)
                    )
                else:
                    prev_class = None
                    prev_conf = 0.0
                await asyncio.sleep(refresh_interval_seconds)
                current_features, _ = await fetch_features_for_token(token_mint)
                
                # Track price and indicator history (for backward compatibility)
                if current_features.get("price") is not None:
                    price_history.append(current_features["price"])
                    # Keep only last 75 data points (30 seconds of history at 400ms refresh)
                    if len(price_history) > 75:
                        price_history = price_history[-75:]
                
                if current_features.get("rsi14") is not None:
                    rsi_history.append(current_features["rsi14"])
                    if len(rsi_history) > 75:
                        rsi_history = rsi_history[-75:]
                
                if current_features.get("macd_hist") is not None:
                    macd_hist_history.append(current_features["macd_hist"])
                    if len(macd_hist_history) > 75:
                        macd_hist_history = macd_hist_history[-75:]
                
                # Update buy_features every 10 seconds for sell model (even when not holding)
                current_time = time.time()
                if (current_time - last_buy_features_update_time) >= buy_features_update_interval:
                    if not is_holding:  # Only update if we're not holding (will be reset on actual buy)
                        buy_features = dict(current_features)  # Update with current features
                        buy_timestamp = datetime.now()  # Set reference timestamp
                        logger.debug(f"Updated buy_features for sell model with current features (not holding)")
                    last_buy_features_update_time = current_time
                
                # Update rolling sell sequence from API snapshot (1 Hz), capped to 256 steps
                try:
                    snap = await fetch_sell_snapshot(token_mint)
                except Exception:
                    snap = None
                row = build_sell_row_from_snapshot(snap or current_features, fallback_features=current_features)
                if row:
                    sell_sequence_rows.append(row)
                    # seconds_elapsed from snapshot when available; otherwise derive from holding time or 5.0
                    if isinstance(snap, dict) and 'seconds_elapsed' in snap:
                        sell_elapsed_rows.append(float(snap['seconds_elapsed']))
                    elif is_holding and buy_timestamp is not None:
                        sell_elapsed_rows.append((datetime.now() - buy_timestamp).total_seconds())
                    else:
                        sell_elapsed_rows.append(5.0)
                    if len(sell_sequence_rows) > 256:
                        sell_sequence_rows = sell_sequence_rows[-256:]
                        sell_elapsed_rows = sell_elapsed_rows[-256:]
                
                # Check if server is healthy before making prediction request
                current_time = time.time()
                if not is_server_running():
                    if current_time - last_server_warning_time > server_down_warning_interval:
                        logger.warning("⚠️  Inference server appears to be down. Attempting to restart...")
                        last_server_warning_time = current_time
                        
                        # Try to restart the server
                        if server_restart_attempts < max_server_restart_attempts:
                            server_restart_attempts += 1
                            logger.info(f"🔄 Attempting server restart {server_restart_attempts}/{max_server_restart_attempts}...")
                            server_status = "restarting"
                            
                            # Update UI to show restarting status
                            current_sell_prob_temp = current_sell_prediction.get("sell_probability") if current_sell_prediction else None
                            live.update(_build_watch_mode_layout(
                                token_mint, initial_token_symbol, current_features, current_prediction, current_sell_prediction,
                                previous_features, previous_prediction, previous_sell_prediction,
                                is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                                session_trades, cumulative_session_roi, highest_price_while_holding,
                                stop_loss_percentage, stop_loss_enabled, model_key, server_status, None,
                                highest_sell_prob_while_holding, current_sell_prob_temp, buy_sell_threshold,
                                pending_sell, sell_initiated_but_not_confirmed,
                                sell_sequence_rows, sell_elapsed_rows, buy_features
                            ))
                            
                            # Kill any existing server process
                            kill_existing_server()
                            await asyncio.sleep(1)  # Give OS time to free the port
                            
                            # Start new server instance
                            server_proc = start_inference_server(model_key)
                            if server_proc and await wait_for_server(timeout=15, server_proc=server_proc):
                                logger.info("🔄 Server started, verifying both buy and sell models are ready...")
                                # Wait for both models to be ready before allowing trading
                                models_ready = await are_both_models_ready(current_features)
                                if models_ready:
                                    logger.info("✅ Both buy and sell models are ready! Server fully operational.")
                                    server_restart_attempts = 0  # Reset counter on successful restart
                                    server_status = "healthy"
                                    current_prediction = await fetch_prediction(current_features)
                                else:
                                    logger.warning("⚠️ Server started but models not fully ready yet. Delaying trading...")
                                    server_status = "initializing"  # New status to indicate models loading
                                    current_prediction = None
                                    current_sell_prediction = None
                            else:
                                logger.error(f"❌ Failed to restart server (attempt {server_restart_attempts}/{max_server_restart_attempts})")
                                server_status = "down"
                                current_prediction = None
                                current_sell_prediction = None
                                
                                # If max attempts reached and we're holding, just continue holding
                                if server_restart_attempts >= max_server_restart_attempts and is_holding and buy_price is not None:
                                    logger.error("⚠️  Max server restart attempts reached. Continuing to hold position until server recovers.")
                                    console.print(f"[yellow]HOLDING[/yellow]: Keeping position in {display_name_init} despite server issues. Current price: {current_price_for_roi:.6f}")
                                    # Do NOT sell - just continue holding
                        else:
                            logger.error("❌ Max server restart attempts exceeded. Predictions unavailable.")
                            current_prediction = None
                            current_sell_prediction = None
                    else:
                        current_prediction = None
                        current_sell_prediction = None
                else:
                    # Server is running, reset restart counter
                    if server_restart_attempts > 0:
                        server_restart_attempts = 0
                    
                    # Check if server is initializing (models still loading)
                    if server_status == "initializing":
                        models_ready = await are_both_models_ready(current_features)
                        if models_ready:
                            logger.info("✅ Models now fully ready! Trading enabled.")
                            server_status = "healthy"
                        else:
                            logger.debug("Models still initializing, trading disabled...")
                            current_prediction = None
                            current_sell_prediction = None
                    
                    if server_status == "healthy":
                        current_prediction = await fetch_prediction(current_features)
                    elif server_status != "healthy" and server_status != "initializing":
                        server_status = "healthy"
                        current_prediction = await fetch_prediction(current_features)
                    
                    # Get sell prediction for display (simulate current state)
                    if is_holding and buy_features:
                        seconds_elapsed = (datetime.now() - buy_timestamp).total_seconds()
                        # Log detailed sell model inputs for debugging
                        logger.debug(f"SELL MODEL INPUT DETAILS:")
                        logger.debug(f"  Elapsed seconds: {seconds_elapsed:.3f}")
                        logger.debug(f"  Price history length: {len(price_history)}")
                        logger.debug(f"  RSI history length: {len(rsi_history)}")
                        logger.debug(f"  MACD hist length: {len(macd_hist_history)}")
                        logger.debug(f"  Sequence rows: {len(sell_sequence_rows)}/256")
                        logger.debug(f"  Elapsed sequence: {len(sell_elapsed_rows)} points")
                        if buy_features:
                            logger.debug(f"  Buy price: {buy_features.get('price', 0.0):.12f}")
                            logger.debug(f"  Current price: {current_features.get('price', 0.0):.12f}")
                            price_delta = ((current_features.get('price', 0.0) - buy_features.get('price', 0.0)) / buy_features.get('price', 1.0) * 100)
                            logger.debug(f"  Price delta: {price_delta:+.8f}%")
                        
                        current_sell_prediction = await fetch_sell_prediction(
                            current_features, buy_features, seconds_elapsed,
                            price_history, rsi_history, macd_hist_history,
                            feature_sequence=sell_sequence_rows,
                            elapsed_sequence=sell_elapsed_rows
                        )
                    else:
                        # Log detailed sell model inputs for non-holding state
                        logger.debug(f"SELL MODEL INPUT (NOT HOLDING):")
                        logger.debug(f"  Using simulated buy features")
                        logger.debug(f"  Fixed elapsed: 5.0s")
                        logger.debug(f"  Price: {current_features.get('price', 0.0):.12f}")
                        logger.debug(f"  RSI14: {current_features.get('rsi14', 50.0):.8f}")
                        logger.debug(f"  MACD Hist: {current_features.get('macd_hist', 0.0):.8f}")
                        logger.debug(f"  Sequence rows: {len(sell_sequence_rows)}/256")
                        logger.debug(f"  Elapsed sequence: {len(sell_elapsed_rows)} points")
                        
                        # Use local rolling sequence when not holding as well
                        current_sell_prediction = await fetch_sell_prediction(
                            current_features, current_features, 5.0,
                            [current_features.get("price", 0.0)],
                            [current_features.get("rsi14", 50.0)],
                            [current_features.get("macd_hist", 0.0)],
                            feature_sequence=sell_sequence_rows,
                            elapsed_sequence=sell_elapsed_rows
                        )
                new_price = current_features.get("price")
                if new_price is not None:
                    current_price_for_roi = new_price

                if current_prediction and current_price_for_roi is not None:
                    # accept either key style the server might return
                    pred_class = current_prediction.get("class_name") or current_prediction.get("class")
                    pred_conf = (
                        current_prediction.get("conf")
                        if current_prediction.get("conf") is not None
                        else current_prediction.get("confidence", 0.0)
                    )
                    if not pred_class:
                        # unexpected payload, continue without trading
                        continue

                    # Debug: log prediction details (only occasionally to avoid spam)
                    import random
                    if random.random() < 0.1:  # Log ~10% of predictions for debugging
                        logger.debug(f"Prediction debug - class: '{pred_class}', conf: {pred_conf:.3f}, is_holding: {is_holding}")

                    # BUY: only when prediction says PROFIT with >80% confidence and we are not already in.
                    # Also check for cooldown after failed buys
                    can_attempt_buy = True
                    if last_failed_buy_time is not None:
                        time_since_failed_buy = time.time() - last_failed_buy_time
                        if time_since_failed_buy < buy_cooldown_seconds:
                            can_attempt_buy = False
                            # Log cooldown status occasionally
                            if int(time_since_failed_buy) % 10 == 0:
                                logger.info(f"Buy cooldown active: {buy_cooldown_seconds - time_since_failed_buy:.0f}s remaining")
                    
                    # Allow buying if not holding OR if we've initiated a sell (pipeline trading)
                    # CRITICAL: Only allow buying when server is fully healthy (not initializing)
                    if (not is_holding or sell_initiated_but_not_confirmed) and pred_class.lower() == "profit" and pred_conf > 0.8 and can_attempt_buy and server_status == "healthy":
                        # Check sell model before buying to avoid immediate sells
                        should_skip_buy = False
                        skip_reason = ""
                        
                        # FIRST CHECK: Is the sell model CURRENTLY saying to sell?
                        if use_sell_model and current_sell_prediction and server_status == "healthy":
                            current_sell_now = current_sell_prediction.get("sell_now", False)
                            current_sell_prob = current_sell_prediction.get("sell_probability", 0.0)
                            
                            if current_sell_now:
                                should_skip_buy = True
                                skip_reason = f"Sell model is currently signaling SELL (prob: {current_sell_prob:.1%})"
                                logger.warning(f"🚫 Blocking BUY: Sell model says SELL NOW with {current_sell_prob:.1%} confidence")
                        
                        # SECOND CHECK: Would the sell model immediately trigger after buying?
                        if not should_skip_buy and use_sell_model and server_status == "healthy":
                            # Simulate sell prediction as if we just bought
                            simulated_sell_prediction = await fetch_sell_prediction(
                                current_features, current_features, 5.0,
                                [current_features.get("price", 0.0)],
                                [current_features.get("rsi14", 50.0)],
                                [current_features.get("macd_hist", 0.0)]
                            )
                            
                            if simulated_sell_prediction:
                                sim_sell_prob = simulated_sell_prediction.get("sell_probability", 0.0)
                                sim_sell_now = simulated_sell_prediction.get("sell_now", False)
                                
                                # Skip buy only if sell model would immediately trigger
                                if sim_sell_now:
                                    should_skip_buy = True
                                    skip_reason = f"Sell model would immediately trigger after buy (prob: {sim_sell_prob:.1%})"
                        
                        if should_skip_buy:
                            logger.warning(f"🚫 Skipping BUY for {display_name_init}: {skip_reason}")
                            console.print(f"[yellow]SKIPPING BUY[/yellow]: {display_name_init} - {skip_reason}")
                        else:
                            # Proceed with buy - either real or paper
                            buy_executed = False
                            
                            if is_real_trading and trading_keypair and solana_client:
                                # Execute real buy - track timing from decision to confirmation
                                buy_decision_time = datetime.now()
                                console.print(f"[yellow]EXECUTING REAL BUY[/yellow]: {display_name_init} with {buy_amount_sol} SOL...")
                                
                                # Apply delay if configured
                                if real_trade_delay > 0:
                                    console.print(f"[dim]Waiting {real_trade_delay}s before execution...[/dim]")
                                    await asyncio.sleep(real_trade_delay)
                                    # Fetch fresh price after delay for accurate tracking
                                    delayed_features, _ = await fetch_features_for_token(token_mint)
                                    delayed_price = delayed_features.get("price")
                                    if delayed_price is not None:
                                        current_price_for_roi = delayed_price
                                        logger.info(f"Real buy executing after {real_trade_delay}s delay, current price: {delayed_price:.6f}")
                                
                                buy_result = await execute_real_buy(
                                    trading_keypair,
                                    solana_client,
                                    token_mint,
                                    buy_amount_sol
                                )
                                
                                if buy_result:
                                    buy_executed = True
                                    buy_token_amount = buy_result['out_amount']  # Store actual tokens received
                                    buy_confirmation_time = datetime.now()
                                    buy_duration = (buy_confirmation_time - buy_decision_time).total_seconds()
                                    console.print(f"[green]✅ REAL BUY EXECUTED[/green]: {display_name_init}")
                                    console.print(f"   Signature: [cyan]{buy_result['signature'][:8]}...[/cyan]")
                                    console.print(f"   Tokens received: [yellow]{buy_result['out_amount']}[/yellow]")
                                    console.print(f"   Price impact: [yellow]{buy_result['price_impact']:.2f}%[/yellow]")
                                    console.print(f"   Execution time: [cyan]{buy_duration:.2f}s[/cyan] (decision → confirmation)")
                                    console.print(f"   View: https://solscan.io/tx/{buy_result['signature']}")
                                else:
                                    console.print(f"[red]❌ REAL BUY FAILED[/red]: {display_name_init}")
                                    console.print("[dim]Transaction failed. Skipping this buy opportunity.[/dim]")
                                    last_failed_buy_time = time.time()  # Track failed buy time
                            else:
                                # Paper trading
                                if paper_trade_delay > 0:
                                    console.print(f"[yellow]PAPER BUY INITIATED[/yellow]: {display_name_init} - Processing for {paper_trade_delay}s...")
                                    await asyncio.sleep(paper_trade_delay)
                                    # Fetch fresh price at execution time for accurate ROI calculation
                                    execution_features, _ = await fetch_features_for_token(token_mint)
                                    execution_price = execution_features.get("price")
                                    if execution_price is not None:
                                        current_price_for_roi = execution_price
                                        logger.info(f"Paper buy executing at fresh price: {execution_price:.6f} (delay: {paper_trade_delay}s)")
                                else:
                                    # Instant execution - use current price
                                    logger.info(f"Paper buy executing instantly at current price: {current_price_for_roi:.6f}")
                                buy_executed = True
                                buy_token_amount = None  # Paper trading doesn't track token amounts
                            
                            if buy_executed:
                                is_holding = True
                                buy_price = current_price_for_roi  # This now reflects execution-time price
                                buy_dex_price = current_price_for_roi  # Store DexScreener price at buy time
                                buy_confidence = pred_conf
                                buy_timestamp = datetime.now()
                                buy_features = dict(current_features)  # Store buy-time features
                                highest_price_while_holding = current_price_for_roi  # Initialize highest price
                                # Reset history tracking for new position
                                price_history = [current_price_for_roi]
                                rsi_history = [current_features.get("rsi14", 50.0)]
                                macd_hist_history = [current_features.get("macd_hist", 0.0)]
                                # Reset sell sequence rolling window for new position
                                sell_sequence_rows = []
                                sell_elapsed_rows = []
                                # Seed with current API snapshot if available (seconds_elapsed near 0)
                                try:
                                    start_snap = await fetch_sell_snapshot(token_mint)
                                except Exception:
                                    start_snap = None
                                start_row = build_sell_row_from_snapshot(start_snap or current_features, fallback_features=current_features)
                                if start_row:
                                    sell_sequence_rows.append(start_row)
                                    if isinstance(start_snap, dict) and 'seconds_elapsed' in start_snap:
                                        sell_elapsed_rows.append(float(start_snap['seconds_elapsed']))
                                    else:
                                        sell_elapsed_rows.append(0.0)
                                # Initialize sell probability tracking with buy-time probability AND threshold
                                buy_sell_prob = simulated_sell_prediction.get("sell_probability", 0.0) if simulated_sell_prediction else None
                                buy_sell_threshold = simulated_sell_prediction.get("threshold_used", 0.5) if simulated_sell_prediction else 0.5
                                highest_sell_prob_while_holding = buy_sell_prob  # Start tracking from buy probability
                                trade_info = {
                                    "type": "BUY", 
                                    "price": buy_price, 
                                    "dex_price": buy_dex_price,  # Store DexScreener price
                                    "confidence": buy_confidence,
                                    "sell_confidence": buy_sell_prob,
                                    "timestamp": buy_timestamp, 
                                    "reason": f"PROFIT prediction >80% ({pred_conf:.1%})",
                                    "real": is_real_trading,
                                    "execution_time": buy_duration if is_real_trading and 'buy_duration' in locals() else None
                                                                }
                                session_trades.append(trade_info)
                                # Keep only last 20 trades for analytics
                                if len(session_trades) > 20:
                                    session_trades = session_trades[-20:]
                                
                                # Add to persistent log
                                add_trade_to_log(trade_info)
                                
                                if not is_real_trading:
                                    console.print(f"[green]PAPER BUY[/green]: {display_name_init} at {buy_price:.6f}, Buy Conf: {buy_confidence:.1%}, Sell Conf: {buy_sell_prob:.1%}" if buy_sell_prob else f"[green]PAPER BUY[/green]: {display_name_init} at {buy_price:.6f}, Confidence: {buy_confidence:.1%}")

                    # SELL: First check if we have any pending sells to retry
                    if pending_sell is not None and is_real_trading and trading_keypair and solana_client:
                        logger.info(f"🔄 Retrying pending sell of {pending_sell['token_amount']} tokens...")
                        retry_sell_decision_time = datetime.now()
                        
                        # Apply delay if configured
                        if real_trade_delay > 0:
                            console.print(f"[dim]Waiting {real_trade_delay}s before retry execution...[/dim]")
                            await asyncio.sleep(real_trade_delay)
                        
                        retry_result = await execute_real_sell(
                            trading_keypair,
                            solana_client,
                            token_mint,
                            pending_sell['token_amount']
                        )
                        
                        if retry_result:
                            retry_sell_confirmation_time = datetime.now()
                            retry_duration = (retry_sell_confirmation_time - retry_sell_decision_time).total_seconds()
                            actual_sol_received = retry_result.get('out_amount_sol', 0)
                            # Calculate actual ROI based on real transaction amounts
                            actual_roi_percent = ((actual_sol_received - buy_amount_sol) / buy_amount_sol) * 100
                            # Calculate DexScreener ROI based on price difference
                            buy_dex_price_retry = pending_sell.get('buy_dex_price', pending_sell['buy_price'])
                            dex_roi_percent = ((current_price_for_roi - buy_dex_price_retry) / buy_dex_price_retry) * 100
                            
                            console.print(f"[green]✅ PENDING SELL EXECUTED[/green]: {display_name_init}")
                            console.print(f"   Signature: [cyan]{retry_result['signature'][:8]}...[/cyan]")
                            console.print(f"   SOL received: [yellow]{actual_sol_received:.6f} SOL[/yellow]")
                            console.print(f"   DexScreener ROI: [{'green' if dex_roi_percent >= 0 else 'red'}]{dex_roi_percent:+.2f}%[/{'green' if dex_roi_percent >= 0 else 'red'}] (price-based)")
                            console.print(f"   Actual ROI: [{'green' if actual_roi_percent >= 0 else 'red'}]{actual_roi_percent:+.2f}%[/{'green' if actual_roi_percent >= 0 else 'red'}] (transaction-based)")
                            console.print(f"   Execution time: [cyan]{retry_duration:.2f}s[/cyan]")
                            console.print(f"   View: https://solscan.io/tx/{retry_result['signature']}")
                            
                            # Record the trade
                            cumulative_session_roi += actual_roi_percent
                            trade_info = {
                                "type": "SELL",
                                "price": current_price_for_roi,
                                "dex_price": current_price_for_roi,
                                "confidence": 0.0,
                                "timestamp": datetime.now(),
                                "buy_price": pending_sell['buy_price'],
                                "buy_dex_price": buy_dex_price_retry,
                                "roi_percent": actual_roi_percent,
                                "dex_roi_percent": dex_roi_percent,
                                "reason": f"Retry: {pending_sell['original_reason']}",
                                "highest_price": pending_sell.get('highest_price'),
                                "real": True,
                                "execution_time": retry_duration
                            }
                            session_trades.append(trade_info)
                            # Keep only last 20 trades for analytics
                            if len(session_trades) > 20:
                                session_trades = session_trades[-20:]
                            
                            # Add to persistent log
                            add_trade_to_log(trade_info)
                            
                            # Clear pending sell
                            pending_sell = None
                            sell_initiated_but_not_confirmed = False
                        else:
                            logger.warning(f"⚠️ Pending sell retry failed again. Will retry at next opportunity.")
                    
                    # SELL: Check multiple conditions for selling current position
                    if is_holding and buy_price is not None:
                        # Update highest price while holding for stop loss tracking
                        if highest_price_while_holding is not None and current_price_for_roi > highest_price_while_holding:
                            highest_price_while_holding = current_price_for_roi
                        should_sell = False
                        sell_reason = ""
                        
                        # If using sell model and server is healthy, get sell prediction
                        if use_sell_model and server_status == "healthy" and buy_features is not None:
                            # Use the sell prediction we already fetched for the UI
                            sell_prediction = current_sell_prediction
                            
                            if sell_prediction:
                                    sell_prob = sell_prediction.get("sell_probability", 0.0)
                                    threshold = sell_prediction.get("threshold_used", 0.5)
                                    roi_pred = sell_prediction.get("roi_prediction", 0.0)
                                    
                                    # Update highest sell probability
                                    if highest_sell_prob_while_holding is None or sell_prob > highest_sell_prob_while_holding:
                                        highest_sell_prob_while_holding = sell_prob
                                        logger.debug(f"New highest sell prob: {highest_sell_prob_while_holding:.1%}")
                                    
                                    # Check sell conditions
                                    # 1. Original condition: Model says sell now
                                    if sell_prediction.get("sell_now"):
                                        should_sell = True
                                        # Only show ROI prediction if it's meaningful
                                        roi_part = ""
                                        if abs(roi_pred) > 0.001:
                                            roi_part = f", ROI pred: {roi_pred:.1f}%"
                                        sell_reason = f"AI sell signal: {sell_prob:.1%} prob (>{threshold:.0%} threshold){roi_part}"
                                    
                                    # 2. Sell if probability drops 25pp below buy level
                                    elif highest_sell_prob_while_holding is not None and (highest_sell_prob_while_holding - sell_prob) >= 0.25:
                                        should_sell = True
                                        drop_amount = (highest_sell_prob_while_holding - sell_prob) * 100
                                        sell_reason = f"Sell prob dropped {drop_amount:.0f}pp from buy ({highest_sell_prob_while_holding:.1%} → {sell_prob:.1%})"
                        
                        # Fallback to rule-based selling if not using sell model or if it fails
                        if not should_sell and not use_sell_model:
                            # 1. Stop Loss: Check if price dropped below stop loss threshold
                            if (stop_loss_enabled and highest_price_while_holding is not None and 
                                current_price_for_roi is not None):
                                stop_loss_price = highest_price_while_holding * (1 - stop_loss_percentage / 100)
                                if current_price_for_roi <= stop_loss_price:
                                    should_sell = True
                                    price_drop_from_high = ((highest_price_while_holding - current_price_for_roi) / highest_price_while_holding) * 100
                                    sell_reason = f"Stop loss triggered: -{price_drop_from_high:.1f}% from high"
                            
                            # 2. If prediction changed away from profit, sell
                            if not should_sell and prev_class and prev_class.lower() == "profit" and pred_class.lower() != "profit":
                                should_sell = True
                                sell_reason = f"Prediction changed from {prev_class} to {pred_class}"
                            
                            # 3. If still predicting profit but confidence is at or below 80%, sell
                            elif not should_sell and pred_class.lower() == "profit":
                                if pred_conf <= 0.8:  # 80% confidence threshold
                                    should_sell = True
                                    sell_reason = f"Profit confidence at {pred_conf:.1%} (≤80% threshold)"
                        
                        # Always check stop loss even when using sell model
                        if not should_sell and stop_loss_enabled and highest_price_while_holding is not None:
                            stop_loss_price = highest_price_while_holding * (1 - stop_loss_percentage / 100)
                            if current_price_for_roi <= stop_loss_price:
                                should_sell = True
                                price_drop_from_high = ((highest_price_while_holding - current_price_for_roi) / highest_price_while_holding) * 100
                                sell_reason = f"Stop loss triggered: -{price_drop_from_high:.1f}% from high"
                        
                        if should_sell:
                            sell_price = current_price_for_roi
                            # Calculate DexScreener ROI (theoretical)
                            dex_roi_percent = ((sell_price - buy_dex_price) / buy_dex_price) * 100
                            
                            # Mark sell as initiated to allow pipeline trading (buy before sell confirms)
                            sell_initiated_but_not_confirmed = True
                            is_holding = False  # Allow new buys immediately
                            logger.info(f"🔄 Pipeline trading: Sell initiated, allowing new buys while pending")
                            
                            # Execute real or paper sell
                            sell_executed = False
                            actual_roi_percent = dex_roi_percent  # Default to DexScreener ROI for paper trading
                            
                            if is_real_trading and trading_keypair and solana_client:
                                # Execute real sell - track timing from decision to confirmation
                                sell_decision_time = datetime.now()
                                tokens_to_sell = buy_token_amount  # Use the tokens we actually bought
                                console.print(f"[yellow]EXECUTING REAL SELL[/yellow]: {display_name_init}...")
                                if tokens_to_sell:
                                    console.print(f"   Selling {tokens_to_sell} tokens (amount bought)")
                                
                                # Apply delay if configured
                                if real_trade_delay > 0:
                                    console.print(f"[dim]Waiting {real_trade_delay}s before execution...[/dim]")
                                    await asyncio.sleep(real_trade_delay)
                                    # Fetch fresh price after delay for accurate tracking
                                    delayed_features, _ = await fetch_features_for_token(token_mint)
                                    delayed_price = delayed_features.get("price")
                                    if delayed_price is not None:
                                        sell_price = delayed_price
                                        current_price_for_roi = delayed_price
                                        # Recalculate DexScreener ROI with delayed price
                                        dex_roi_percent = ((sell_price - buy_dex_price) / buy_dex_price) * 100
                                        logger.info(f"Real sell executing after {real_trade_delay}s delay, current price: {delayed_price:.6f}, DexScreener ROI: {dex_roi_percent:.2f}%")
                                
                                sell_result = await execute_real_sell(
                                    trading_keypair,
                                    solana_client,
                                    token_mint,
                                    tokens_to_sell  # Sell only what we bought, not all
                                )
                                
                                if sell_result:
                                    sell_executed = True
                                    actual_sol_received = sell_result.get('out_amount_sol', 0)
                                    sell_confirmation_time = datetime.now()
                                    sell_duration = (sell_confirmation_time - sell_decision_time).total_seconds()
                                    # Calculate actual ROI based on real amounts
                                    actual_roi_percent = ((actual_sol_received - buy_amount_sol) / buy_amount_sol) * 100
                                    
                                    console.print(f"[red]✅ REAL SELL EXECUTED[/red]: {display_name_init}")
                                    console.print(f"   Signature: [cyan]{sell_result['signature'][:8]}...[/cyan]")
                                    console.print(f"   SOL received: [yellow]{actual_sol_received:.6f} SOL[/yellow]")
                                    console.print(f"   DexScreener ROI: [{'green' if dex_roi_percent >= 0 else 'red'}]{dex_roi_percent:+.2f}%[/{'green' if dex_roi_percent >= 0 else 'red'}] (price-based)")
                                    console.print(f"   Actual ROI: [{'green' if actual_roi_percent >= 0 else 'red'}]{actual_roi_percent:+.2f}%[/{'green' if actual_roi_percent >= 0 else 'red'}] (transaction-based)")
                                    console.print(f"   Execution time: [cyan]{sell_duration:.2f}s[/cyan] (decision → confirmation)")
                                    console.print(f"   View: https://solscan.io/tx/{sell_result['signature']}")
                                else:
                                    console.print(f"[red]❌ REAL SELL FAILED[/red]: {display_name_init}")
                                    console.print("[dim]Transaction failed. Will retry at next sell signal.[/dim]")
                                    # Store failed sell for retry
                                    pending_sell = {
                                        "token_amount": tokens_to_sell,
                                        "buy_price": buy_price,
                                        "buy_dex_price": buy_dex_price,
                                        "original_reason": sell_reason,
                                        "highest_price": highest_price_while_holding
                                    }
                                    # Keep sell_initiated_but_not_confirmed = True to allow pipeline trading
                                    logger.warning(f"⏳ Pending sell stored for retry: {tokens_to_sell} tokens")
                                    continue
                            else:
                                # Paper trading - also uses pipeline strategy (allows new buys immediately)
                                if paper_trade_delay > 0:
                                    console.print(f"[yellow]PAPER SELL INITIATED[/yellow]: {display_name_init} - Processing for {paper_trade_delay}s...")
                                    await asyncio.sleep(paper_trade_delay)
                                    # Fetch fresh price at execution time for accurate ROI calculation
                                    execution_features, _ = await fetch_features_for_token(token_mint)
                                    execution_price = execution_features.get("price")
                                    if execution_price is not None:
                                        sell_price = execution_price
                                        current_price_for_roi = execution_price
                                        # Recalculate DexScreener ROI with execution-time price
                                        dex_roi_percent = ((sell_price - buy_dex_price) / buy_dex_price) * 100
                                        actual_roi_percent = dex_roi_percent  # Same for paper trading
                                        logger.info(f"Paper sell executing at fresh price: {execution_price:.6f} (delay: {paper_trade_delay}s), ROI: {dex_roi_percent:.2f}%")
                                else:
                                    # Instant execution - use current price
                                    logger.info(f"Paper sell executing instantly at current price: {sell_price:.6f}, ROI: {dex_roi_percent:.2f}%")
                                sell_executed = True  # Paper trades always succeed
                            
                            if sell_executed:
                                cumulative_session_roi += actual_roi_percent  # Use actual ROI for session tracking
                                # Get current sell probability for the trade record
                                current_sell_prob_for_trade = sell_prediction.get("sell_probability", 0.0) if sell_prediction else None
                                trade_info = {
                                    "type": "SELL", 
                                    "price": sell_price, 
                                    "dex_price": sell_price,  # Store DexScreener sell price
                                    "confidence": pred_conf,
                                    "sell_confidence": current_sell_prob_for_trade,
                                    "timestamp": datetime.now(), 
                                    "buy_price": buy_price,
                                    "buy_dex_price": buy_dex_price,
                                    "roi_percent": actual_roi_percent,  # Store actual ROI
                                    "dex_roi_percent": dex_roi_percent,  # Store DexScreener ROI
                                    "reason": sell_reason,
                                    "highest_price": highest_price_while_holding,
                                    "real": is_real_trading,
                                    "execution_time": sell_duration if is_real_trading and 'sell_duration' in locals() else None
                                }
                                session_trades.append(trade_info)
                                # Keep only last 20 trades for analytics
                                if len(session_trades) > 20:
                                    session_trades = session_trades[-20:]
                                
                                # Add to persistent log
                                add_trade_to_log(trade_info)
                                
                                if not is_real_trading:
                                    console.print(f"[red]PAPER SELL[/red]: {display_name_init} at {sell_price:.6f}. ROI: {actual_roi_percent:.2f}%. Sell Conf: {current_sell_prob_for_trade:.1%}. Reason: {sell_reason}" if current_sell_prob_for_trade else f"[red]PAPER SELL[/red]: {display_name_init} at {sell_price:.6f}. ROI: {actual_roi_percent:.2f}%. Reason: {sell_reason}")
                                
                                # Clear all position data since sell succeeded
                                sell_initiated_but_not_confirmed = False  # Clear pipeline flag
                                pending_sell = None  # Clear any pending sell
                                buy_price = None
                                buy_dex_price = None  # Clear DexScreener buy price
                                buy_confidence = None
                                buy_timestamp = None
                                buy_features = None
                                buy_token_amount = None  # Reset token amount
                                highest_price_while_holding = None  # Reset highest price
                                # Reset rolling sell sequence
                                sell_sequence_rows = []
                                sell_elapsed_rows = []
                                highest_sell_prob_while_holding = None
                                buy_sell_threshold = None

                # SELL: If holding but no prediction available (N/A), wait for grace period before selling
                # BUT: Never sell if server is down or restarting
                elif is_holding and buy_price is not None and (not current_prediction or not pred_class or pred_class.lower() in ["n/a", "na"]):
                    current_time = time.time()
                    
                    # Only consider selling if server is healthy
                    if server_status == "healthy":
                        # Start tracking N/A time if not already tracking
                        if na_prediction_start_time is None:
                            na_prediction_start_time = current_time
                            logger.warning(f"⏳ Prediction unavailable. Starting {na_prediction_grace_period}s grace period before selling...")
                        
                        # Check if grace period has elapsed
                        elif current_time - na_prediction_start_time >= na_prediction_grace_period:
                            # Grace period expired, proceed with sell
                            sell_price = current_price_for_roi
                            # Calculate DexScreener ROI (theoretical)
                            dex_roi_percent = ((sell_price - buy_dex_price) / buy_dex_price) * 100
                            
                            # Execute real or paper sell for N/A prediction
                            sell_executed = False
                            actual_roi_percent = dex_roi_percent  # Default to DexScreener ROI for paper trading
                            
                            if is_real_trading and trading_keypair and solana_client:
                                # Execute real sell (N/A) - track timing from decision to confirmation
                                sell_na_decision_time = datetime.now()
                                tokens_to_sell = buy_token_amount  # Use the tokens we actually bought
                                console.print(f"[yellow]EXECUTING REAL SELL (N/A prediction)[/yellow]: {display_name_init}...")
                                if tokens_to_sell:
                                    console.print(f"   Selling {tokens_to_sell} tokens (amount bought)")
                                
                                # Apply delay if configured
                                if real_trade_delay > 0:
                                    console.print(f"[dim]Waiting {real_trade_delay}s before execution...[/dim]")
                                    await asyncio.sleep(real_trade_delay)
                                    # Fetch fresh price after delay for accurate tracking
                                    delayed_features, _ = await fetch_features_for_token(token_mint)
                                    delayed_price = delayed_features.get("price")
                                    if delayed_price is not None:
                                        sell_price = delayed_price
                                        current_price_for_roi = delayed_price
                                        # Recalculate DexScreener ROI with delayed price
                                        dex_roi_percent = ((sell_price - buy_dex_price) / buy_dex_price) * 100
                                        logger.info(f"Real sell (N/A) executing after {real_trade_delay}s delay, current price: {delayed_price:.6f}, DexScreener ROI: {dex_roi_percent:.2f}%")
                                
                                sell_result = await execute_real_sell(
                                    trading_keypair,
                                    solana_client,
                                    token_mint,
                                    tokens_to_sell  # Sell only what we bought, not all
                                )
                                
                                if sell_result:
                                    sell_executed = True
                                    actual_sol_received = sell_result.get('out_amount_sol', 0)
                                    sell_na_confirmation_time = datetime.now()
                                    sell_na_duration = (sell_na_confirmation_time - sell_na_decision_time).total_seconds()
                                    # Calculate actual ROI based on real amounts
                                    actual_roi_percent = ((actual_sol_received - buy_amount_sol) / buy_amount_sol) * 100
                                    
                                    console.print(f"[red]✅ REAL SELL EXECUTED (N/A)[/red]: {display_name_init}")
                                    console.print(f"   Signature: [cyan]{sell_result['signature'][:8]}...[/cyan]")
                                    console.print(f"   SOL received: [yellow]{actual_sol_received:.6f} SOL[/yellow]")
                                    console.print(f"   DexScreener ROI: [{'green' if dex_roi_percent >= 0 else 'red'}]{dex_roi_percent:+.2f}%[/{'green' if dex_roi_percent >= 0 else 'red'}] (price-based)")
                                    console.print(f"   Actual ROI: [{'green' if actual_roi_percent >= 0 else 'red'}]{actual_roi_percent:+.2f}%[/{'green' if actual_roi_percent >= 0 else 'red'}] (transaction-based)")
                                    console.print(f"   Execution time: [cyan]{sell_na_duration:.2f}s[/cyan] (decision → confirmation)")
                                    console.print(f"   View: https://solscan.io/tx/{sell_result['signature']}")
                                else:
                                    console.print(f"[red]❌ REAL SELL FAILED (N/A)[/red]: {display_name_init}")
                                    console.print("[dim]Transaction failed. Continuing to hold position.[/dim]")
                                    # Reset N/A timer on failure
                                    na_prediction_start_time = current_time
                                    continue
                            else:
                                # Paper trading
                                if paper_trade_delay > 0:
                                    console.print(f"[yellow]PAPER SELL INITIATED (N/A)[/yellow]: {display_name_init} - Processing for {paper_trade_delay}s...")
                                    await asyncio.sleep(paper_trade_delay)
                                    # Fetch fresh price at execution time for accurate ROI calculation
                                    execution_features, _ = await fetch_features_for_token(token_mint)
                                    execution_price = execution_features.get("price")
                                    if execution_price is not None:
                                        sell_price = execution_price
                                        current_price_for_roi = execution_price
                                        # Recalculate DexScreener ROI with execution-time price
                                        dex_roi_percent = ((sell_price - buy_dex_price) / buy_dex_price) * 100
                                        actual_roi_percent = dex_roi_percent  # Same for paper trading
                                        logger.info(f"Paper sell (N/A) executing at fresh price: {execution_price:.6f} (delay: {paper_trade_delay}s), ROI: {dex_roi_percent:.2f}%")
                                else:
                                    # Instant execution - use current price
                                    logger.info(f"Paper sell (N/A) executing instantly at current price: {sell_price:.6f}, ROI: {dex_roi_percent:.2f}%")
                                sell_executed = True
                            
                            if sell_executed:
                                cumulative_session_roi += actual_roi_percent
                                trade_info = {
                                    "type": "SELL", 
                                    "price": sell_price, 
                                    "dex_price": sell_price,
                                    "confidence": 0.0,
                                    "timestamp": datetime.now(), 
                                    "buy_price": buy_price,
                                    "buy_dex_price": buy_dex_price,
                                    "roi_percent": actual_roi_percent, 
                                    "dex_roi_percent": dex_roi_percent,
                                    "reason": f"Prediction unavailable for {na_prediction_grace_period}s",
                                    "highest_price": highest_price_while_holding,
                                    "real": is_real_trading,
                                    "execution_time": sell_na_duration if is_real_trading and 'sell_na_duration' in locals() else None
                                }
                                session_trades.append(trade_info)
                                # Keep only last 20 trades for analytics
                                if len(session_trades) > 20:
                                    session_trades = session_trades[-20:]
                                
                                # Add to persistent log
                                add_trade_to_log(trade_info)
                                
                                if not is_real_trading:
                                    console.print(f"[red]PAPER SELL[/red]: {display_name_init} at {sell_price:.6f}. ROI: {actual_roi_percent:.2f}%. Reason: Prediction unavailable for {na_prediction_grace_period}s")
                                
                                # Clear all position data since N/A sell succeeded
                                is_holding = False
                                sell_initiated_but_not_confirmed = False  # Clear pipeline flag
                                pending_sell = None  # Clear any pending sell
                                buy_price = None
                                buy_dex_price = None  # Clear DexScreener buy price
                                buy_confidence = None
                                buy_timestamp = None
                                buy_features = None
                                buy_token_amount = None  # Reset token amount
                                highest_price_while_holding = None  # Reset highest price
                                na_prediction_start_time = None  # Reset N/A tracking
                                # Reset rolling sell sequence
                                sell_sequence_rows = []
                                sell_elapsed_rows = []
                                highest_sell_prob_while_holding = None
                                buy_sell_threshold = None
                        else:
                            # Still in grace period
                            remaining_time = na_prediction_grace_period - (current_time - na_prediction_start_time)
                            if int(remaining_time) % 3 == 0:  # Log every 3 seconds to avoid spam
                                logger.info(f"⏳ Waiting {remaining_time:.0f}s more before selling due to N/A prediction...")
                    else:
                        # Server is not healthy - reset N/A tracking and continue holding
                        if na_prediction_start_time is not None:
                            logger.info("🔄 Server issues detected. Resetting N/A timer and continuing to hold...")
                            na_prediction_start_time = None  # Reset timer during server issues
                else:
                    # Valid prediction received, reset N/A tracking
                    if na_prediction_start_time is not None:
                        logger.info("✅ Valid prediction received, cancelling N/A sell timer")
                        na_prediction_start_time = None

                # Calculate N/A grace remaining for UI
                na_grace_remaining = None
                if na_prediction_start_time is not None:
                    na_grace_remaining = na_prediction_grace_period - (time.time() - na_prediction_start_time)
                    na_grace_remaining = max(0, na_grace_remaining)

                # Extract current sell probability for UI
                current_sell_prob_ui = current_sell_prediction.get("sell_probability") if current_sell_prediction else None
                
                live.update(_build_watch_mode_layout(
                    token_mint, initial_token_symbol, current_features, current_prediction, current_sell_prediction,
                    previous_features, previous_prediction, previous_sell_prediction,
                    is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                    session_trades, cumulative_session_roi, highest_price_while_holding,
                    stop_loss_percentage, stop_loss_enabled, model_key, server_status, na_grace_remaining,
                    highest_sell_prob_while_holding, current_sell_prob_ui, buy_sell_threshold,
                    pending_sell, sell_initiated_but_not_confirmed,
                    sell_sequence_rows, sell_elapsed_rows, buy_features
                ))

        except KeyboardInterrupt:
            console.print()
            console.print(f"[dim]{trading_mode_text} Trading Watch Mode stopped.[/dim]")
            
            # Auto-generate analytics if we have enough trades (from this session)
            if len(session_trades) >= 2:
                console.print()
                console.print("[yellow]ℹ[/yellow]  Generating session analytics...")
                
                # Generate filename with timestamp
                analytics_filename = f"trading_analytics_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                analytics_path = Path(analytics_filename)
                
                try:
                    # Show analytics from this session
                    generate_trading_analytics(session_trades, save_path=analytics_path)
                    console.print(f"[green]✓[/green] Session analytics saved to: [cyan]{analytics_path}[/cyan]")
                    console.print(f"[dim]   View with: open {analytics_path}[/dim]")
                except Exception as e:
                    console.print(f"[red]✗[/red] Failed to generate analytics: {e}")
            
            # Show persistent log info
            log_stats = get_trade_statistics()
            if log_stats['total_trades'] > 0:
                console.print()
                console.print(f"[dim]💾 Persistent log contains {log_stats['total_trades']} trades total[/dim]")
                console.print(f"[dim]   Use menu option 4 to generate full analytics[/dim]")
            elif len(session_trades) > 0:
                console.print()
                console.print("[dim]Trades saved to persistent log for future analytics[/dim]")
            
            console.print()
            console.print("[dim]Returning to main menu...[/dim]")
        except Exception as e:
            logger.error(f"❌ Unexpected error in watch mode for {display_name_init}: {e}")
            console.print(f"[red]Error in watch mode: {e}[/red]")
        finally:
            # Clean up any server process started during watch mode
            if server_proc and server_proc.poll() is None:
                logger.info("Cleaning up watch mode server process...")
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server_proc.kill()

async def main():
    server_proc: Optional[subprocess.Popen] = None
    
    # Check if we can find the server script - helps users debug path issues
    if not SERVER_SCRIPT.exists():
        show_header()
        fail_step("Cannot find inference server!")
        console.print()
        console.print(f"[bold]Expected location:[/bold] {SERVER_SCRIPT}")
        console.print(f"[bold]Current directory:[/bold] {Path.cwd()}")
        console.print()
        console.print("[bold yellow]To fix this:[/bold yellow]")
        console.print("1. Navigate to the crypto-one project root directory")
        console.print("2. Run: [cyan]python crypto_one_ft/scripts/token_analyzer_inference_server.py[/cyan]")
        sys.exit(1)
    
    show_header()
    
    # Model selection first
    selected_model_key = display_model_selection_menu()
    
    console.print()
    if not is_server_running():
        # Start the server with the selected model
        show_spinner(f"Starting inference server with {AVAILABLE_MODELS[selected_model_key]['name']}")
        server_proc = start_inference_server(selected_model_key)
        if server_proc and not await wait_for_server(server_proc=server_proc):
            fail_step("Failed to start or connect to the inference server")
            if server_proc and server_proc.poll() is None: 
                server_proc.terminate()
            sys.exit(1)
        elif not server_proc:
            fail_step("Failed to initiate server process")
            sys.exit(1)
        else:
            complete_step("Inference server started successfully")
    else:
        console.print("[yellow]⚠[/yellow]  Inference server is already running")
        if Confirm.ask("Do you want to restart the server with your selected model?", default=True):
            # Kill existing server and restart with selected model
            kill_existing_server()
            time.sleep(1)
            show_spinner(f"Starting server with {AVAILABLE_MODELS[selected_model_key]['name']}")
            server_proc = start_inference_server(selected_model_key)
            if server_proc and not await wait_for_server(server_proc=server_proc):
                fail_step("Failed to start or connect to the inference server")
                if server_proc and server_proc.poll() is None: 
                    server_proc.terminate()
                sys.exit(1)
            else:
                complete_step("Inference server restarted successfully")
        else:
            console.print("[dim]Continuing with existing server[/dim]")

    try:
        while True:
            console.print()
            console.print("[dim]─" * 40 + "[/dim]")
            console.print()
            
            # Mode selection with cleaner UI
            console.print("[bold]Select Mode:[/bold]")
            console.print()
            console.print("  [bold]1)[/bold] Single Prediction")
            console.print("     [dim]Get one-time analysis for a token[/dim]")
            console.print()
            console.print("  [bold]2)[/bold] Watch Mode")
            console.print("     [dim]Continuous monitoring with paper/real trading[/dim]")
            console.print()
            console.print("  [bold]3)[/bold] Switch Model")
            console.print("     [dim]Change to a different trained model[/dim]")
            console.print()
            console.print("  [bold]4)[/bold] Generate Analytics")
            console.print("     [dim]Create analytics from trade history log[/dim]")
            console.print()
            console.print("  [bold]exit[/bold] to quit")
            console.print()

            mode_choice = Prompt.ask(
                "Enter choice",
                choices=["1", "2", "3", "4", "exit"],
                default="1"
            ).strip().lower()

            if mode_choice == "exit":
                console.print()
                console.print("[dim]Exiting application. Goodbye![/dim]")
                break

            if mode_choice == "3":
                # Switch model
                console.print()
                console.print("[cyan]→[/cyan] Switching to a different model...")
                console.print()
                new_model_key = display_model_selection_menu()
                
                if new_model_key != selected_model_key:
                    # Kill existing server and restart with new model
                    show_spinner("Restarting server with new model")
                    kill_existing_server()
                    time.sleep(1)
                    
                    server_proc = start_inference_server(new_model_key)
                    if server_proc and await wait_for_server(server_proc=server_proc):
                        selected_model_key = new_model_key
                        complete_step("Model switched successfully")
                    else:
                        fail_step("Failed to restart server with new model")
                        if server_proc and server_proc.poll() is None:
                            server_proc.terminate()
                        sys.exit(1)
                else:
                    console.print("[dim]Same model selected. No changes made.[/dim]")
                continue

            if mode_choice == "4":
                # Generate analytics from persistent log
                console.print()
                console.print("[cyan]→[/cyan] Generating analytics from trade history...")
                
                # Load trade statistics
                stats = get_trade_statistics()
                if stats['total_trades'] < 2:
                    console.print(f"[yellow]⚠[/yellow] Not enough trades in history (found {stats['total_trades']}, need at least 2)")
                    console.print("[dim]Complete some trades in watch mode first.[/dim]")
                    console.print()
                    continue
                
                console.print(f"[green]✓[/green] Found {stats['total_trades']} trades in history")
                console.print(f"[dim]Win rate: {stats['win_rate']:.1f}% | Total ROI: {stats['total_roi']:+.2f}%[/dim]")
                console.print()
                
                # Generate filename with timestamp
                analytics_filename = f"trading_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                analytics_path = Path(analytics_filename)
                
                try:
                    # Generate analytics from persistent log
                    generate_trading_analytics(save_path=analytics_path)  # Uses log data by default
                    console.print(f"[green]✓[/green] Analytics generated: [cyan]{analytics_path}[/cyan]")
                    
                    # Try to open with system default viewer
                    try:
                        if sys.platform == "darwin":  # macOS
                            subprocess.run(["open", str(analytics_path)])
                        elif sys.platform == "win32":  # Windows
                            os.startfile(str(analytics_path))
                        else:  # Linux and others
                            subprocess.run(["xdg-open", str(analytics_path)])
                        console.print("[dim]Opening analytics in default viewer...[/dim]")
                    except Exception as e:
                        console.print(f"[yellow]⚠[/yellow]  Could not open automatically: {e}")
                        console.print(f"[dim]Please open manually: {analytics_path}[/dim]")
                        
                except Exception as e:
                    console.print(f"[red]✗[/red] Failed to generate analytics: {e}")
                    
                console.print()
                continue

            if mode_choice not in {"1", "2"}:
                console.print("[red]✗[/red] Invalid choice. Please enter 1, 2, 3, 4, or 'exit'.")
                continue

            console.print()
            token_mint = Prompt.ask("Enter token mint address").strip()
            if not token_mint or not (32 <= len(token_mint) <= 44): # Basic Solana address length check
                console.print("[red]✗[/red] Invalid token address format.")
                continue

            if mode_choice == "1":
                # Fetch symbol for single prediction as well for consistent display
                _, token_symbol = await fetch_features_for_token(token_mint)
                await process_token_once(token_mint, token_symbol, selected_model_key)
            elif mode_choice == "2":
                await run_watch_mode(token_mint, selected_model_key)

    finally:
        if server_proc:
            console.print()
            show_spinner("Shutting down inference server")
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
                complete_step("Server stopped gracefully")
            except subprocess.TimeoutExpired:
                console.print("[yellow]⚠[/yellow]  Server did not stop in time, killing process")
                server_proc.kill()
            except Exception as e:
                console.print(f"[red]✗[/red] Error during server shutdown: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[dim]Application interrupted by user. Exiting.[/dim]")
    except Exception as e:
        console.print(f"\n[red]An unexpected error occurred:[/red] {e}")
        console.print_exception(show_locals=True) # Rich traceback
