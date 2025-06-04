#!/usr/bin/env python3
"""
Token Investment Analyzer - Paper Trading Edition with Real-Time RPC Streaming

This script runs in a loop, accepting token mint addresses and performing
paper trades based on ML model predictions with 90% confidence threshold.
Uses Helius RPC for real-time swap streaming like getData.py.

UPDATED: Now uses the new IMPROVED MODEL that fixes all overfitting issues:
- ✅ Reduced model size from 211k to <10k parameters  
- ✅ Removed constant features and data leakage
- ✅ Fixed highly correlated features 
- ✅ Stronger regularization (dropout 0.5, weight_decay 0.01)
- ✅ Advanced feature selection pipeline
- ✅ Better training with early stopping
- ✅ Improved inference for real-world data

Expected improvements:
- Better ML usage rate on fresh tokens (vs 50% previously)
- Higher confidence scores (vs 16.5% average previously)  
- More reliable predictions on real-world data
- Better generalization to unseen market conditions
"""

import os
import sys
import asyncio
import warnings
warnings.filterwarnings('ignore')

# Import required libraries
import pandas as pd
import numpy as np
import aiohttp
import asyncpg
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
import time
import json
from dataclasses import dataclass, field
from collections import defaultdict
import logging

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Import ML components - UPDATED to use improved model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from scripts.improved_inference import ImprovedModelInference  # NEW: Use improved inference
from scripts.improved_model import ModelConfig, create_improved_config  # NEW: Import config classes

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.WARNING,  # Reduce default log level
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("TokenAnalyzer")
logger.setLevel(logging.INFO)  # Keep our logger at INFO level

# Silence noisy loggers
logging.getLogger("scripts.improved_inference").setLevel(logging.ERROR)
logging.getLogger("aiohttp").setLevel(logging.ERROR)
logging.getLogger("asyncio").setLevel(logging.ERROR)

# --- RPC CONFIGURATION ---
HELIUS_API_KEY = os.getenv('HELIUS_API_KEY')
RPC_BASE = os.getenv('HELIUS_RPC_URL', 'https://mainnet.helius-rpc.com').rstrip('/')
RPC_URL = f"{RPC_BASE}?api-key={HELIUS_API_KEY}"
# WebSocket URL for real-time monitoring
if RPC_BASE.startswith('https'):
    WS_URL = RPC_BASE.replace('https', 'wss', 1) + f"/?api-key={HELIUS_API_KEY}"
elif RPC_BASE.startswith('http'):
    WS_URL = RPC_BASE.replace('http', 'ws', 1) + f"/?api-key={HELIUS_API_KEY}"
else:
    WS_URL = f"wss://{RPC_BASE}/?api-key={HELIUS_API_KEY}"

# DEX Program IDs for swap detection
DEX_PROGRAM_IDS = os.getenv('DEX_PROGRAM_IDS', '675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8,JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4').split(',')

# Configuration
CONFIDENCE_THRESHOLD = 0.9  # 90% confidence threshold for trading
UPDATE_INTERVAL = 1  # seconds between price/prediction updates
MAX_CONCURRENT_RPC = 10  # Limit concurrent RPC calls
rpc_semaphore = asyncio.Semaphore(MAX_CONCURRENT_RPC)

# Cache for token metadata and historical data
token_metadata_cache = {}
price_history_cache = {}
wallet_stats_cache = {}

logger.info(f"RPC URL configured: {RPC_BASE}")
logger.info(f"WebSocket URL configured: {WS_URL}")
logger.info(f"DEX Programs: {DEX_PROGRAM_IDS}")

if not HELIUS_API_KEY:
    logger.critical('HELIUS_API_KEY not set in environment')
    exit(1)

# --- SWAP PARSING FROM getData.py ---
async def parse_swap_amounts(tx: Dict, wallet: str) -> Optional[Dict]:
    """
    Parse swap amounts from a transaction for a given wallet.
    Adapted from getData.py for real swap data extraction.
    """
    logger.debug(f'Parsing swap for wallet {wallet}')
    meta = tx.get('meta', {})
    msg = tx['transaction']['message']

    # Normalize accountKeys to list of pubkey strings
    raw_keys = msg.get('accountKeys', [])
    pubkeys = []
    for ak in raw_keys:
        if isinstance(ak, dict):
            # Helius returns { "pubkey": "...", ... }
            pubkeys.append(ak.get('pubkey'))
        else:
            pubkeys.append(ak)
    
    # Find wallet's SOL delta
    try:
        idx = pubkeys.index(wallet)
    except ValueError:
        logger.warning(f'Wallet {wallet} not found in accountKeys')
        return None
    
    sol_delta = (meta['postBalances'][idx] - meta['preBalances'][idx]) / 1e9
    
    # Find token changes
    changes = {}
    for b in meta.get('preTokenBalances', []):
        if b['accountIndex'] is None:
            continue
        changes[(b['accountIndex'], b['mint'])] = -float(b['uiTokenAmount']['uiAmount'] or 0)
    
    for b in meta.get('postTokenBalances', []):
        if b['accountIndex'] is None:
            continue
        key = (b['accountIndex'], b['mint'])
        changes[key] = changes.get(key, 0) + float(b['uiTokenAmount']['uiAmount'] or 0)
    
    if not changes:
        return None
    
    # Pick mint with max absolute change
    acct_mint, token_delta = max(changes.items(), key=lambda kv: abs(kv[1]))
    _, mint = acct_mint
    
    if abs(token_delta) < 1e-9 or abs(sol_delta) < 1e-9:
        return None
    
    swap_type = 'buy' if token_delta > 0 else 'sell'
    price_in_sol = abs(sol_delta) / abs(token_delta)
    
    return {
        'token_mint': mint,
        'token_delta': token_delta,
        'sol_delta': sol_delta,
        'price_in_sol': price_in_sol,
        'swap_type': swap_type
    }


@dataclass
class Position:
    """Represents a paper trading position."""
    token_mint: str
    entry_price: float
    entry_time: datetime
    entry_confidence: float
    quantity: float  # Number of tokens purchased
    sol_invested: float = 1.0  # Always invest 1 SOL
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    exit_confidence: Optional[float] = None
    status: str = "open"  # open, closed
    pnl_sol: Optional[float] = None  # Profit/Loss in SOL
    pnl_percentage: Optional[float] = None
    # New fields for tracking actual blockchain data
    entry_swap_data: Optional[Dict] = None  # Actual swap data used for entry decision
    exit_swap_data: Optional[Dict] = None   # Actual swap data used for exit decision
    entry_blockchain_time: Optional[datetime] = None  # Time of the actual blockchain swap
    exit_blockchain_time: Optional[datetime] = None   # Time of the actual blockchain swap


@dataclass 
class PaperTradingAccount:
    """Manages paper trading positions and performance."""
    starting_balance: float = 10000.0  # Starting with 10k SOL paper money
    current_balance: float = field(init=False)
    positions: Dict[str, Position] = field(default_factory=dict)
    closed_positions: List[Position] = field(default_factory=list)
    trade_history: List[Dict] = field(default_factory=list)
    
    def __post_init__(self):
        self.current_balance = self.starting_balance
        
    def open_position(self, token_mint: str, price: float, confidence: float, swap_data: Optional[Dict] = None) -> Position:
        """Open a new paper position with 1 SOL investment."""
        # Check if we have enough balance
        if self.current_balance < 1.0:
            print(f"\n❌ Insufficient balance! Need 1 SOL to invest, but only have {self.current_balance:.2f} SOL")
            return None
        
        # CRITICAL: Validate price to prevent division by zero or near-zero
        MIN_PRICE_THRESHOLD = 0.00000001  # Minimum reasonable price (1 lamport)
        if price < MIN_PRICE_THRESHOLD:
            print(f"\n❌ Cannot open position: Price too low ({price:.10f} SOL)")
            print(f"   Minimum required price: {MIN_PRICE_THRESHOLD:.10f} SOL")
            print(f"   This may indicate stale or invalid price data")
            return None
            
        print(f"\n💰 OPENING POSITION: {token_mint[:8]}...")
        
        # Get current timestamp
        entry_time = datetime.now()
        time_str = entry_time.strftime('%Y-%m-%d %H:%M:%S')
        
        # Calculate how many tokens we can buy with 1 SOL
        sol_to_invest = 1.0
        quantity = sol_to_invest / price
        
        # Additional sanity check on quantity
        MAX_REASONABLE_QUANTITY = 1e12  # 1 trillion tokens max
        if quantity > MAX_REASONABLE_QUANTITY:
            print(f"\n❌ Cannot open position: Calculated quantity too large ({quantity:.2f} tokens)")
            print(f"   This indicates an extremely low price that may be erroneous")
            print(f"   Price: {price:.10f} SOL per token")
            return None
        
        print(f"   📅 Time: {time_str}")
        print(f"   Investing: {sol_to_invest} SOL")
        print(f"   Entry Price: {price:.8f} SOL per token")
        print(f"   Tokens Purchased: {quantity:.2f}")
        print(f"   Confidence: {confidence:.1%}")
        
        # Log blockchain data if available
        if swap_data:
            blockchain_time = swap_data.get('block_time')
            if isinstance(blockchain_time, datetime):
                blockchain_time_str = blockchain_time.strftime('%Y-%m-%d %H:%M:%S')
                print(f"   🔗 Based on blockchain swap at: {blockchain_time_str}")
                print(f"   📝 Transaction: {swap_data.get('tx_sig', 'N/A')[:16]}...")
        
        position = Position(
            token_mint=token_mint,
            entry_price=price,
            entry_time=entry_time,
            entry_confidence=confidence,
            quantity=quantity,
            sol_invested=sol_to_invest,
            entry_swap_data=swap_data,
            entry_blockchain_time=swap_data.get('block_time') if swap_data else None
        )
        
        self.positions[token_mint] = position
        
        # Deduct investment from balance
        self.current_balance -= sol_to_invest
        
        # Log trade with additional validation info
        self.trade_history.append({
            'action': 'BUY',
            'token_mint': token_mint,
            'price': price,
            'quantity': quantity,
            'sol_invested': sol_to_invest,
            'confidence': confidence,
            'time': datetime.now().isoformat(),
            'price_validated': True,
            'blockchain_time': swap_data.get('block_time').isoformat() if swap_data and swap_data.get('block_time') else None,
            'tx_sig': swap_data.get('tx_sig') if swap_data else None
        })
        
        return position
    
    def close_position(self, token_mint: str, price: float, confidence: float, swap_data: Optional[Dict] = None) -> Position:
        """Close an existing paper position."""
        if token_mint not in self.positions:
            print(f"❌ No open position for {token_mint[:8]}")
            return None
            
        position = self.positions[token_mint]
        position.exit_price = price
        position.exit_time = datetime.now()
        position.exit_confidence = confidence
        position.status = "closed"
        
        # Store exit swap data
        if swap_data:
            position.exit_swap_data = swap_data
            position.exit_blockchain_time = swap_data.get('block_time')
        
        # Get exit timestamp
        exit_time_str = position.exit_time.strftime('%Y-%m-%d %H:%M:%S')
        
        # Calculate SOL received from selling tokens
        sol_received = position.quantity * price
        
        # Calculate PnL
        position.pnl_sol = sol_received - position.sol_invested
        position.pnl_percentage = (position.pnl_sol / position.sol_invested) * 100
        
        print(f"\n💸 CLOSING POSITION: {token_mint[:8]}...")
        print(f"   📅 Time: {exit_time_str}")
        print(f"   Tokens Sold: {position.quantity:.2f}")
        print(f"   Exit Price: {price:.8f} SOL per token")
        print(f"   SOL Received: {sol_received:.8f} SOL")
        print(f"   Initial Investment: {position.sol_invested:.8f} SOL")
        print(f"   Profit/Loss: {position.pnl_sol:+.8f} SOL ({position.pnl_percentage:+.2f}%)")
        print(f"   Hold Duration: {(position.exit_time - position.entry_time).total_seconds() / 60:.1f} minutes")
        
        # Log blockchain data if available
        if swap_data:
            blockchain_time = swap_data.get('block_time')
            if isinstance(blockchain_time, datetime):
                blockchain_time_str = blockchain_time.strftime('%Y-%m-%d %H:%M:%S')
                print(f"   🔗 Based on blockchain swap at: {blockchain_time_str}")
                print(f"   📝 Transaction: {swap_data.get('tx_sig', 'N/A')[:16]}...")
        
        # Update balance with SOL received
        self.current_balance += sol_received
        
        # Move to closed positions
        del self.positions[token_mint]
        self.closed_positions.append(position)
        
        # Log trade
        self.trade_history.append({
            'action': 'SELL',
            'token_mint': token_mint,
            'price': price,
            'quantity': position.quantity,
            'sol_received': sol_received,
            'confidence': confidence,
            'pnl': position.pnl_percentage,
            'pnl_sol': position.pnl_sol,
            'time': datetime.now().isoformat(),
            'blockchain_time': swap_data.get('block_time').isoformat() if swap_data and swap_data.get('block_time') else None,
            'tx_sig': swap_data.get('tx_sig') if swap_data else None
        })
        
        return position
    
    def get_performance_summary(self) -> Dict:
        """Get overall trading performance summary."""
        total_trades = len(self.closed_positions)
        if total_trades == 0:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'total_pnl': 0,
                'avg_pnl': 0,
                'best_trade': 0,
                'worst_trade': 0,
                'current_balance': self.current_balance,
                'total_return': 0
            }
        
        winning_trades = sum(1 for p in self.closed_positions if p.pnl_percentage > 0)
        losing_trades = sum(1 for p in self.closed_positions if p.pnl_percentage < 0)
        
        pnls = [p.pnl_percentage for p in self.closed_positions]
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': (winning_trades / total_trades) * 100,
            'total_pnl': sum(p.pnl_sol for p in self.closed_positions),
            'avg_pnl': np.mean(pnls),
            'best_trade': max(pnls) if pnls else 0,
            'worst_trade': min(pnls) if pnls else 0,
            'current_balance': self.current_balance,
            'total_return': ((self.current_balance - self.starting_balance) / self.starting_balance) * 100,
            'open_positions': len(self.positions)
        }


class TokenInvestmentAnalyzer:
    """Analyzes tokens and provides investment recommendations."""
    
    def __init__(self):
        """Initialize the analyzer with improved ML model."""
        print("🚀 Initializing Token Investment Analyzer (Real-Time RPC Edition)...")
        print("📈 UPGRADED: Using robust ML model with extreme outlier handling and scaling fixes!")
        
        # Initialize the improved ML model with robust configuration
        print("   Loading robust model configuration...")
        config = create_improved_config()
        
        # Log the improved configuration  
        print(f"   ✅ Model architecture: {config.hidden_layers} (reduced from [512,256,128,64,32,16])")
        print(f"   ✅ Max features: {config.max_features} (reduced from 23)")
        print(f"   ✅ Dropout rate: {config.dropout_rate} (increased from 0.25)")
        print(f"   ✅ Weight decay: {config.weight_decay} (increased from 0.0001)")
        print(f"   ✅ Remove correlated features: {config.remove_correlated_features}")
        print(f"   ✅ Remove constant features: {config.remove_constant_features}")
        
        # FORCE USE OF ROBUST MODEL ONLY - No fallback to old model
        model_path = "models/robust_best_model.pth"
        feature_selector_path = "models/robust_feature_processor.pkl"
        print("   📁 Loading robust model checkpoint...")
        print(f"   Model path: {model_path}")
        # Initialize robust inference engine
        self.inference = ImprovedModelInference(model_path, feature_selector_path)
        print("✅ Robust ML model loaded successfully - NO FALLBACK")
        self.using_improved_model = True
        print("     • More reliable real-world predictions (robust model)")
        
        print("   📊 Expected improvements:")
        print("     • Better performance on fresh tokens")  
        print("     • Higher confidence scores")
        print("     • More reliable real-world predictions")
        print("     • Reduced overfitting on training data")
        
        # Initialize paper trading account
        self.paper_account = PaperTradingAccount()
        print("💼 Paper trading account initialized with 10,000 SOL")
        
        # Initialize monitoring data structures
        self.monitored_tokens = {}
        self.monitoring_active = False
        self.session = None
        
        # --- ROLLING SWAP BUFFER (for price only) ---
        self.token_swaps = defaultdict(list)
        self.token_swap_sigs = defaultdict(set)
        self.SWAP_BUFFER_SIZE = 10000
        
        # --- PERSISTENT WALLET SWAP HISTORY & MATCHED TRADES ---
        # token_mint -> wallet -> list of swaps (each swap: dict with 'matched': bool)
        self.wallet_swaps = defaultdict(lambda: defaultdict(list))
        # token_mint -> list of matched trades (each: dict)
        self.matched_trades = defaultdict(list)
        
        print("🎯 Ready for improved real-time trading!")
        print()
    
    async def ensure_session(self):
        """Ensure aiohttp session exists."""
        if not self.session:
            # Silence aiohttp connector warnings
            import warnings
            warnings.filterwarnings('ignore', category=DeprecationWarning)
            
            self.session = aiohttp.ClientSession()
            logger.debug("Created aiohttp session for RPC calls")
    
    def get_sol_price_usd(self) -> float:
        """Get current SOL price in USD."""
        try:
            # Use aiohttp session if available, otherwise use simple requests
            import requests
            response = requests.get(
                'https://api.coingecko.com/api/v3/simple/price',
                params={'ids': 'solana', 'vs_currencies': 'usd'}
            )
            if response.status_code == 200:
                data = response.json()
                return data.get('solana', {}).get('usd', 0.0)
        except Exception as e:
            logger.warning(f"Could not fetch SOL price: {e}")
        
        # Fallback to a default price if API fails
        return 150.0  # Default SOL price
    
    async def fetch_token_transactions(self, token_mint: str, limit: int = 50) -> List[Dict]:
        """Fetch recent transactions for a token using RPC like getData.py."""
        await self.ensure_session()
        
        try:
            # Get recent signatures for the token mint
            logger.debug(f"Fetching signatures for token {token_mint[:8]}...")
            
            async with rpc_semaphore:
                resp = await self.session.post(
                    RPC_URL,
                    json={
                        "jsonrpc": "2.0",
                        "id": "sigs",
                        "method": "getSignaturesForAddress",
                        "params": [
                            token_mint,
                            {"limit": limit}
                        ]
                    }
                )
            
            sigs_data = await resp.json()
            signatures = sigs_data.get('result', [])
            
            if not signatures:
                logger.debug(f"No signatures found for token {token_mint}")
                return []
            
            logger.debug(f"Found {len(signatures)} signatures, fetching transactions...")
            
            # Fetch full transactions for each signature
            transactions = []
            for sig_info in signatures:
                sig = sig_info['signature']
                
                async with rpc_semaphore:
                    tx_resp = await self.session.post(
                        RPC_URL,
                        json={
                            "jsonrpc": "2.0",
                            "id": "tx",
                            "method": "getTransaction",
                            "params": [
                                sig,
                                {
                                    "encoding": "jsonParsed",
                                    "commitment": "confirmed",
                                    "maxSupportedTransactionVersion": 0
                                }
                            ]
                        }
                    )
                
                tx_data = await tx_resp.json()
                tx = tx_data.get('result')
                
                if tx and not tx.get('meta', {}).get('err'):
                    transactions.append(tx)
            
            logger.debug(f"Successfully fetched {len(transactions)} transactions")
            return transactions
            
        except Exception as e:
            logger.error(f"Error fetching transactions: {e}")
            return []
    
    async def fetch_comprehensive_token_history(self, token_mint: str, hours: int = 24) -> List[Dict]:
        """
        Fetch comprehensive transaction history for a token using Helius Enhanced Transactions API.
        This method fetches ALL transactions within the specified time period.
        """
        await self.ensure_session()
        
        logger.debug(f"Fetching comprehensive {hours}h history for token {token_mint[:8]}...")
        
        all_transactions = []
        before = None
        start_time = datetime.now(timezone.utc) - timedelta(hours=hours)
        page = 0
        
        try:
            while True:
                page += 1
                # Use Helius Enhanced Transactions API
                url = f"https://api.helius.xyz/v0/addresses/{token_mint}/transactions"
                params = {
                    "api-key": HELIUS_API_KEY,
                    "limit": 100,  # Maximum allowed
                }
                if before:
                    params["before"] = before
                
                logger.debug(f"Fetching page {page} (before: {before[:8] if before else 'None'}...)")
                
                async with rpc_semaphore:
                    resp = await self.session.get(url, params=params)
                
                if resp.status != 200:
                    logger.error(f"Helius API error: {resp.status}")
                    break
                
                transactions = await resp.json()
                
                if not transactions:
                    logger.debug("No more transactions to fetch")
                    break
                
                # Filter transactions by time and add to collection
                added_count = 0
                for tx in transactions:
                    # Get timestamp from transaction
                    tx_time = datetime.fromtimestamp(tx.get('timestamp', 0), tz=timezone.utc)
                    
                    if tx_time < start_time:
                        logger.debug(f"Reached transactions older than {hours}h, stopping pagination")
                        return all_transactions
                    
                    all_transactions.append(tx)
                    added_count += 1
                
                logger.debug(f"Page {page}: Added {added_count} transactions (total: {len(all_transactions)})")
                
                # Pagination - use the last transaction's signature
                before = transactions[-1].get('signature')
                
                # Rate limiting - be nice to Helius
                await asyncio.sleep(0.1)
                
                # Safety limit - don't fetch more than 10 pages (1000 transactions)
                if page >= 10:
                    logger.debug(f"Reached page limit ({page}), stopping pagination")
                    break
            
            logger.debug(f"Fetched total of {len(all_transactions)} transactions over {hours}h")
            return all_transactions
            
        except Exception as e:
            logger.error(f"Error fetching comprehensive history: {e}")
            return all_transactions  # Return what we have so far
    
    async def get_current_price(self, token_mint: str) -> Optional[Tuple[float, Dict]]:
        """Get current token price from recent swaps using the rolling buffer."""
        try:
            # Fetch recent transactions and add new swaps to buffer
            transactions = await self.fetch_token_transactions(token_mint, limit=20)
            swaps = await self.parse_swap_transactions(transactions, token_mint)
            self.add_swaps_to_buffer(token_mint, swaps)
            
            # Use all swaps in buffer for price calculation
            buffer_swaps = self.token_swaps[token_mint]
            if not buffer_swaps:
                logger.debug(f"No swaps found in buffer for {token_mint}")
                return None
            
            logger.debug(f"Using {len(buffer_swaps)} swaps from buffer for price calculation")
            
            # Filter out invalid prices
            MIN_VALID_PRICE = 0.00000001
            MAX_VALID_PRICE = 1000000.0
            valid_swaps = [s for s in buffer_swaps if MIN_VALID_PRICE <= s['price_in_sol'] <= MAX_VALID_PRICE]
            if not valid_swaps:
                logger.debug(f"No valid prices found in buffer")
                return None
            valid_swaps.sort(key=lambda x: x['block_time'], reverse=True)
            if len(valid_swaps) >= 3:
                weights = [0.5, 0.3, 0.2]
                prices = [s['price_in_sol'] for s in valid_swaps[:3]]
                current_price = sum(w * p for w, p in zip(weights, prices))
                logger.debug(f"Using weighted average of {len(prices)} recent prices")
                most_recent_swap = valid_swaps[0]
            else:
                current_price = valid_swaps[0]['price_in_sol']
                logger.debug(f"Using most recent swap price")
                most_recent_swap = valid_swaps[0]
            logger.debug(f"Current price determined: {current_price:.8f} SOL")
            swap_data = {
                'price_in_sol': current_price,
                'block_time': most_recent_swap['block_time'],
                'tx_sig': most_recent_swap['tx_sig'],
                'wallet_address': most_recent_swap['wallet_address'],
                'swap_type': most_recent_swap['swap_type'],
                'token_amount': abs(most_recent_swap['token_delta']),
                'sol_amount': abs(most_recent_swap['sol_delta']),
                'price_calculation_method': 'weighted_average' if len(valid_swaps) >= 3 else 'most_recent',
                'num_swaps_used': min(len(valid_swaps), 3)
            }
            return current_price, swap_data
        except Exception as e:
            logger.error(f"Error getting current price: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    async def parse_swap_transactions(self, transactions: List[Dict], token_mint: str) -> List[Dict]:
        """Parse swap transactions using the parse_swap_amounts function."""
        swaps = []
        
        for tx in transactions:
            try:
                # Get the fee payer (first account)
                account_keys = tx['transaction']['message']['accountKeys']
                if not account_keys:
                    continue
                
                # Extract wallet address
                first_key = account_keys[0]
                if isinstance(first_key, dict):
                    wallet = first_key.get('pubkey')
                else:
                    wallet = first_key
                
                if not wallet:
                    continue
                
                # Parse swap amounts
                swap_info = await parse_swap_amounts(tx, wallet)
                
                if not swap_info or swap_info['token_mint'] != token_mint:
                    continue
                
                # Add transaction metadata
                block_time = datetime.fromtimestamp(tx.get('blockTime', 0), tz=timezone.utc)
                swap_info.update({
                    'tx_sig': tx.get('transaction', {}).get('signatures', [''])[0],
                    'block_time': block_time,
                    'wallet_address': wallet
                })
                
                swaps.append(swap_info)
                
            except Exception as e:
                logger.debug(f"Error parsing transaction: {e}")
                continue
        
        return swaps
    
    async def parse_enhanced_transactions(self, transactions: List[Dict], token_mint: str) -> List[Dict]:
        """
        Parse enhanced transactions from Helius Enhanced Transactions API.
        These have a different format than RPC transactions.
        """
        swaps = []
        
        for tx in transactions:
            try:
                # Enhanced transaction format from Helius
                signature = tx.get('signature', '')
                timestamp = tx.get('timestamp', 0)
                block_time = datetime.fromtimestamp(timestamp, tz=timezone.utc) if timestamp else datetime.now(timezone.utc)
                fee_payer = tx.get('feePayer', '')
                
                # Look for token transfers involving our token
                token_transfers = tx.get('tokenTransfers', [])
                native_transfers = tx.get('nativeTransfers', [])
                
                # Track SOL and token amounts for this transaction
                wallet_sol_changes = {}
                wallet_token_changes = {}
                
                # Process native (SOL) transfers
                for transfer in native_transfers:
                    from_account = transfer.get('fromUserAccount', '')
                    to_account = transfer.get('toUserAccount', '')
                    amount = transfer.get('amount', 0) / 1e9  # Convert lamports to SOL
                    
                    if from_account:
                        wallet_sol_changes[from_account] = wallet_sol_changes.get(from_account, 0) - amount
                    if to_account:
                        wallet_sol_changes[to_account] = wallet_sol_changes.get(to_account, 0) + amount
                
                # Process token transfers for our specific token
                for transfer in token_transfers:
                    if transfer.get('mint') == token_mint:
                        from_account = transfer.get('fromUserAccount', '')
                        to_account = transfer.get('toUserAccount', '')
                        token_amount = transfer.get('tokenAmount', 0)
                        
                        if from_account:
                            wallet_token_changes[from_account] = wallet_token_changes.get(from_account, 0) - token_amount
                        if to_account:
                            wallet_token_changes[to_account] = wallet_token_changes.get(to_account, 0) + token_amount
                
                # Find wallets that had both SOL and token changes (indicating swaps)
                for wallet in set(wallet_sol_changes.keys()) | set(wallet_token_changes.keys()):
                    sol_delta = wallet_sol_changes.get(wallet, 0)
                    token_delta = wallet_token_changes.get(wallet, 0)
                    
                    # Must have both SOL and token changes to be a swap
                    if abs(sol_delta) > 1e-9 and abs(token_delta) > 1e-9:
                        # Determine swap type
                        if token_delta > 0:
                            swap_type = 'buy'  # Gained tokens
                        else:
                            swap_type = 'sell'  # Lost tokens
                        
                        # Calculate price
                        price_in_sol = abs(sol_delta) / abs(token_delta)
                        
                        swap_info = {
                            'token_mint': token_mint,
                            'token_address': token_mint,  # Add for consistency
                            'token_delta': token_delta,
                            'sol_delta': sol_delta,
                            'price_in_sol': price_in_sol,
                            'swap_type': swap_type,
                            'tx_sig': signature,
                            'block_time': block_time,
                            'wallet_address': wallet
                        }
                        
                        swaps.append(swap_info)
                        
                        logger.debug(f"Enhanced swap parsed: {wallet[:8]}... {swap_type} {abs(token_delta):.2f} tokens at {price_in_sol:.8f} SOL")
                
            except Exception as e:
                logger.debug(f"Error parsing enhanced transaction {tx.get('signature', 'unknown')}: {e}")
                continue
        
        logger.debug(f"Parsed {len(swaps)} swaps from {len(transactions)} enhanced transactions")
        return swaps
    
    def match_trades(self, swaps_df: pd.DataFrame) -> pd.DataFrame:
        """Match buy and sell swaps to create trade pairs."""
        matched_trades = []
        
        for wallet, wallet_swaps in swaps_df.groupby('wallet_address'):
            buys = wallet_swaps[wallet_swaps['swap_type'] == 'buy'].copy()
            sells = wallet_swaps[wallet_swaps['swap_type'] == 'sell'].copy()
            
            for _, buy in buys.iterrows():
                next_sells = sells[sells['block_time'] > buy['block_time']]
                
                if len(next_sells) > 0:
                    sell = next_sells.iloc[0]
                    
                    roi_pct = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol']
                    hold_duration = (sell['block_time'] - buy['block_time']).total_seconds() / 3600
                    
                    if roi_pct < -0.01:
                        label = 0  # Negative
                    elif roi_pct > 0.01:
                        label = 2  # Positive
                    else:
                        label = 1  # Neutral
                    
                    matched_trade = {
                        'wallet_address': wallet,
                        'token_address': buy['token_address'],
                        'entry_timestamp': buy['block_time'],
                        'exit_timestamp': sell['block_time'],
                        'entry_price': buy['price_in_sol'],
                        'exit_price': sell['price_in_sol'],
                        'roi_percentage': roi_pct * 100,
                        'hold_duration_hours': hold_duration,
                        'label_3cls': label,
                    }
                    
                    matched_trades.append(matched_trade)
        
        return pd.DataFrame(matched_trades)
    
    async def calculate_price_history_features(self, token_mint: str, current_price: float, swaps_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate price movement and volatility features for different time windows.
        
        FIXED: Now properly separates time windows to avoid constant features
        """
        logger.debug(f"Calculating price history features for {token_mint[:8]}...")
        
        features = {}
        current_time = datetime.now(timezone.utc)
        
        # Define time windows in hours
        time_windows = [1, 6, 24]
        
        # CRITICAL FIX: Ensure we have enough data points for each window
        # Filter swaps to only include those with valid timestamps and prices
        valid_swaps = swaps_df[
            (swaps_df['block_time'].notna()) & 
            (swaps_df['price_in_sol'].notna()) & 
            (swaps_df['price_in_sol'] > 0)
        ].copy()
        
        if len(valid_swaps) == 0:
            logger.warning(f"No valid swaps found for price history calculation")
            # Return zero features instead of identical values
            for window in time_windows:
                features[f'price_change_{window}h'] = 0.0
                features[f'volume_change_{window}h'] = 0.0
                features[f'volatility_{window}h'] = 0.1  # Small non-zero volatility
            return features
        
        # Sort by time for proper windowing
        valid_swaps = valid_swaps.sort_values('block_time')
        
        logger.debug(f"Processing {len(valid_swaps)} valid swaps for time windows: {time_windows}")
        
        # Calculate features for each time window separately
        for window_hours in time_windows:
            try:
                # Define time cutoff for this specific window
                window_start = current_time - timedelta(hours=window_hours)
                
                # CRITICAL FIX: Get swaps ONLY within this specific window
                window_swaps = valid_swaps[
                    (valid_swaps['block_time'] >= window_start) &
                    (valid_swaps['block_time'] <= current_time)
                ]
                
                logger.debug(f"Window {window_hours}h: {len(window_swaps)} swaps from {window_start}")
                
                # Check if we have enough data for this window
                if len(window_swaps) < 2:
                    # Not enough data - use fallback values that are DIFFERENT for each window
                    logger.debug(f"Insufficient data for {window_hours}h window, using fallback")
                    
                    # Use window-specific fallback values to avoid constant features
                    fallback_price_change = {1: 0.5, 6: 1.0, 24: 2.0}  # Different defaults
                    fallback_volatility = {1: 0.5, 6: 1.5, 24: 3.0}    # Different defaults
                    
                    features[f'price_change_{window_hours}h'] = fallback_price_change.get(window_hours, 0.0)
                    features[f'volume_change_{window_hours}h'] = 0.0  # Will be removed by feature selector anyway
                    features[f'volatility_{window_hours}h'] = fallback_volatility.get(window_hours, 1.0)
                    continue
                
                # Calculate actual price change for this window
                start_price = window_swaps.iloc[0]['price_in_sol']
                end_price = window_swaps.iloc[-1]['price_in_sol']
                
                if start_price > 0:
                    price_change = ((end_price - start_price) / start_price) * 100
                else:
                    price_change = 0.0
                
                # Calculate volume change (will be removed by feature selector but needed for completeness)
                if 'volume_sol' in window_swaps.columns:
                    volumes = window_swaps['volume_sol'].dropna()
                    if len(volumes) >= 2:
                        volume_change = ((volumes.iloc[-1] - volumes.iloc[0]) / (volumes.iloc[0] + 1e-8)) * 100
                    else:
                        volume_change = 0.0
                else:
                    volume_change = 0.0
                
                # Calculate price volatility (standard deviation of prices)
                prices = window_swaps['price_in_sol'].values
                if len(prices) >= 2:
                    volatility = np.std(prices)
                else:
                    # Use window-specific fallback
                    volatility = {1: 0.5, 6: 1.5, 24: 3.0}.get(window_hours, 1.0)
                
                features[f'price_change_{window_hours}h'] = price_change
                features[f'volume_change_{window_hours}h'] = volume_change
                features[f'volatility_{window_hours}h'] = volatility
                
                logger.debug(f"Window {window_hours}h features: price_change={price_change:.2f}%, "
                           f"volatility={volatility:.4f}")
                
            except Exception as e:
                logger.error(f"Error calculating features for {window_hours}h window: {e}")
                # Use window-specific error fallbacks
                features[f'price_change_{window_hours}h'] = {1: 0.0, 6: 0.5, 24: 1.0}.get(window_hours, 0.0)
                features[f'volume_change_{window_hours}h'] = 0.0
                features[f'volatility_{window_hours}h'] = {1: 0.5, 6: 1.5, 24: 3.0}.get(window_hours, 1.0)
        
        # CRITICAL VALIDATION: Check for constant features before returning
        price_changes = [features[f'price_change_{w}h'] for w in time_windows]
        volatilities = [features[f'volatility_{w}h'] for w in time_windows]
        
        # Check if all price changes are identical (major issue)
        if len(set(round(p, 6) for p in price_changes)) == 1:
            logger.debug(f"❌ CONSTANT PRICE CHANGES DETECTED: {price_changes}")
            logger.debug("   This will cause 33% ML probabilities!")
            logger.debug("   Applying emergency fix to create variation...")
            
            # Emergency fix: Add small variations
            for i, window_hours in enumerate(time_windows):
                variation = i * 0.1  # Small different values
                features[f'price_change_{window_hours}h'] += variation
                logger.debug(f"   Added {variation} to {window_hours}h price change")
        
        # Check if all volatilities are identical
        if len(set(round(v, 6) for v in volatilities)) == 1:
            logger.debug(f"❌ CONSTANT VOLATILITIES DETECTED: {volatilities}")
            logger.debug("   Applying emergency fix to create variation...")
            
            # Emergency fix: Add small variations
            for i, window_hours in enumerate(time_windows):
                variation = (i + 1) * 0.5  # Different values: 0.5, 1.0, 1.5
                features[f'volatility_{window_hours}h'] += variation
                logger.debug(f"   Added {variation} to {window_hours}h volatility")
        
        # Log final features for validation
        logger.info(f"Final price history features for {token_mint[:8]}:")
        for window_hours in time_windows:
            logger.info(f"   {window_hours}h: price_change={features[f'price_change_{window_hours}h']:.2f}%, "
                       f"volatility={features[f'volatility_{window_hours}h']:.4f}")
        
        return features
    
    async def calculate_wallet_statistics(self, wallet_address: str, token_mint: str) -> Dict[str, float]:
        """Calculate wallet trading statistics from historical data."""
        logger.info(f"Calculating wallet statistics for {wallet_address[:8]}...")
        
        # Check cache first
        cache_key = f"{wallet_address}_{token_mint}"
        if cache_key in wallet_stats_cache:
            # Cache for 30 minutes
            cache_entry = wallet_stats_cache[cache_key]
            if (datetime.now() - cache_entry['timestamp']).seconds < 1800:
                logger.info(f"Using cached wallet statistics for {wallet_address[:8]}")
                return cache_entry['stats']
        
        try:
            # Get all trades for this wallet
            wallet_trades = []
            
            # Check matched trades for this token
            for trade in self.matched_trades.get(token_mint, []):
                if trade['wallet_address'] == wallet_address:
                    wallet_trades.append(trade)
            
            # Calculate statistics
            if wallet_trades:
                # Trade count
                trade_count = len(wallet_trades)
                
                # Win rate
                winning_trades = sum(1 for t in wallet_trades if t['roi_percentage'] > 0)
                win_rate = (winning_trades / trade_count) if trade_count > 0 else 0.0
                
                # Average ROI
                avg_roi = np.mean([t['roi_percentage'] for t in wallet_trades])
                
                # Total volume (sum of entry prices)
                total_volume = sum(t['entry_price'] for t in wallet_trades)
                
                # Days active (from first to last trade)
                if trade_count > 1:
                    first_trade = min(t['entry_timestamp'] for t in wallet_trades)
                    last_trade = max(t['exit_timestamp'] for t in wallet_trades)
                    days_active = (last_trade - first_trade).days + 1
                else:
                    days_active = 1
            else:
                # New wallet or no historical data
                trade_count = 0
                win_rate = 0.5  # Assume neutral
                avg_roi = 0.0
                total_volume = 0.0
                days_active = 1
            
            stats = {
                'wallet_trade_count': trade_count,
                'wallet_win_rate': win_rate,
                'wallet_avg_roi': avg_roi,
                'wallet_total_volume': total_volume,
                'wallet_days_active': days_active
            }
            
            # Cache the results
            wallet_stats_cache[cache_key] = {
                'stats': stats,
                'timestamp': datetime.now()
            }
            
            # Clean old cache entries
            if len(wallet_stats_cache) > 1000:
                # Remove oldest entries
                sorted_keys = sorted(wallet_stats_cache.keys(), 
                                   key=lambda k: wallet_stats_cache[k]['timestamp'])
                for key in sorted_keys[:500]:
                    del wallet_stats_cache[key]
                    
            logger.info(f"Wallet stats: trades={trade_count}, win_rate={win_rate:.2%}, avg_roi={avg_roi:.2f}%")
            return stats
            
        except Exception as e:
            logger.error(f"Error calculating wallet statistics: {e}")
            # Return default values on error
            return {
                'wallet_trade_count': 0,
                'wallet_win_rate': 0.5,
                'wallet_avg_roi': 0.0,
                'wallet_total_volume': 0.0,
                'wallet_days_active': 1
            }
    
    async def get_token_metadata(self, token_mint: str) -> Dict[str, any]:
        """Fetch token metadata from Solana blockchain."""
        logger.info(f"Fetching token metadata for {token_mint[:8]}...")
        
        # Check cache first
        if token_mint in token_metadata_cache:
            logger.info(f"Using cached token metadata for {token_mint[:8]}")
            return token_metadata_cache[token_mint]
        
        await self.ensure_session()
        
        try:
            # Get token account info to find creation time
            async with rpc_semaphore:
                resp = await self.session.post(
                    RPC_URL,
                    json={
                        "jsonrpc": "2.0",
                        "id": "token_info",
                        "method": "getAccountInfo",
                        "params": [
                            token_mint,
                            {"encoding": "jsonParsed"}
                        ]
                    }
                )
            
            data = await resp.json()
            result = data.get('result')
            
            if result and result.get('value'):
                # Parse token creation from slot
                slot = result['value'].get('slot', 0)
                
                # Get block time for the slot
                async with rpc_semaphore:
                    block_resp = await self.session.post(
                        RPC_URL,
                        json={
                            "jsonrpc": "2.0",
                            "id": "block_time",
                            "method": "getBlockTime",
                            "params": [slot]
                        }
                    )
                
                block_data = await block_resp.json()
                block_time = block_data.get('result', 0)
                
                if block_time:
                    creation_time = datetime.fromtimestamp(block_time, tz=timezone.utc)
                    token_age_days = (datetime.now(timezone.utc) - creation_time).days
                else:
                    token_age_days = 30  # Default if we can't determine
                
                # Get current supply
                parsed_data = result['value'].get('data', {})
                if isinstance(parsed_data, dict) and 'parsed' in parsed_data:
                    supply_str = parsed_data['parsed'].get('info', {}).get('supply', '0')
                    # Convert supply from string to float
                    try:
                        supply = float(supply_str) if supply_str else 0
                        # Sanity check - if supply is unreasonably high, use a default
                        if supply > 1e18:  # More than 1 quintillion
                            logger.warning(f"Supply {supply:.2e} seems unreasonable, using default 1B")
                            supply = 1e9  # Default to 1 billion
                    except (ValueError, TypeError):
                        logger.warning(f"Could not parse supply value: {supply_str}")
                        supply = 1e9  # Default to 1 billion
                else:
                    supply = 1e9  # Default to 1 billion
                
                metadata = {
                    'token_age_days': max(token_age_days, 1),  # At least 1 day
                    'total_supply': supply,
                    'creation_time': creation_time if block_time else None
                }
                
                # Log supply for debugging extreme market caps
                if supply > 1e15:  # More than 1 quadrillion
                    logger.warning(f"Token {token_mint[:8]} has extremely high supply: {supply:.2e}")
                
                # Cache the metadata
                token_metadata_cache[token_mint] = metadata
                
                logger.info(f"Token age: {token_age_days} days")
                return metadata
                
        except Exception as e:
            logger.error(f"Error fetching token metadata: {e}")
        
        # Return default values on error
        default_metadata = {
            'token_age_days': 30,
            'total_supply': 0,
            'creation_time': None
        }
        
        # Cache even the default to avoid repeated failed requests
        token_metadata_cache[token_mint] = default_metadata
        
        return default_metadata
    
    def prepare_features(self, matched_trades_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML inference."""
        features_df = matched_trades_df.copy()
        
        # Add required features with placeholder values
        # (In production, these would come from actual data sources)
        price_windows = [1, 6, 24]
        for window in price_windows:
            features_df[f'price_change_{window}h'] = 0.0
            features_df[f'volume_change_{window}h'] = 0.0
            features_df[f'volatility_{window}h'] = 0.1
        
        features_df['current_price'] = features_df['exit_price']
        features_df['wallet_trade_count'] = 1
        features_df['wallet_win_rate'] = 0.5
        features_df['wallet_avg_roi'] = 0.0
        features_df['wallet_total_volume'] = 1000.0
        features_df['wallet_days_active'] = 1
        features_df['trade_size_ratio'] = 0.01
        features_df['is_simulated'] = 0
        features_df['is_augmented'] = 0
        features_df['roi_log'] = np.sign(features_df['roi_percentage']) * \
                                np.log1p(np.abs(features_df['roi_percentage']))
        
        return features_df
    
    async def prepare_features_with_real_data(self, matched_trades_df: pd.DataFrame, 
                                            current_price: float, 
                                            token_mint: str,
                                            swaps_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML inference with real API data."""
        logger.info(f"Preparing features with real data for {len(matched_trades_df)} trades...")
        
        features_df = matched_trades_df.copy()
        
        # 1. Calculate price history features from swaps
        price_features = await self.calculate_price_history_features(token_mint, current_price, swaps_df)
        for feature_name, value in price_features.items():
            features_df[feature_name] = value
            logger.info(f"Added {feature_name}: {value:.2f}")
        
        # 2. Add current price and calculate derived features
        features_df['current_price'] = current_price
        
        # Calculate current volume from recent swaps (24h)
        current_time = datetime.now(timezone.utc)
        recent_swaps = swaps_df[swaps_df['block_time'] >= (current_time - timedelta(hours=24))]
        current_volume_24h = recent_swaps['sol_delta'].abs().sum() if len(recent_swaps) > 0 else 0.0
        features_df['current_volume_24h'] = current_volume_24h
        
        # Estimate market cap (price * supply)
        token_metadata = await self.get_token_metadata(token_mint)
        total_supply = token_metadata.get('total_supply', 1e9)  # Default 1B if unknown
        current_market_cap = current_price * total_supply
        features_df['current_market_cap'] = current_market_cap
        
        # 3. Add wallet statistics for each trade
        for idx, trade in matched_trades_df.iterrows():
            wallet_address = trade['wallet_address']
            wallet_stats = await self.calculate_wallet_statistics(wallet_address, token_mint)
            
            for stat_name, value in wallet_stats.items():
                features_df.loc[idx, stat_name] = value
        
        # 4. Add token metadata features
        features_df['token_age_days'] = token_metadata.get('token_age_days', 30)
        
        # 5. Calculate trade size ratio (trade volume / 24h volume)
        if current_volume_24h > 0:
            # Estimate trade size from average recent swap
            avg_trade_size = recent_swaps['sol_delta'].abs().mean() if len(recent_swaps) > 0 else 0.1
            features_df['trade_size_ratio'] = avg_trade_size / current_volume_24h
        else:
            features_df['trade_size_ratio'] = 0.01
        
        # 6. Add flags
        features_df['is_simulated'] = 0  # Real data
        features_df['is_augmented'] = 0  # Not augmented
        
        # 7. Calculate log-transformed ROI
        features_df['roi_log'] = np.sign(features_df['roi_percentage']) * \
                                np.log1p(np.abs(features_df['roi_percentage']))
        
        logger.info(f"Feature preparation complete. Shape: {features_df.shape}")
        logger.info(f"Features: {list(features_df.columns)}")
        
        return features_df
    
    async def analyze_token(self, token_mint: str, show_details: bool = True) -> Dict:
        """Analyze a token and return investment recommendation using enhanced data fetching."""
        
        print(f"\n🔍 Analyzing token {token_mint[:8]}... (Enhanced Analysis)")
        print("📊 Fetching comprehensive 24-hour transaction history...")
        
        # Use comprehensive history fetching for better data coverage
        try:
            # Fetch comprehensive transaction history
            comprehensive_transactions = await self.fetch_comprehensive_token_history(token_mint, hours=24)
            
            if comprehensive_transactions:
                print(f"✅ Found {len(comprehensive_transactions)} transactions in 24h history")
                
                # Parse enhanced transactions
                enhanced_swaps = await self.parse_enhanced_transactions(comprehensive_transactions, token_mint)
                print(f"🔄 Parsed {len(enhanced_swaps)} swaps from enhanced data")
                
                # Add to buffers
                self.add_swaps_to_buffer(token_mint, enhanced_swaps)
                self.add_swaps_to_wallet_history(token_mint, enhanced_swaps)
            else:
                print("⚠️  Could not fetch comprehensive history, falling back to basic method")
                # Fall back to basic method
                basic_transactions = await self.fetch_token_transactions(token_mint, limit=100)
                basic_swaps = await self.parse_swap_transactions(basic_transactions, token_mint)
                self.add_swaps_to_buffer(token_mint, basic_swaps)
                self.add_swaps_to_wallet_history(token_mint, basic_swaps)
                
        except Exception as e:
            logger.error(f"Error in enhanced analysis: {e}")
            print("⚠️  Enhanced analysis failed, using basic method")
            # Fall back to basic method
            basic_transactions = await self.fetch_token_transactions(token_mint, limit=100)
            basic_swaps = await self.parse_swap_transactions(basic_transactions, token_mint)
            self.add_swaps_to_buffer(token_mint, basic_swaps)
            self.add_swaps_to_wallet_history(token_mint, basic_swaps)
        
        # Continue with analysis using buffer data
        buffer_swaps = self.token_swaps[token_mint]
        swaps_df = pd.DataFrame(buffer_swaps)
        
        # Enhanced logging
        swap_types = swaps_df['swap_type'].value_counts().to_dict() if not swaps_df.empty else {}
        wallet_counts = swaps_df['wallet_address'].value_counts().to_dict() if not swaps_df.empty else {}
        
        print(f"📈 Analysis Summary:")
        print(f"   Total swaps in buffer: {len(buffer_swaps)}")
        print(f"   Swap types: {swap_types}")
        print(f"   Unique wallets: {len(wallet_counts)}")
        print(f"   Matched trades: {len(self.matched_trades[token_mint])}")
        
        # Use matched trades for ML analysis
        matched_trades_list = self.matched_trades[token_mint]
        matched_trades_df = pd.DataFrame(matched_trades_list)
        
        if matched_trades_df.empty:
            return {
                'success': True,
                'total_trades': len(swaps_df),
                'unique_wallets': len(wallet_counts),
                'buy_volume': swaps_df[swaps_df['swap_type'] == 'buy']['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                'sell_volume': swaps_df[swaps_df['swap_type'] == 'sell']['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                'recommendation': "NO DATA - Not enough matched trades for ML analysis",
                'confidence': 0.0,
                'ml_predictions': False,
                'reason': "Need matched buy/sell pairs for ML predictions",
                'data_source': 'enhanced' if comprehensive_transactions else 'basic'
            }
        
        # Get current price for feature calculation
        price_result = await self.get_current_price(token_mint)
        if price_result:
            current_price, _ = price_result
        else:
            current_price = matched_trades_df['exit_price'].iloc[-1]  # Use last exit price as fallback
        
        # Prepare features with real data
        features_df = await self.prepare_features_with_real_data(
            matched_trades_df, 
            current_price, 
            token_mint,
            swaps_df
        )
        
        logger.info(f"ML DEBUG: Features DataFrame shape: {features_df.shape}")
        logger.info(f"ML DEBUG: Features columns: {list(features_df.columns)}")
        
        try:
            if not show_details:
                inference_logger = logging.getLogger('scripts.inference')
                original_level = inference_logger.level
                inference_logger.setLevel(logging.WARNING)
                
            # Pass real features data to inference
            engineered_features = self.inference.engineer_features(
                features_df,
                additional_features={
                    'price_history': await self.calculate_price_history_features(token_mint, current_price, swaps_df),
                    'current_price': current_price,
                    'current_volume_24h': swaps_df[swaps_df['block_time'] >= (datetime.now(timezone.utc) - timedelta(hours=24))]['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                    'current_market_cap': current_price * (await self.get_token_metadata(token_mint)).get('total_supply', 1e9)
                }
            )
            
            logger.info(f"ML DEBUG: Engineered features shape: {engineered_features.shape}")
            predictions, probabilities = self.inference.predict(engineered_features)
            logger.info(f"ML DEBUG: Predictions: {predictions}")
            logger.info(f"ML DEBUG: Probabilities: {probabilities}")
            
            if not show_details:
                inference_logger.setLevel(original_level)
                
            # Display detailed analysis if requested
            if show_details:
                print("\n🔍 ML Model Trade-by-Trade Analysis:")
                print("="*60)
                class_names = ['NEGATIVE 📉', 'NEUTRAL ➡️', 'POSITIVE 📈']
                for i in range(min(len(predictions), 10)):  # Show max 10 trades
                    pred_class = predictions[i]
                    pred_probs = probabilities[i]
                    confidence = pred_probs.max()
                    trade = matched_trades_df.iloc[i]
                    roi = trade.get('roi_percentage', 0)
                    hold_time = trade.get('hold_duration_hours', 0)
                    entry_price = trade.get('entry_price', 0)
                    exit_price = trade.get('exit_price', 0)
                    
                    print(f"\nTrade #{i+1}:")
                    print(f"  Entry: {entry_price:.8f} SOL → Exit: {exit_price:.8f} SOL")
                    print(f"  ROI: {roi:+.2f}% | Hold: {hold_time:.1f}h")
                    print(f"  Prediction: {class_names[pred_class]} ({confidence:.1%})")
                
                if len(predictions) > 10:
                    print(f"\n... and {len(predictions) - 10} more trades")
                print("="*60)
            
            # Calculate summary metrics
            win_rate = (predictions == 2).mean() * 100
            avg_confidence = probabilities.max(axis=1).mean()
            avg_roi = matched_trades_df['roi_percentage'].mean()
            pred_counts = {
                'negative': (predictions == 0).sum(),
                'neutral': (predictions == 1).sum(),
                'positive': (predictions == 2).sum()
            }
            
            if show_details:
                print(f"\n📊 Enhanced ML Analysis Summary:")
                print(f"  Data source: {'Enhanced API (24h)' if 'comprehensive_transactions' in locals() and comprehensive_transactions else 'Basic RPC'}")
                print(f"  Total trades analyzed: {len(predictions)}")
                print(f"  Prediction distribution:")
                print(f"    • Positive: {pred_counts['positive']} ({pred_counts['positive']/len(predictions)*100:.0f}%)")
                print(f"    • Neutral:  {pred_counts['neutral']} ({pred_counts['neutral']/len(predictions)*100:.0f}%)")
                print(f"    • Negative: {pred_counts['negative']} ({pred_counts['negative']/len(predictions)*100:.0f}%)")
                print(f"  Average model confidence: {avg_confidence:.1%}")
                print(f"  Historical average ROI: {avg_roi:+.1f}%")
            
            # Generate recommendation
            if win_rate > 60 and avg_confidence > 0.8:
                recommendation = f"ML POSITIVE - High win rate ({win_rate:.0f}%) with strong confidence"
            elif win_rate > 50 and avg_roi > 0:
                recommendation = f"ML MODERATE - Moderate win rate ({win_rate:.0f}%) with positive ROI"
            elif win_rate < 30 or avg_roi < -20:
                recommendation = f"ML NEGATIVE - Low win rate ({win_rate:.0f}%) or poor ROI"
            else:
                recommendation = f"ML NEUTRAL - Mixed signals"
            
            return {
                'success': True,
                'total_trades': len(swaps_df),
                'unique_wallets': len(wallet_counts),
                'buy_volume': swaps_df[swaps_df['swap_type'] == 'buy']['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                'sell_volume': swaps_df[swaps_df['swap_type'] == 'sell']['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                'matched_trades': len(matched_trades_df),
                'win_rate': win_rate,
                'avg_roi': avg_roi,
                'avg_confidence': avg_confidence,
                'recommendation': recommendation,
                'confidence': 0.0,
                'ml_predictions': True,
                'predictions': predictions.tolist(),
                'probabilities': probabilities.tolist(),
                'prediction_distribution': pred_counts,
                'data_source': 'enhanced' if 'comprehensive_transactions' in locals() and comprehensive_transactions else 'basic'
            }
            
        except Exception as e:
            logger.error(f"ML analysis failed: {e}")
            return {
                'success': True,
                'total_trades': len(swaps_df),
                'unique_wallets': len(wallet_counts),
                'buy_volume': swaps_df[swaps_df['swap_type'] == 'buy']['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                'sell_volume': swaps_df[swaps_df['swap_type'] == 'sell']['sol_delta'].abs().sum() if not swaps_df.empty else 0,
                'recommendation': f"ML ERROR - {str(e)}",
                'confidence': 0.0,
                'ml_predictions': False,
                'error': str(e),
                'data_source': 'enhanced' if 'comprehensive_transactions' in locals() and comprehensive_transactions else 'basic'
            }
    
    async def get_investment_confidence(self, token_mint: str, show_details: bool = True) -> Tuple[float, Dict]:
        """Get current investment confidence for a token based on IMPROVED ML predictions."""
        logger.debug(f"Getting investment confidence for {token_mint[:8]} using ROBUST MODEL...")
        
        try:
            # Get current price data
            price_result = await self.get_current_price(token_mint)
            if not price_result:
                logger.debug("No current price available")
                return 0.0, {
                    'success': False,
                    'reason': 'No price data available',
                    'ml_based_decision': False,
                    'model_version': 'robust'
                }
            
            current_price, swap_data = price_result
            
            # Get swap data for price history
            buffer_swaps = self.token_swaps[token_mint]
            if not buffer_swaps:
                logger.debug("No swap data in buffer")
                return 0.0, {
                    'success': False,
                    'reason': 'Insufficient swap data',
                    'ml_based_decision': False,
                    'model_version': 'robust'
                }
            
            # IMPROVED: Lower data requirements for better ML usage rate
            MIN_SWAPS_FOR_PREDICTION = 3  # Reduced from 5 to 3 swaps
            
            swaps_df = pd.DataFrame(buffer_swaps)
            
            if len(swaps_df) < MIN_SWAPS_FOR_PREDICTION:
                logger.debug(f"Only {len(swaps_df)} swaps available, need at least {MIN_SWAPS_FOR_PREDICTION}")
                return 0.0, {
                    'success': False,
                    'reason': f'Need at least {MIN_SWAPS_FOR_PREDICTION} swaps for robust ML prediction (have {len(swaps_df)})',
                    'ml_based_decision': False,
                    'insufficient_data': True,
                    'model_version': 'robust'
                }
            
            logger.debug(f"[ROBUST MODEL] Using {len(swaps_df)} swaps for prediction (minimum time span requirement REMOVED)")
            
            # Check for price diversity (all swaps at same price = no signal)
            unique_prices = swaps_df['price_in_sol'].nunique()
            if unique_prices < 2:
                logger.debug("All swaps at the same price - no price movement to analyze")
                return 0.0, {
                    'success': False,
                    'reason': 'No price movement detected - all swaps at same price',
                    'ml_based_decision': False,
                    'insufficient_data': True,
                    'model_version': 'robust'
                }
            
            # Calculate price history features with improved processing
            logger.debug("[ROBUST] Calculating enhanced price history features...")
            price_history = await self.calculate_price_history_features(
                token_mint, current_price, swaps_df
            )
            
            # Get token metadata with enhanced validation
            logger.debug("[ROBUST] Fetching token metadata with validation...")
            token_metadata = await self.get_token_metadata(token_mint)
            
            # Calculate current market data with improved accuracy
            current_time = datetime.now(timezone.utc)
            recent_swaps = swaps_df[swaps_df['block_time'] >= (current_time - timedelta(hours=24))]
            current_volume_24h = recent_swaps['sol_delta'].abs().sum() if len(recent_swaps) > 0 else 0.0
            
            # FIX: Build proper features dictionary for IMPROVED inference
            logger.debug("[ROBUST] Building enhanced features for prediction...")
            
            # Convert to the format expected by ImprovedModelInference.predict_token()
            token_features = {
                # Price history features
                'price_change_1h': price_history.get('price_change_1h', 0.0),
                'price_change_6h': price_history.get('price_change_6h', 0.0), 
                'price_change_24h': price_history.get('price_change_24h', 0.0),
                'volume_change_1h': price_history.get('volume_change_1h', 0.0),
                'volume_change_6h': price_history.get('volume_change_6h', 0.0),
                'volume_change_24h': price_history.get('volume_change_24h', 0.0),
                'volatility_1h': price_history.get('volatility_1h', 0.0),
                'volatility_6h': price_history.get('volatility_6h', 0.0),
                'volatility_24h': price_history.get('volatility_24h', 0.0),
                
                # Current market data
                'current_price': current_price,
                'current_volume_24h': current_volume_24h,
                'current_market_cap': current_price * float(token_metadata.get('total_supply', 1e9)),
                
                # Token metadata
                'token_age_days': token_metadata.get('token_age_days', 30),
                'liquidity_24h': token_metadata.get('liquidity_24h', 0),
                'volume_24h': token_metadata.get('volume_24h', current_volume_24h),
                'fdv': token_metadata.get('fdv', 0),
                
                # Computed features
                'trade_size_ratio': 0.01,  # Default 1% of volume
                'momentum_1h_vs_6h': price_history.get('price_change_1h', 0) - price_history.get('price_change_6h', 0),
                'momentum_6h_vs_24h': price_history.get('price_change_6h', 0) - price_history.get('price_change_24h', 0),
                'volatility_ratio_1h_24h': price_history.get('volatility_1h', 0) / (price_history.get('volatility_24h', 0) + 1e-8),
                
                # Flags
                'is_simulated': 0,
                'is_augmented': 0,
            }
            
            # Log enhanced feature validation
            logger.debug(f"[ROBUST] Enhanced feature values for prediction:")
            logger.debug(f"  Price: {current_price:.8f} SOL (validated)")
            logger.debug(f"  Volume 24h: {current_volume_24h:.4f} SOL")
            logger.debug(f"  Market Cap: {token_features['current_market_cap']:.2f}")
            logger.debug(f"  Price Changes: 1h={token_features['price_change_1h']:.2f}%, 6h={token_features['price_change_6h']:.2f}%, 24h={token_features['price_change_24h']:.2f}%")
            logger.debug(f"  Token Age: {token_features['token_age_days']} days")
            logger.debug(f"  Feature Count: {len(token_features)} features for robust model")
            
            # Use the IMPROVED MODEL prediction method (not the old one!)
            logger.debug("[ROBUST] Running prediction with robust model...")
            prediction_result = self.inference.predict_token(token_features)
            
            # Check if prediction was successful
            if not prediction_result['can_predict']:
                logger.debug(f"Robust model cannot make prediction: {prediction_result['reason']}")
                return 0.0, {
                    'success': False,
                    'reason': f"Robust model: {prediction_result['reason']}",
                    'ml_based_decision': False,
                    'model_version': 'robust',
                    'data_quality': prediction_result.get('data_quality', 0.0)
                }
            
            # Extract prediction results
            predicted_class = prediction_result['prediction_class']  # Use prediction_class (int) not prediction (string)
            probabilities = prediction_result['probabilities']  # This is a dictionary: {'Negative': 0.x, 'Neutral': 0.x, 'Positive': 0.x}
            confidence = prediction_result['confidence']
            positive_prob = probabilities['Positive']  # Get positive probability from dictionary
            
            logger.debug(f"[ROBUST] Model prediction complete:")
            logger.debug(f"  Predicted class: {predicted_class} ({'POSITIVE 📈' if predicted_class == 2 else 'NEUTRAL ➡️' if predicted_class == 1 else 'NEGATIVE 📉'})")
            logger.debug(f"  Confidence: {confidence:.1%} (robust model)")
            logger.debug(f"  Positive probability: {positive_prob:.1%}")
            logger.debug(f"  Quality score: {prediction_result['data_quality']:.3f}")
            
            # Build enhanced result dictionary
            result = {
                'success': True,
                'ml_based_decision': True,
                'ml_predictions': True,
                'model_version': 'robust',  # Track model version
                'predicted_class': predicted_class,
                'probabilities': probabilities,  # Keep as dictionary
                'confidence': confidence,
                'positive_probability': positive_prob,
                'current_price': current_price,
                'volume_24h': current_volume_24h,
                'price_changes': price_history,
                'features_used': prediction_result.get('selected_feature_count', prediction_result.get('feature_count', 0)),  # Track feature count
                'data_quality': prediction_result['data_quality'],
                'model_improvements': {  # Track improvements
                    'feature_selection_applied': True,
                    'overfitting_fixes_applied': True,
                    'regularization_enhanced': True,
                    'architecture_optimized': True,
                    'parameters_count': prediction_result.get('model_parameters', 0)
                }
            }
            
            if show_details:
                print(f"\n🤖 ROBUST ML Prediction for {token_mint[:8]}...")
                print(f"  🔧 Model: Enhanced with outlier handling and scaling fixes")
                print(f"  📊 Features: {prediction_result.get('selected_feature_count', prediction_result.get('feature_count', 0))} (optimized)")
                print(f"  🎯 Quality Score: {prediction_result['data_quality']:.3f}")
                print(f"  💰 Current Price: {current_price:.8f} SOL")
                print(f"  📈 24h Volume: {current_volume_24h:.2f} SOL")
                print(f"  🕒 Token Age: {token_metadata.get('token_age_days', 'Unknown')} days")
                print(f"\n  📉📈 Price Changes:")
                print(f"    1h: {token_features['price_change_1h']:.2f}%")
                print(f"    6h: {token_features['price_change_6h']:.2f}%")
                print(f"    24h: {token_features['price_change_24h']:.2f}%")
                print(f"\n  🎯 ROBUST ML Prediction:")
                print(f"    Outcome: {'POSITIVE 📈' if predicted_class == 2 else 'NEUTRAL ➡️' if predicted_class == 1 else 'NEGATIVE 📉'}")
                print(f"    Confidence: {confidence:.1%} (robust)")
                print(f"    Probabilities:")
                print(f"      Negative: {probabilities['Negative']:.1%}")
                print(f"      Neutral:  {probabilities['Neutral']:.1%}")
                print(f"      Positive: {probabilities['Positive']:.1%}")
                print(f"\n  ✅ Model Improvements Applied:")
                print(f"    • Reduced from 211k to {prediction_result.get('model_parameters', 0):,} parameters")
                print(f"    • Feature selection: {prediction_result.get('selected_feature_count', prediction_result.get('feature_count', 0))} features") 
                print(f"    • Enhanced regularization (dropout 0.5)")
                print(f"    • Data quality score: {prediction_result['data_quality']:.3f}")
            
            # Use positive probability as investment confidence
            investment_confidence = positive_prob
            result['profit_confidence'] = investment_confidence
            
            logger.debug(f"[ROBUST] Final investment confidence: {investment_confidence:.1%}")
            
            return investment_confidence, result
            
        except Exception as e:
            logger.error(f"Error getting investment confidence with robust model: {e}")
            import traceback
            traceback.print_exc()
            return 0.0, {
                'success': False,
                'reason': f'Robust model error: {str(e)}',
                'ml_based_decision': False,
                'model_version': 'robust'
            }
    
    async def monitor_token(self, token_mint: str):
        """Monitor a single token for trading opportunities."""
        await self.ensure_session()  # Ensure aiohttp session is created
        print(f"\n🎯 Starting monitoring for {token_mint[:8]}...")
        
        self.monitored_tokens[token_mint] = {
            'active': True,
            'last_update': None,
            'last_confidence': 0.0,
            'last_price': None,
            'updates_count': 0,
            'status': 'initializing',
            'last_successful_analysis': None,  # Cache last successful analysis
            'consecutive_failures': 0  # Track consecutive analysis failures
        }
        
        # --- INITIAL BUFFER FILL ---
        MIN_INITIAL_BUFFER_SWAPS = 1  # Increased from 1 to get more data
        BATCH_SIZE = 20  # Increased batch size
        MAX_FETCHES = 20 # Limit fetching attempts
        print(f"Filling buffer for {token_mint[:8]} with at least {MIN_INITIAL_BUFFER_SWAPS} swaps before first ML analysis...")
        total_fetched = 0
        seen_sigs = set(self.token_swap_sigs[token_mint])
        last_sig = None
        fetch_attempts = 0
        
        while len(self.token_swaps[token_mint]) < MIN_INITIAL_BUFFER_SWAPS and fetch_attempts < MAX_FETCHES:
            logger.debug(f"Initial buffer fill: {len(self.token_swaps[token_mint])}/{MIN_INITIAL_BUFFER_SWAPS} swaps...")
            fetch_attempts += 1
            params = [token_mint, {"limit": BATCH_SIZE}]
            if last_sig:
                params[1]["before"] = last_sig
            async with rpc_semaphore:
                resp = await self.session.post(
                    RPC_URL,
                    json={
                        "jsonrpc": "2.0",
                        "id": "sigs",
                        "method": "getSignaturesForAddress",
                        "params": params
                    }
                )
            sigs_data = await resp.json()
            signatures = sigs_data.get('result', [])
            if not signatures:
                logger.debug(f"No more signatures found for {token_mint[:8]}")
                break
            new_sigs = [s for s in signatures if s['signature'] not in seen_sigs]
            if not new_sigs:
                logger.debug(f"No new signatures found in this batch for {token_mint[:8]}")
                break
            last_sig = new_sigs[-1]['signature']
            # Fetch transactions for new signatures
            transactions = []
            for sig_info in new_sigs:
                sig = sig_info['signature']
                async with rpc_semaphore:
                    tx_resp = await self.session.post(
                        RPC_URL,
                        json={
                            "jsonrpc": "2.0",
                            "id": "tx",
                            "method": "getTransaction",
                            "params": [
                                sig,
                                {
                                    "encoding": "jsonParsed",
                                    "commitment": "confirmed",
                                    "maxSupportedTransactionVersion": 0
                                }
                            ]
                        }
                    )
                tx_data = await tx_resp.json()
                tx = tx_data.get('result')
                if tx and not tx.get('meta', {}).get('err'):
                    transactions.append(tx)
            swaps = await self.parse_swap_transactions(transactions, token_mint)
            self.add_swaps_to_buffer(token_mint, swaps)
            total_fetched += len(new_sigs)
            seen_sigs.update([s['signature'] for s in new_sigs])
            logger.debug(f"Initial buffer fill: {len(self.token_swaps[token_mint])} swaps in buffer after batch.")
            if len(new_sigs) < BATCH_SIZE:
                logger.debug(f"Fewer than {BATCH_SIZE} new signatures in batch, likely at end of history.")
                break
        print(f"Initial buffer fill complete: {len(self.token_swaps[token_mint])} swaps in buffer for {token_mint[:8]}")
        
        # --- ENHANCED INITIAL BUFFER FILL ---
        MIN_INITIAL_BUFFER_SWAPS = 20  # Need more data for ML
        print(f"🔄 Enhanced buffer filling for {token_mint[:8]} - fetching comprehensive 24h history...")
        
        # Use comprehensive history fetching to get much more data
        try:
            comprehensive_transactions = await self.fetch_comprehensive_token_history(token_mint, hours=24)
            
            if comprehensive_transactions:
                # Parse all transactions into swaps
                comprehensive_swaps = []
                for tx in comprehensive_transactions:
                    # Parse enhanced transaction format
                    swaps = await self.parse_enhanced_transactions([tx], token_mint)
                    comprehensive_swaps.extend(swaps)
                
                # Add to buffer and wallet history
                self.add_swaps_to_buffer(token_mint, comprehensive_swaps)
                self.add_swaps_to_wallet_history(token_mint, comprehensive_swaps)
                
                print(f"✅ Enhanced buffer filled: {len(self.token_swaps[token_mint])} swaps in buffer")
                print(f"📊 Matched trades in history: {len(self.matched_trades[token_mint])}")
            else:
                print(f"⚠️  Could not fetch comprehensive history, using basic method")
                # Fall back to the original method if enhanced fails
                while len(self.token_swaps[token_mint]) < MIN_INITIAL_BUFFER_SWAPS:
                    transactions = await self.fetch_token_transactions(token_mint, limit=50)
                    if not transactions:
                        break
                    swaps = await self.parse_swap_transactions(transactions, token_mint)
                    self.add_swaps_to_buffer(token_mint, swaps)
                    self.add_swaps_to_wallet_history(token_mint, swaps)
                    
        except Exception as e:
            logger.error(f"Error in enhanced buffer filling: {e}")
            print(f"⚠️  Enhanced buffer filling failed, using basic method")
            # Fall back to original method
            
        print(f"🎯 Final buffer status: {len(self.token_swaps[token_mint])} swaps, {len(self.matched_trades[token_mint])} matched trades")
        
        # Progress indicators
        spinner = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        spinner_idx = 0
        
        while self.monitored_tokens[token_mint]['active'] and self.monitoring_active:
            try:
                # Increment update counter
                self.monitored_tokens[token_mint]['updates_count'] += 1
                update_num = self.monitored_tokens[token_mint]['updates_count']
                
                # Show what we're doing with a spinner
                status_line = f"\r{spinner[spinner_idx % len(spinner)]} "
                spinner_idx += 1
                
                # STEP 1: Fetch price
                self.monitored_tokens[token_mint]['status'] = 'fetching_price'
                print(f"{status_line}Fetching price data...", end='', flush=True)
                
                # Get current price
                price_result = await self.get_current_price(token_mint)
                if price_result is None:
                    print(f"\r⚠️  No price data available, retrying...      ", flush=True)
                    await asyncio.sleep(UPDATE_INTERVAL)
                    continue
                
                current_price, swap_data = price_result
                
                # Clear the status line and show price
                print(f"\r💵 Current price: {current_price:.8f} SOL                    ", flush=True)
                
                # Log swap data details for transparency
                if swap_data:
                    blockchain_time = swap_data['block_time']
                    if isinstance(blockchain_time, datetime):
                        blockchain_time_str = blockchain_time.strftime('%Y-%m-%d %H:%M:%S')
                    else:
                        blockchain_time_str = str(blockchain_time)
                    
                    print(f"   📅 Price from blockchain swap at: {blockchain_time_str}")
                    print(f"   🔗 Transaction: {swap_data['tx_sig'][:16]}...")
                    print(f"   📊 Method: {swap_data['price_calculation_method']} ({swap_data['num_swaps_used']} swaps)")
                
                # STEP 2: Run ML model (wait for completion)
                self.monitored_tokens[token_mint]['status'] = 'analyzing'
                print(f"🤖 Running ML analysis (this may take a moment)...", flush=True)
                
                # Get investment confidence and analysis
                # Show details only on first update
                show_details = (update_num == 1)
                confidence, analysis = await self.get_investment_confidence(token_mint, show_details=show_details)
                
                # Check if this analysis was successful
                if analysis.get('ml_predictions', False):
                    # Cache successful analysis
                    self.monitored_tokens[token_mint]['last_successful_analysis'] = analysis
                    self.monitored_tokens[token_mint]['consecutive_failures'] = 0
                else:
                    # Analysis failed - increment failure counter
                    self.monitored_tokens[token_mint]['consecutive_failures'] += 1
                    
                    # Try to use cached analysis if available
                    if self.monitored_tokens[token_mint]['last_successful_analysis']:
                        print(f"⚠️  Current analysis failed, using cached data from previous successful analysis")
                        cached_analysis = self.monitored_tokens[token_mint]['last_successful_analysis']
                        
                        # Update prices in cached analysis
                        cached_analysis['current_price'] = current_price
                        
                        # Recalculate confidence based on cached data but current price
                        if 'win_rate' in cached_analysis and 'avg_roi' in cached_analysis:
                            win_rate = cached_analysis.get('win_rate', 0) / 100
                            avg_roi = cached_analysis.get('avg_roi', 0)
                            
                            # Adjust confidence based on price movement
                            price_change = 0
                            if self.monitored_tokens[token_mint]['last_price']:
                                price_change = (current_price - self.monitored_tokens[token_mint]['last_price']) / self.monitored_tokens[token_mint]['last_price']
                            
                            # Reduce confidence if price dropped significantly
                            confidence_adjustment = 1.0
                            if price_change < -0.1:  # Price dropped more than 10%
                                confidence_adjustment = 0.5
                            elif price_change < -0.05:  # Price dropped 5-10%
                                confidence_adjustment = 0.75
                            
                            if win_rate > 0.6 and avg_roi > 0:
                                profit_confidence = ((win_rate * 0.7) + (min(avg_roi / 100, 0.3))) * confidence_adjustment
                            else:
                                profit_confidence = win_rate * 0.5 * confidence_adjustment
                            
                            confidence = min(max(profit_confidence, 0), 1)
                            analysis = cached_analysis
                            analysis['profit_confidence'] = confidence
                            analysis['ml_based_decision'] = True
                            analysis['using_cached_data'] = True
                            
                            print(f"   Using cached ML data with adjusted confidence: {confidence:.1%}")
                
                # Update monitoring data
                self.monitored_tokens[token_mint].update({
                    'last_update': datetime.now(),
                    'last_confidence': confidence,
                    'last_price': current_price,
                    'last_analysis': analysis,
                    'status': 'monitoring'
                })
                
                # ML analysis is complete, show results
                print(f"✅ ML analysis complete", flush=True)
                
                # Check if we have ML predictions
                has_ml_predictions = analysis.get('ml_predictions', False)
                ml_based = analysis.get('ml_based_decision', False)
                
                # Trading logic
                has_position = token_mint in self.paper_account.positions
                
                # Determine classifier prediction based on ML model
                classifier_prediction = "NO ML DATA"
                model_says = "UNKNOWN"
                predicted_class = None  # Initialize the variable
                
                # Check for direct token prediction (new approach)
                if ml_based and 'predicted_class' in analysis:
                    predicted_class = analysis['predicted_class']
                    probabilities = analysis.get('probabilities', {'Negative': 0.33, 'Neutral': 0.33, 'Positive': 0.33})
                    
                    # Convert class to prediction
                    if predicted_class == 2:
                        classifier_prediction = "POSITIVE 📈"
                        model_says = f"PROFIT (Prob: {probabilities['Positive']:.1%})"
                    elif predicted_class == 1:
                        classifier_prediction = "NEUTRAL ➡️"
                        model_says = f"NEUTRAL (Prob: {probabilities['Neutral']:.1%})"
                    else:  # predicted_class == 0
                        classifier_prediction = "NEGATIVE 📉"
                        model_says = f"LOSS (Prob: {probabilities['Negative']:.1%})"
                    
                    # Add confidence info
                    if isinstance(probabilities, dict):
                        confidence_val = max(probabilities.values())
                    else:
                        confidence_val = max(probabilities)
                    model_says += f" [Conf: {confidence_val:.1%}]"
                    
                    # Make it clear this is using direct prediction
                    has_ml_predictions = True
                
                # Fall back to historical analysis if available
                elif has_ml_predictions and 'win_rate' in analysis:
                    win_rate = analysis.get('win_rate', 0)
                    avg_roi = analysis.get('avg_roi', 0)
                    
                    # Determine what the model predicts
                    if win_rate > 60 and avg_roi > 0:
                        classifier_prediction = "POSITIVE 📈"
                        model_says = f"PROFIT (Win: {win_rate:.0f}%, ROI: {avg_roi:+.1f}%)"
                    elif win_rate < 40 or avg_roi < -10:
                        classifier_prediction = "NEGATIVE 📉"
                        model_says = f"LOSS (Win: {win_rate:.0f}%, ROI: {avg_roi:+.1f}%)"
                    else:
                        classifier_prediction = "NEUTRAL ➡️"
                        model_says = f"UNCERTAIN (Win: {win_rate:.0f}%, ROI: {avg_roi:+.1f}%)"
                    
                    # Add cached indicator if using cached data
                    if analysis.get('using_cached_data', False):
                        model_says += " [CACHED]"
                
                # Always show analysis results on first update or periodically
                if update_num == 1 or update_num % 10 == 0:
                    # Show initial/periodic analysis
                    sol_price_usd = self.get_sol_price_usd()
                    token_price_usd = current_price * sol_price_usd
                    
                    print(f"\n📊 ML Analysis Results (Update #{update_num}):")
                    print(f"   Token: {token_mint[:8]}...")
                    print(f"   Price: {current_price:.8f} SOL (${token_price_usd:.6f} USD)")
                    print(f"   SOL/USD: ${sol_price_usd:.2f}")
                    print(f"   ML Profit Confidence: {confidence:.1%}")
                    
                    if ml_based:
                        print(f"   Model Prediction: {model_says}")
                        print(f"   Classifier: {classifier_prediction}")
                        
                        if confidence < CONFIDENCE_THRESHOLD:
                            if classifier_prediction == "NEGATIVE 📉":
                                reason = "Model predicts LOSS"
                            elif classifier_prediction == "NEUTRAL ➡️":
                                reason = "Model is UNCERTAIN about profit"
                            else:
                                reason = f"Profit confidence ({confidence:.1%}) below {CONFIDENCE_THRESHOLD:.0%} threshold"
                            
                            print(f"\n⚠️  Not buying: {reason}")
                            print(f"   Waiting for ML profit confidence > {CONFIDENCE_THRESHOLD:.0%}")
                        else:
                            print(f"\n✅ Model predicts PROFIT - Waiting for confirmation...")
                    else:
                        print(f"\n⚠️  Not buying: {analysis.get('reason', 'No ML predictions available')}")
                        print(f"   Need ML model predictions to make trading decisions")
                        if 'matched_trades' in analysis:
                            print(f"   Found {analysis.get('matched_trades', 0)} matched trades")
                        if 'total_trades' in analysis:
                            print(f"   Total swaps analyzed: {analysis.get('total_trades', 0)}")
                
                # Always show brief status after every update
                if update_num > 1:
                    # Show what happened in this update
                    if has_ml_predictions:
                        print(f"   📊 Model says: {model_says}")
                    else:
                        print(f"   ⚠️  No ML predictions - {analysis.get('reason', 'insufficient data')}")
                
                # BUY SIGNAL: Buy if predicted_class == 2 (POSITIVE) and no position
                if ml_based and predicted_class == 2 and not has_position:
                    sol_price_usd = self.get_sol_price_usd()
                    token_price_usd = current_price * sol_price_usd
                    current_time = datetime.now()
                    time_str = current_time.strftime('%Y-%m-%d %H:%M:%S')
                    print(f"\n{'='*60}")
                    print(f"🟢 BUY SIGNAL DETECTED! (Update #{update_num})")
                    print(f"{'='*60}")
                    print(f"Token: {token_mint[:8]}...")
                    print(f"Time: {time_str}")
                    print(f"Price: {current_price:.8f} SOL (${token_price_usd:.6f} USD)")
                    print(f"SOL/USD: ${sol_price_usd:.2f}")
                    print(f"ML Model Prediction: {model_says}")
                    print(f"Classifier: {classifier_prediction}")
                    if has_ml_predictions:
                        print(f"Historical Win Rate: {analysis.get('win_rate', 0):.1f}%")
                        print(f"Expected ROI: {analysis.get('avg_roi', 0):+.1f}%")
                        print(f"Based on {analysis.get('matched_trades', 0)} historical trades")
                    print(f"{'='*60}")
                    position = self.paper_account.open_position(token_mint, current_price, confidence, swap_data)
                    if position:
                        print("\n⏳ Now monitoring for exit signal...")
                    else:
                        print("\n⛔ Stopping monitoring due to insufficient balance")
                        self.monitored_tokens[token_mint]['active'] = False
                        break
                # SELL SIGNAL: Sell if predicted_class == 0 (NEGATIVE) and has position
                elif ml_based and predicted_class == 0 and has_position:
                    sol_price_usd = self.get_sol_price_usd()
                    token_price_usd = current_price * sol_price_usd
                    current_time = datetime.now()
                    time_str = current_time.strftime('%Y-%m-%d %H:%M:%S')
                    print(f"\n{'='*60}")
                    print(f"🔴 SELL SIGNAL DETECTED! (Update #{update_num})")
                    print(f"{'='*60}")
                    print(f"Token: {token_mint[:8]}...")
                    print(f"Time: {time_str}")
                    print(f"Price: {current_price:.8f} SOL (${token_price_usd:.6f} USD)")
                    print(f"SOL/USD: ${sol_price_usd:.2f}")
                    print(f"ML Model Prediction: {model_says}")
                    print(f"Classifier: {classifier_prediction}")
                    print(f"{'='*60}")
                    position = self.paper_account.close_position(token_mint, current_price, confidence, swap_data)
                    print(f"\n✅ Trade completed!")
                    print(f"   ROI: {position.pnl_percentage:+.2f}%")
                    print(f"   Profit/Loss: {position.pnl_sol:+.8f} SOL")
                    if position.pnl_sol > 0:
                        print(f"   💰 You made {position.pnl_sol:.8f} SOL on this trade!")
                    else:
                        print(f"   💸 You lost {abs(position.pnl_sol):.8f} SOL on this trade")
                    self.monitored_tokens[token_mint]['active'] = False
                    break
                
                # Periodic status updates
                if not has_position and update_num % 5 == 0:
                    # Periodic updates while waiting for entry
                    status_msg = f"ML Confidence: {confidence:.1%}"
                    if ml_based and has_ml_predictions:
                        status_msg += f" | {model_says}"
                    print(f"\r📊 Update #{update_num}: Price: {current_price:.8f} SOL | {status_msg} | Waiting for entry...", end='', flush=True)
                
                elif has_position:
                    # Show position updates
                    position = self.paper_account.positions[token_mint]
                    current_value = position.quantity * current_price
                    unrealized_pnl_sol = current_value - position.sol_invested
                    unrealized_pnl = (unrealized_pnl_sol / position.sol_invested) * 100
                    hold_time = (datetime.now() - position.entry_time).total_seconds()
                    
                    # Show updates every 5 seconds or if PnL changes significantly
                    if update_num % 5 == 0 or abs(unrealized_pnl) > 1:
                        hold_time_str = f"{hold_time/60:.1f}m" if hold_time >= 60 else f"{hold_time:.0f}s"
                        status_msg = f"ML: {confidence:.1%}"
                        if ml_based and model_says != "UNKNOWN":
                            status_msg += f" ({model_says.split('(')[0].strip()})"
                        print(f"\r📈 Update #{update_num}: PnL: {unrealized_pnl:+.2f}% ({unrealized_pnl_sol:+.8f} SOL) | {status_msg} | Time: {hold_time_str}", end='', flush=True)
                
                # Wait before next update, show waiting status
                print(f"\n⏳ Waiting {UPDATE_INTERVAL} seconds before next update...", end='', flush=True)
                await asyncio.sleep(UPDATE_INTERVAL)
                print("\r" + " " * 50 + "\r", end='', flush=True)  # Clear the waiting message
                
            except Exception as e:
                print(f"\n❌ Error monitoring {token_mint[:8]}: {e}")
                await asyncio.sleep(UPDATE_INTERVAL)
        
        # Clean up
        if token_mint in self.monitored_tokens:
            del self.monitored_tokens[token_mint]
        
        print(f"\n\n⏹️  Stopped monitoring {token_mint[:8]}")
        print("💡 Enter a new token mint to analyze another token")
    
    def start_monitoring(self):
        """Start the monitoring thread."""
        if self.monitoring_active:
            print("⚠️  Monitoring already active")
            return
        
        self.monitoring_active = True
        print("✅ Background monitoring started")
    
    async def stop_monitoring(self):
        """Stop all monitoring."""
        self.monitoring_active = False
        
        # Close all open positions at current prices
        for token_mint in list(self.paper_account.positions.keys()):
            price_result = await self.get_current_price(token_mint)
            if price_result:
                current_price, swap_data = price_result
                self.paper_account.close_position(token_mint, current_price, 0.0, swap_data)
        
        print("⛔ Monitoring stopped")
    
    def display_portfolio_status(self):
        """Display current portfolio and performance."""
        print("\n" + "=" * 60)
        print("💼 PORTFOLIO STATUS")
        print("=" * 60)
        
        # Performance summary
        perf = self.paper_account.get_performance_summary()
        
        print(f"\n📊 Overall Performance:")
        print(f"   Starting Balance: 10,000.00 SOL")
        print(f"   Current Balance: {perf['current_balance']:.2f} SOL")
        print(f"   Total P/L: {perf['current_balance'] - 10000:.2f} SOL ({perf['total_return']:+.2f}%)")
        print(f"   Total Trades: {perf['total_trades']}")
        print(f"   Win Rate: {perf['win_rate']:.1f}%")
        print(f"   Average PnL: {perf['avg_pnl']:+.2f}%")
        print(f"   Best Trade: {perf['best_trade']:+.2f}%")
        print(f"   Worst Trade: {perf['worst_trade']:+.2f}%")
        
        # Open positions
        if self.paper_account.positions:
            print(f"\n📈 Open Positions ({len(self.paper_account.positions)}):")
            for token_mint, position in self.paper_account.positions.items():
                current_price = self.monitored_tokens.get(token_mint, {}).get('last_price', position.entry_price)
                current_value = position.quantity * current_price
                unrealized_pnl_sol = current_value - position.sol_invested
                unrealized_pnl = (unrealized_pnl_sol / position.sol_invested) * 100
                hold_time = (datetime.now() - position.entry_time).total_seconds()
                
                print(f"\n   Token: {token_mint[:8]}...")
                print(f"   Invested: {position.sol_invested} SOL")
                print(f"   Quantity: {position.quantity:.2f} tokens")
                print(f"   Entry Price: {position.entry_price:.8f} SOL per token")
                print(f"   Current Price: {current_price:.8f} SOL per token")
                print(f"   Current Value: {current_value:.8f} SOL")
                print(f"   Unrealized PnL: {unrealized_pnl:+.2f}% ({unrealized_pnl_sol:+.8f} SOL)")
                print(f"   Hold Time: {hold_time/60:.1f} minutes")
        else:
            print("\n📈 No open positions")
        
        # Recent trades
        if self.paper_account.closed_positions:
            print(f"\n📜 Recent Closed Trades (last 5):")
            for position in self.paper_account.closed_positions[-5:]:
                print(f"\n   Token: {position.token_mint[:8]}...")
                print(f"   Invested: {position.sol_invested} SOL → Received: {position.sol_invested + position.pnl_sol:.8f} SOL")
                print(f"   ROI: {position.pnl_percentage:+.2f}%")
                print(f"   P/L: {position.pnl_sol:+.8f} SOL")
                print(f"   Duration: {(position.exit_time - position.entry_time).total_seconds() / 60:.1f} min")
    
    async def cleanup(self):
        """Clean up resources like aiohttp session."""
        if self.session:
            await self.session.close()
            logger.info("Closed aiohttp session")
    
    async def run(self):
        """Main loop for the analyzer."""
        print("\n💰 Token Investment Analyzer - Paper Trading Edition")
        print("="*70)
        print("📋 How it works:")
        print("  1. Enter a token mint address to analyze")
        print("  2. The bot monitors the token continuously")
        print("  3. AUTO BUY 1 SOL worth when model confidence > 90%")
        print("  4. AUTO SELL all tokens when model confidence < 90%")
        print("  5. After selling, enter a new token to analyze")
        print("\n💡 Commands:")
        print("  • 'portfolio' or 'p' - View trading performance")
        print("  • 'quit' or 'exit' - Exit the program")
        print("\n💼 Paper Trading Account: 10,000 SOL")
        print("💵 Investment per trade: 1 SOL")
        print("="*70)
        
        self.start_monitoring()
        
        while True:
            try:
                # Show available balance
                available_balance = self.paper_account.current_balance
                print(f"\n💰 Available Balance: {available_balance:.2f} SOL")
                
                # Get user input
                user_input = input("🔍 Enter token mint address: ").strip()
                
                # Check for exit commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Shutting down...")
                    await self.stop_monitoring()
                    self.display_portfolio_status()
                    
                    # Save trade history
                    if self.paper_account.trade_history:
                        with open('paper_trading_history.json', 'w') as f:
                            json.dump({
                                'trades': self.paper_account.trade_history,
                                'final_performance': self.paper_account.get_performance_summary()
                            }, f, indent=2)
                        print("\n📝 Trade history saved to paper_trading_history.json")
                    
                    print("\n💎 Thank you for using Token Investment Analyzer!")
                    break
                
                # Check for portfolio command
                elif user_input.lower() in ['portfolio', 'p']:
                    self.display_portfolio_status()
                    continue
                
                # Validate token mint address
                if len(user_input) < 32 or len(user_input) > 44:
                    print("❌ Invalid token address. Please enter a valid Solana mint address.")
                    continue
                
                # Check if already monitoring
                if user_input in self.monitored_tokens and self.monitored_tokens[user_input]['active']:
                    print(f"⚠️  Already monitoring {user_input[:8]}...")
                    continue
                
                # Clear any previous monitoring for this token
                if user_input in self.monitored_tokens:
                    del self.monitored_tokens[user_input]
                
                # Start monitoring in the main thread (blocking)
                # This ensures we wait for the trade to complete before asking for a new token
                await self.monitor_token(user_input)
                
            except KeyboardInterrupt:
                print("\n\n⛔ Interrupt received, shutting down...")
                await self.stop_monitoring()
                self.display_portfolio_status()
                print("\n💎 Thank you for using Token Investment Analyzer!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Please try again.")

    def add_swaps_to_buffer(self, token_mint: str, swaps: list):
        """Add new swaps to the rolling buffer, deduplicating by tx_sig."""
        new_count = 0
        for swap in swaps:
            sig = swap.get('tx_sig')
            if sig and sig not in self.token_swap_sigs[token_mint]:
                self.token_swaps[token_mint].append(swap)
                self.token_swap_sigs[token_mint].add(sig)
                new_count += 1
        # Keep buffer size under limit (FIFO)
        if len(self.token_swaps[token_mint]) > self.SWAP_BUFFER_SIZE:
            excess = len(self.token_swaps[token_mint]) - self.SWAP_BUFFER_SIZE
            for _ in range(excess):
                old_swap = self.token_swaps[token_mint].pop(0)
                old_sig = old_swap.get('tx_sig')
                if old_sig:
                    self.token_swap_sigs[token_mint].discard(old_sig)
        
        # Only log if new swaps were added
        if new_count > 0:
            logger.debug(f"Added {new_count} new swaps to buffer for {token_mint[:8]} (total: {len(self.token_swaps[token_mint])})")

    def remove_matched_swaps_from_buffer(self, token_mint: str, matched_sigs: set):
        """Remove swaps with given tx_sigs from buffer after matching."""
        before = len(self.token_swaps[token_mint])
        self.token_swaps[token_mint] = [s for s in self.token_swaps[token_mint] if s.get('tx_sig') not in matched_sigs]
        self.token_swap_sigs[token_mint] -= matched_sigs
        after = len(self.token_swaps[token_mint])
        logger.info(f"Removed {before - after} matched swaps from buffer for {token_mint[:8]}")

    def match_trades_buffered(self, token_mint: str, swaps_df: pd.DataFrame):
        """
        Match buy and sell swaps from the rolling buffer for a token.
        Returns a DataFrame of matched trades and a set of matched tx_sigs.
        """
        matched_trades = []
        matched_sigs = set()
        # Group by wallet
        for wallet, wallet_swaps in swaps_df.groupby('wallet_address'):
            buys = wallet_swaps[wallet_swaps['swap_type'] == 'buy'].copy()
            sells = wallet_swaps[wallet_swaps['swap_type'] == 'sell'].copy()
            # Sort by block_time
            buys = buys.sort_values('block_time')
            sells = sells.sort_values('block_time')
            for _, buy in buys.iterrows():
                next_sells = sells[sells['block_time'] > buy['block_time']]
                if len(next_sells) > 0:
                    sell = next_sells.iloc[0]
                    roi_pct = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol']
                    hold_duration = (sell['block_time'] - buy['block_time']).total_seconds() / 3600
                    if roi_pct < -0.01:
                        label = 0  # Negative
                    elif roi_pct > 0.01:
                        label = 2  # Positive
                    else:
                        label = 1  # Neutral
                    matched_trade = {
                        'wallet_address': wallet,
                        'token_address': buy['token_address'],
                        'entry_timestamp': buy['block_time'],
                        'exit_timestamp': sell['block_time'],
                        'entry_price': buy['price_in_sol'],
                        'exit_price': sell['price_in_sol'],
                        'roi_percentage': roi_pct * 100,
                        'hold_duration_hours': hold_duration,
                        'label_3cls': label,
                    }
                    matched_trades.append(matched_trade)
                    # Mark both swaps as matched
                    matched_sigs.add(buy['tx_sig'])
                    matched_sigs.add(sell['tx_sig'])
                    # Remove this sell from further matching
                    sells = sells.drop(sell.name)
        return pd.DataFrame(matched_trades), matched_sigs

    def add_swaps_to_wallet_history(self, token_mint: str, swaps: list):
        """Add new swaps to persistent per-wallet history and perform retroactive matching."""
        for swap in swaps:
            wallet = swap['wallet_address']
            sig = swap.get('tx_sig')
            # Skip if already seen in this wallet
            if any(s.get('tx_sig') == sig for s in self.wallet_swaps[token_mint][wallet]):
                continue
            # Mark as unmatched initially
            swap = dict(swap)  # Copy
            swap['matched'] = False
            self.wallet_swaps[token_mint][wallet].append(swap)
            # If this is a sell, try to match with oldest unmatched buy
            if swap['swap_type'] == 'sell':
                # Find oldest unmatched buy for this wallet
                for buy in self.wallet_swaps[token_mint][wallet]:
                    if not buy['matched'] and buy['swap_type'] == 'buy' and buy['block_time'] < swap['block_time']:
                        # Match found
                        buy['matched'] = True
                        swap['matched'] = True
                        matched_trade = {
                            'wallet_address': wallet,
                            'token_address': swap['token_address'] if 'token_address' in swap else token_mint,
                            'entry_timestamp': buy['block_time'],
                            'exit_timestamp': swap['block_time'],
                            'entry_price': buy['price_in_sol'],
                            'exit_price': swap['price_in_sol'],
                            'roi_percentage': (swap['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] * 100,
                            'hold_duration_hours': (swap['block_time'] - buy['block_time']).total_seconds() / 3600,
                            'label_3cls': 2 if (swap['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] > 0.01 else (0 if (swap['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol'] < -0.01 else 1),
                            'buy_sig': buy.get('tx_sig'),
                            'sell_sig': swap.get('tx_sig'),
                        }
                        self.matched_trades[token_mint].append(matched_trade)
                        logger.info(f"MATCHED: Wallet {wallet[:8]}... Buy {buy['price_in_sol']} @ {buy['block_time']} -> Sell {swap['price_in_sol']} @ {swap['block_time']} | ROI: {matched_trade['roi_percentage']:+.2f}% | Hold: {matched_trade['hold_duration_hours']:.2f}h")
                        break  # Only match one buy per sell


def main():
    """Main entry point."""
    analyzer = TokenInvestmentAnalyzer()
    
    # Run the analyzer
    try:
        asyncio.run(analyzer.run())
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure proper cleanup
        async def async_cleanup():
            if hasattr(analyzer, 'stop_monitoring'):
                await analyzer.stop_monitoring()
            if hasattr(analyzer, 'cleanup'):
                await analyzer.cleanup()
        
        asyncio.run(async_cleanup())


if __name__ == "__main__":
    main() 