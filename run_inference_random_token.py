#!/usr/bin/env python3
"""
Random Token Trade Analysis Script

This script analyzes trading patterns and potential outcomes for a random token by:
1. Fetching recent trading data for a randomly selected token
2. Analyzing historical trades to understand typical ROI patterns
3. Using the ML model to predict likely outcomes for different trading scenarios
4. Providing insights about the token's trading characteristics

The model predicts trade outcomes (negative/neutral/positive ROI) based on:
- Market conditions at time of trade
- Price trends and volatility
- Trading volume patterns
- Historical performance

This helps understand what kind of returns traders typically see with this token.
"""

import os
import sys
import json
import random
import asyncio
import subprocess
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Check if we're in a virtual environment
def check_venv():
    """Check if we're running in a virtual environment."""
    # Check multiple indicators
    in_venv = (
        hasattr(sys, 'real_prefix') or  # virtualenv
        (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix) or  # venv
        os.environ.get('VIRTUAL_ENV') is not None  # environment variable
    )
    return in_venv

# Setup environment if needed
if not check_venv():
    print("⚠️  Warning: Not running in a virtual environment!")
    print("It's recommended to use a virtual environment:")
    print("  source venv/bin/activate")
    print("")
    print("Continuing anyway...")

# Install required packages if missing
try:
    import pandas as pd
    import numpy as np
    import requests
    import psycopg2
    from dotenv import load_dotenv
    import yaml
    import torch
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich import print as rprint
except ImportError as e:
    print(f"Missing required package: {e}")
    print("Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("Dependencies installed. Please run the script again.")
    sys.exit(0)

# Initialize Rich console for beautiful output
console = Console()

# Load environment variables
load_dotenv()
console.log("[green]✓[/green] Loaded environment variables")

# Helius API configuration
HELIUS_API_KEY = os.getenv('HELIUS_API_KEY')
if not HELIUS_API_KEY:
    console.print("[red]❌ HELIUS_API_KEY not found in .env file![/red]")
    sys.exit(1)

HELIUS_BASE_URL = "https://api.helius.xyz/v0"
HELIUS_RPC_URL = f"https://rpc.helius.xyz/?api-key={HELIUS_API_KEY}"

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)


class TokenTradeAnalyzer:
    """Main class for analyzing trading patterns and outcomes for a token."""
    
    def __init__(self):
        """Initialize the trade analyzer."""
        self.console = Console()
        self.db_conn = None
        self.setup_database()
        
        # Store analysis results
        self.token_stats = {
            'total_trades': 0,
            'unique_wallets': 0,
            'avg_roi': 0.0,
            'win_rate': 0.0,
            'avg_hold_duration': 0.0,
            'recent_price_trend': 'unknown'
        }
        
    def setup_database(self):
        """Setup database connection."""
        try:
            # Support both DB_URL and individual variables
            db_url = os.getenv('DB_URL')
            
            if db_url:
                self.db_conn = psycopg2.connect(db_url)
                self.console.log("[green]✓[/green] Connected to database using DB_URL")
            else:
                # Fall back to individual variables
                self.db_conn = psycopg2.connect(
                    host=os.getenv('DB_HOST', 'localhost'),
                    port=os.getenv('DB_PORT', '5432'),
                    database=os.getenv('DB_NAME', 'crypto_trades'),
                    user=os.getenv('DB_USER', 'postgres'),
                    password=os.getenv('DB_PASSWORD', '')
                )
                self.console.log("[green]✓[/green] Connected to database using individual credentials")
                
        except Exception as e:
            self.console.print(f"[red]❌ Database connection failed: {e}[/red]")
            self.console.print("[yellow]Will use Helius API only mode[/yellow]")
            self.db_conn = None
    
    def get_random_token(self) -> Optional[str]:
        """Get a random token mint address from database or use a default list."""
        if self.db_conn:
            try:
                cur = self.db_conn.cursor()
                # Get a random token that has recent trades
                query = """
                SELECT token_mint 
                FROM (
                    SELECT DISTINCT token_mint 
                    FROM data_collection.matched_trades 
                    WHERE buy_time > NOW() - INTERVAL '7 days'
                    AND token_mint IS NOT NULL
                ) AS recent_tokens
                ORDER BY RANDOM()
                LIMIT 1
                """
                cur.execute(query)
                result = cur.fetchone()
                if result:
                    return result[0]
            except Exception as e:
                self.console.print(f"[yellow]Warning: Could not fetch token from database: {e}[/yellow]")
        
        # Fallback to popular Solana tokens
        popular_tokens = [
            "So11111111111111111111111111111111111111112",  # SOL
            "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
            "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
            "7vfCXTUXx5WJV5JADk17DUJ4ksgau7utNKj4b963voxs",  # ETH (Wormhole)
            "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",  # BONK
            "5oVNBeEEQvYi1cX3ir8Dx5n1P7pdxydbGF2X4TxVusJm",  # INF
        ]
        
        selected_token = random.choice(popular_tokens)
        self.console.print(f"[yellow]Using random popular token: {selected_token[:8]}...[/yellow]")
        return selected_token
    
    async def fetch_token_metadata(self, token_mint: str) -> Dict:
        """Fetch token metadata from Helius API."""
        url = f"{HELIUS_BASE_URL}/token-metadata"
        params = {
            "api-key": HELIUS_API_KEY
        }
        data = {
            "mintAccounts": [token_mint],
            "includeOffChain": True,
            "disableCache": False
        }
        
        try:
            response = requests.post(url, params=params, json=data)
            response.raise_for_status()
            metadata = response.json()
            
            if metadata:
                return metadata[0]  # Return first (and only) token metadata
            return {}
            
        except Exception as e:
            self.console.print(f"[red]Error fetching token metadata: {e}[/red]")
            return {}
    
    async def fetch_token_transactions(self, token_mint: str, limit: int = 100) -> List[Dict]:
        """Fetch recent transactions for a token from Helius API."""
        # Use the enhanced transactions API endpoint
        url = f"{HELIUS_BASE_URL}/addresses/{token_mint}/transactions"
        
        # Updated parameters for the API
        params = {
            "api-key": HELIUS_API_KEY,
            "limit": limit,
            # Remove the type parameter as it might not be supported
            # We'll filter for swaps in the response instead
        }
        
        try:
            response = requests.get(url, params=params)
            
            # Log the request for debugging
            self.console.log(f"[dim]API Request: {response.url}[/dim]")
            
            if response.status_code != 200:
                self.console.print(f"[red]API Error: {response.status_code} - {response.text}[/red]")
                return []
                
            transactions = response.json()
            
            # Filter for swap transactions if we got any
            swap_transactions = []
            for tx in transactions:
                # Check if it's a swap transaction
                if tx.get('type') == 'SWAP' or (
                    'instructions' in tx and 
                    any(inst.get('programId') in [
                        '675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8',  # Raydium V4
                        'whirLbMiicVdio4qvUfM5KAg6Ct8VwpYzGff3uctyCc',  # Orca Whirlpool
                        'JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4',  # Jupiter V6
                        '9W959DqEETiGZocYWCQPaJ6sBmUzgfxXfqGeTEdp3aQP',  # Orca V2
                    ] for inst in tx.get('instructions', []))
                ):
                    swap_transactions.append(tx)
            
            self.console.log(f"[green]✓[/green] Fetched {len(transactions)} transactions ({len(swap_transactions)} swaps)")
            
            # If no swap transactions found, return all transactions
            return swap_transactions if swap_transactions else transactions
            
        except Exception as e:
            self.console.print(f"[red]Error fetching transactions: {e}[/red]")
            return []
    
    def parse_swap_transactions(self, transactions: List[Dict], token_mint: str) -> pd.DataFrame:
        """Parse swap transactions into a format suitable for inference."""
        swap_data = []
        
        for tx in transactions:
            try:
                # Handle different transaction formats from Helius API
                
                # Check if it's an enhanced transaction format
                if 'description' in tx:
                    # Enhanced transaction format
                    timestamp = tx.get('timestamp', 0)
                    signature = tx.get('signature', '')
                    fee_payer = tx.get('feePayer', '')
                    
                    # Look for token transfers involving our token
                    token_transfers = tx.get('tokenTransfers', [])
                    native_transfers = tx.get('nativeTransfers', [])
                    
                    # Find transfers involving our token
                    for transfer in token_transfers:
                        if transfer.get('mint') == token_mint:
                            # Determine if it's a buy or sell based on direction
                            if transfer.get('toUserAccount') == fee_payer:
                                # User received tokens = buy
                                swap_type = 'buy'
                                token_amount = transfer.get('tokenAmount', 0)
                                
                                # Find corresponding SOL transfer
                                sol_amount = 0
                                for native in native_transfers:
                                    if native.get('fromUserAccount') == fee_payer:
                                        sol_amount = native.get('amount', 0) / 1e9
                                        break
                            else:
                                # User sent tokens = sell
                                swap_type = 'sell'
                                token_amount = transfer.get('tokenAmount', 0)
                                
                                # Find corresponding SOL transfer
                                sol_amount = 0
                                for native in native_transfers:
                                    if native.get('toUserAccount') == fee_payer:
                                        sol_amount = native.get('amount', 0) / 1e9
                                        break
                            
                            if token_amount > 0 and sol_amount > 0:
                                price_in_sol = sol_amount / token_amount
                                
                                swap_record = {
                                    'tx_sig': signature,
                                    'block_time': datetime.fromtimestamp(timestamp),
                                    'wallet_address': fee_payer,
                                    'token_address': token_mint,
                                    'swap_type': swap_type,
                                    'price_in_sol': price_in_sol,
                                    'token_amount': token_amount,
                                    'sol_amount': sol_amount,
                                    'program': transfer.get('tokenStandard', 'Unknown'),
                                }
                                
                                swap_data.append(swap_record)
                
                # Original format handling (kept for compatibility)
                elif tx.get('type') == 'SWAP':
                    # Extract swap details
                    swap_info = tx.get('events', {}).get('swap', [])
                    if not swap_info:
                        continue
                    
                    swap = swap_info[0] if isinstance(swap_info, list) else swap_info
                    
                    # Determine if buy or sell based on token flow
                    token_in = swap.get('tokenInputs', [{}])[0].get('mint')
                    token_out = swap.get('tokenOutputs', [{}])[0].get('mint')
                    
                    is_buy = token_out == token_mint
                    is_sell = token_in == token_mint
                    
                    if not (is_buy or is_sell):
                        continue
                    
                    # Extract price and amounts
                    if is_buy:
                        # Buying the token
                        sol_amount = swap.get('tokenInputs', [{}])[0].get('tokenAmount', 0) / 1e9
                        token_amount = swap.get('tokenOutputs', [{}])[0].get('tokenAmount', 0)
                    else:
                        # Selling the token
                        token_amount = swap.get('tokenInputs', [{}])[0].get('tokenAmount', 0)
                        sol_amount = swap.get('tokenOutputs', [{}])[0].get('tokenAmount', 0) / 1e9
                    
                    # Calculate price in SOL
                    if token_amount > 0:
                        price_in_sol = sol_amount / (token_amount / 1e9)  # Assuming 9 decimals
                    else:
                        continue
                    
                    swap_record = {
                        'tx_sig': tx.get('signature'),
                        'block_time': datetime.fromtimestamp(tx.get('timestamp', 0)),
                        'wallet_address': swap.get('nativeInput', {}).get('account', ''),
                        'token_address': token_mint,
                        'swap_type': 'buy' if is_buy else 'sell',
                        'price_in_sol': price_in_sol,
                        'token_amount': token_amount / 1e9,
                        'sol_amount': sol_amount,
                        'program': swap.get('programInfo', {}).get('account', ''),
                    }
                    
                    swap_data.append(swap_record)
                
            except Exception as e:
                self.console.print(f"[yellow]Warning: Error parsing transaction: {e}[/yellow]")
                continue
        
        df = pd.DataFrame(swap_data)
        if not df.empty:
            df = df.sort_values('block_time')
            self.console.log(f"[green]✓[/green] Parsed {len(df)} swap transactions")
        else:
            self.console.log("[yellow]No swap transactions could be parsed[/yellow]")
            
        return df
    
    def match_trades(self, swaps_df: pd.DataFrame) -> pd.DataFrame:
        """Match buy and sell swaps to create trade pairs."""
        matched_trades = []
        
        # Group by wallet
        for wallet, wallet_swaps in swaps_df.groupby('wallet_address'):
            buys = wallet_swaps[wallet_swaps['swap_type'] == 'buy'].copy()
            sells = wallet_swaps[wallet_swaps['swap_type'] == 'sell'].copy()
            
            # Match each buy with next sell
            for _, buy in buys.iterrows():
                # Find next sell after this buy
                next_sells = sells[sells['block_time'] > buy['block_time']]
                
                if len(next_sells) > 0:
                    sell = next_sells.iloc[0]
                    
                    # Calculate metrics
                    roi_pct = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol']
                    hold_duration = (sell['block_time'] - buy['block_time']).total_seconds() / 3600
                    
                    # Generate label
                    if roi_pct < -0.01:
                        label = 0  # Negative
                    elif roi_pct > 0.01:
                        label = 2  # Positive
                    else:
                        label = 1  # Neutral
                    
                    matched_trade = {
                        'id': f"{buy['tx_sig'][:8]}_{sell['tx_sig'][:8]}",
                        'wallet_address': wallet,
                        'token_address': buy['token_address'],
                        'entry_timestamp': buy['block_time'],
                        'exit_timestamp': sell['block_time'],
                        'entry_price': buy['price_in_sol'],
                        'exit_price': sell['price_in_sol'],
                        'roi_percentage': roi_pct * 100,
                        'hold_duration_hours': hold_duration,
                        'label_3cls': label,
                        'buy_tx': buy['tx_sig'],
                        'sell_tx': sell['tx_sig']
                    }
                    
                    matched_trades.append(matched_trade)
        
        return pd.DataFrame(matched_trades)
    
    def prepare_features_for_inference(self, matched_trades_df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for ML model to predict trade outcomes.
        
        The model predicts whether individual trades will result in:
        - Negative ROI (loss)
        - Neutral ROI (break-even)
        - Positive ROI (profit)
        
        Based on market conditions, price trends, and trading patterns.
        """
        self.console.log("[cyan]Preparing trade features for ML model...[/cyan]")
        self.console.log("[dim]Note: The model analyzes each trade's market context to predict likely outcomes[/dim]")
        
        # Create basic features that match what the model expects
        features_df = matched_trades_df.copy()
        
        # Add required numeric features with default/placeholder values
        # These would normally come from actual price history and other data sources
        price_windows = config['features']['price_windows']
        
        # Price trend features - these capture market momentum before the trade
        self.console.log("[dim]Adding price trend features (using available data)...[/dim]")
        for window in price_windows:
            features_df[f'price_change_{window}h'] = 0.0  # No historical price data available
            features_df[f'volume_change_{window}h'] = 0.0  # No volume history available
            features_df[f'volatility_{window}h'] = 0.1  # Low volatility as default
        
        # Current market features (only current_price is expected by the model)
        features_df['current_price'] = features_df['exit_price']
        
        # Wallet behavior features (would normally be calculated from historical data)
        self.console.log("[dim]Adding trader behavior features...[/dim]")
        features_df['wallet_trade_count'] = 1  # Assume first trade
        features_df['wallet_win_rate'] = 0.5  # Neutral win rate
        features_df['wallet_avg_roi'] = 0.0  # Neutral average ROI
        features_df['wallet_total_volume'] = 1000.0  # Default volume
        features_df['wallet_days_active'] = 1  # New wallet
        
        # Trade context features
        features_df['trade_size_ratio'] = 0.01  # Small trade relative to volume
        features_df['is_simulated'] = 0  # Real trades
        
        # Check if is_augmented already exists, if not add it
        if 'is_augmented' not in features_df.columns:
            features_df['is_augmented'] = 0  # Not augmented
        
        # Add ROI log transform using actual ROI data
        features_df['roi_log'] = np.sign(features_df['roi_percentage']) * \
                                np.log1p(np.abs(features_df['roi_percentage']))
        
        # Don't add hold_duration_category features here - let the inference script handle it
        # The model expects 26 features including the one-hot encoded categories
        
        self.console.log(f"[green]✓[/green] Prepared base features for {len(features_df)} trades")
        self.console.log("[yellow]Note: Using placeholder values for some features due to limited data access[/yellow]")
        self.console.log("[dim]The inference pipeline will add hold duration categories[/dim]")
        
        return features_df
    
    def run_inference(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Run the ML model inference on prepared features."""
        # Import inference module
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from scripts.inference import ModelInference
        
        # Initialize inference pipeline
        self.console.log("[cyan]Initializing inference pipeline...[/cyan]")
        inference = ModelInference()
        
        # Load the model
        self.console.log("[cyan]Loading trained model...[/cyan]")
        inference.load_model()
        
        # Prepare features to match training data format
        # The features_df from prepare_features_for_inference has basic features
        # We need to ensure it matches exactly what the training pipeline expects
        
        # Add is_augmented if not present (it's a training feature)
        if 'is_augmented' not in features_df.columns:
            features_df['is_augmented'] = 0
        
        # The inference.engineer_features method will handle:
        # 1. Adding hold_duration_category one-hot encoding
        # 2. Ensuring all expected features are present
        # 3. Selecting only the features the model expects
        engineered_features = inference.engineer_features(features_df)
        
        # Make predictions
        self.console.log("[cyan]Running model inference...[/cyan]")
        predictions, probabilities = inference.predict(engineered_features)
        
        # Create results DataFrame
        predictions_df = features_df.copy()
        predictions_df['predicted_class'] = predictions
        predictions_df['confidence'] = probabilities.max(axis=1)
        predictions_df['prob_negative'] = probabilities[:, 0]
        predictions_df['prob_neutral'] = probabilities[:, 1]
        predictions_df['prob_positive'] = probabilities[:, 2]
        
        return predictions_df
    
    def display_results(self, token_mint: str, metadata: Dict, predictions_df: pd.DataFrame):
        """Display token analysis results with trading insights."""
        # Token info panel
        token_info = f"""
[bold]Token:[/bold] {metadata.get('account', token_mint)[:16]}...
[bold]Symbol:[/bold] {metadata.get('onChainInfo', {}).get('symbol', 'Unknown')}
[bold]Name:[/bold] {metadata.get('offChainInfo', {}).get('name', 'Unknown')}
[bold]Decimals:[/bold] {metadata.get('onChainInfo', {}).get('decimals', 9)}
        """
        
        console.print(Panel(token_info.strip(), title="[bold cyan]Token Information[/bold cyan]"))
        
        # Token Trading Statistics
        if self.token_stats['total_trades'] > 0:
            stats_text = f"""
[bold]Trading Activity:[/bold]
  • Total Trades Analyzed: {self.token_stats['total_trades']}
  • Unique Traders: {self.token_stats['unique_wallets']}
  • Trading Frequency: {self.token_stats.get('trades_per_hour', 0):.1f} trades/hour
  
[bold]Market Dynamics:[/bold]
  • Price Trend: [{'green' if self.token_stats['recent_price_trend'] == 'bullish' else 'red' if self.token_stats['recent_price_trend'] == 'bearish' else 'yellow'}]{self.token_stats['recent_price_trend'].upper()}[/]
  • Price Change: {self.token_stats.get('price_change_pct', 0):+.2f}%
  • Buy Volume: {self.token_stats.get('buy_volume_sol', 0):.2f} SOL
  • Sell Volume: {self.token_stats.get('sell_volume_sol', 0):.2f} SOL
  • Buy/Sell Ratio: {self.token_stats.get('buy_sell_ratio', 1):.2f}
            """
            
            console.print(Panel(stats_text.strip(), title="[bold green]Token Trading Analysis[/bold green]"))
        
        # Model Predictions Summary
        if len(predictions_df) > 0:
            # Calculate prediction statistics
            pred_negative = (predictions_df['predicted_class'] == 0).sum()
            pred_neutral = (predictions_df['predicted_class'] == 1).sum()
            pred_positive = (predictions_df['predicted_class'] == 2).sum()
            
            total_predictions = len(predictions_df)
            win_rate = (pred_positive / total_predictions) * 100 if total_predictions > 0 else 0
            
            # Average confidence by class
            neg_conf = predictions_df[predictions_df['predicted_class'] == 0]['confidence'].mean() if pred_negative > 0 else 0
            neu_conf = predictions_df[predictions_df['predicted_class'] == 1]['confidence'].mean() if pred_neutral > 0 else 0
            pos_conf = predictions_df[predictions_df['predicted_class'] == 2]['confidence'].mean() if pred_positive > 0 else 0
            
            # ROI analysis
            avg_roi = predictions_df['roi_percentage'].mean()
            median_roi = predictions_df['roi_percentage'].median()
            
            insights_text = f"""
[bold]Expected Trading Outcomes:[/bold]
  • Predicted Win Rate: [{'green' if win_rate > 50 else 'yellow' if win_rate > 30 else 'red'}]{win_rate:.1f}%[/]
  • Loss Trades: {pred_negative} ({pred_negative/total_predictions*100:.1f}%)
  • Neutral Trades: {pred_neutral} ({pred_neutral/total_predictions*100:.1f}%)
  • Profit Trades: {pred_positive} ({pred_positive/total_predictions*100:.1f}%)

[bold]ROI Analysis:[/bold]
  • Average ROI: {avg_roi:+.2f}%
  • Median ROI: {median_roi:+.2f}%
  • Average Hold Time: {predictions_df['hold_duration_hours'].mean():.1f} hours

[bold]Model Confidence:[/bold]
  • Overall: {predictions_df['confidence'].mean():.2%}
  • For Losses: {neg_conf:.2%}
  • For Neutral: {neu_conf:.2%}
  • For Profits: {pos_conf:.2%}
            """
            
            console.print(Panel(insights_text.strip(), title="[bold blue]ML Model Insights[/bold blue]"))
            
            # Trading recommendations based on analysis
            recommendations = []
            
            if win_rate > 60:
                recommendations.append("[green]• High win rate suggests favorable trading conditions[/green]")
            elif win_rate < 40:
                recommendations.append("[red]• Low win rate indicates challenging trading conditions[/red]")
            else:
                recommendations.append("[yellow]• Moderate win rate - trade with caution[/yellow]")
            
            if self.token_stats['recent_price_trend'] == 'bullish' and win_rate > 50:
                recommendations.append("[green]• Bullish trend with positive predictions - potential opportunity[/green]")
            elif self.token_stats['recent_price_trend'] == 'bearish' and win_rate < 40:
                recommendations.append("[red]• Bearish trend with negative predictions - consider avoiding[/red]")
            
            if avg_roi > 5:
                recommendations.append(f"[green]• Strong average ROI of {avg_roi:.1f}% for profitable trades[/green]")
            elif avg_roi < -5:
                recommendations.append(f"[red]• Poor average ROI of {avg_roi:.1f}% - high risk[/red]")
            
            if self.token_stats.get('buy_sell_ratio', 1) > 1.5:
                recommendations.append("[green]• More buying than selling pressure[/green]")
            elif self.token_stats.get('buy_sell_ratio', 1) < 0.7:
                recommendations.append("[red]• More selling than buying pressure[/red]")
            
            if recommendations:
                rec_text = "\n".join(recommendations)
                console.print(Panel(rec_text, title="[bold magenta]Trading Recommendations[/bold magenta]"))
            
            # Show a few example trades
            if len(predictions_df) > 0:
                table = Table(title="[bold]Sample Recent Trades Analysis[/bold]", show_lines=True)
                
                table.add_column("Time Ago", style="white")
                table.add_column("Type", style="white", justify="center")
                table.add_column("ROI", justify="right")
                table.add_column("Hold Time", justify="right")
                table.add_column("Prediction", style="bold", justify="center")
                table.add_column("Confidence", justify="right")
                
                # Show last 5 trades
                for _, trade in predictions_df.tail(5).iterrows():
                    # Calculate time ago
                    time_ago = datetime.now() - trade['entry_timestamp']
                    if time_ago.days > 0:
                        time_str = f"{time_ago.days}d ago"
                    elif time_ago.seconds > 3600:
                        time_str = f"{time_ago.seconds // 3600}h ago"
                    else:
                        time_str = f"{time_ago.seconds // 60}m ago"
                    
                    # Color code ROI
                    roi = trade['roi_percentage']
                    if roi < -5:
                        roi_style = "red"
                    elif roi > 5:
                        roi_style = "green"
                    else:
                        roi_style = "yellow"
                    
                    # Prediction style
                    pred_class = trade['predicted_class']
                    pred_text = {0: "LOSS", 1: "NEUTRAL", 2: "PROFIT"}.get(pred_class, "?")
                    pred_style = {0: "red", 1: "yellow", 2: "green"}.get(pred_class, "white")
                    
                    table.add_row(
                        time_str,
                        "Buy→Sell",
                        f"[{roi_style}]{roi:+.1f}%[/{roi_style}]",
                        f"{trade['hold_duration_hours']:.1f}h",
                        f"[{pred_style}]{pred_text}[/{pred_style}]",
                        f"{trade.get('confidence', 0):.0%}"
                    )
                
                console.print(table)
        
        else:
            console.print("[yellow]No trading data available for analysis[/yellow]")
    
    def analyze_token_statistics(self, swaps_df: pd.DataFrame, token_mint: str) -> Dict:
        """
        Analyze overall token trading statistics from swap data.
        
        Args:
            swaps_df: DataFrame with swap transactions
            token_mint: Token mint address
            
        Returns:
            Dictionary with token-level statistics
        """
        if swaps_df.empty:
            return self.token_stats
        
        # Calculate basic statistics
        self.token_stats['total_trades'] = len(swaps_df)
        self.token_stats['unique_wallets'] = swaps_df['wallet_address'].nunique()
        
        # Analyze price trends
        if 'price_in_sol' in swaps_df.columns and len(swaps_df) > 1:
            # Sort by time
            swaps_sorted = swaps_df.sort_values('block_time')
            
            # Calculate price trend
            recent_prices = swaps_sorted.tail(10)['price_in_sol']
            older_prices = swaps_sorted.head(10)['price_in_sol']
            
            avg_recent = recent_prices.mean()
            avg_older = older_prices.mean()
            
            if avg_older > 0:
                price_change_pct = ((avg_recent - avg_older) / avg_older) * 100
                
                if price_change_pct > 5:
                    self.token_stats['recent_price_trend'] = 'bullish'
                elif price_change_pct < -5:
                    self.token_stats['recent_price_trend'] = 'bearish'
                else:
                    self.token_stats['recent_price_trend'] = 'stable'
                    
                self.token_stats['price_change_pct'] = price_change_pct
            
            # Volume analysis
            buy_volume = swaps_df[swaps_df['swap_type'] == 'buy']['sol_amount'].sum()
            sell_volume = swaps_df[swaps_df['swap_type'] == 'sell']['sol_amount'].sum()
            
            self.token_stats['buy_volume_sol'] = buy_volume
            self.token_stats['sell_volume_sol'] = sell_volume
            self.token_stats['buy_sell_ratio'] = buy_volume / sell_volume if sell_volume > 0 else float('inf')
            
            # Trading frequency
            time_span = (swaps_df['block_time'].max() - swaps_df['block_time'].min()).total_seconds() / 3600
            if time_span > 0:
                self.token_stats['trades_per_hour'] = len(swaps_df) / time_span
        
        self.console.log(f"[green]✓[/green] Analyzed token statistics: "
                        f"{self.token_stats['total_trades']} trades from "
                        f"{self.token_stats['unique_wallets']} unique wallets")
        
        return self.token_stats
    
    async def run(self):
        """Main execution method."""
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            
            # Step 1: Get random token
            task = progress.add_task("Selecting random token...", total=None)
            token_mint = self.get_random_token()
            if not token_mint:
                console.print("[red]Failed to get random token[/red]")
                return
            progress.update(task, completed=True)
            
            # Step 2: Fetch token metadata
            task = progress.add_task("Fetching token metadata...", total=None)
            metadata = await self.fetch_token_metadata(token_mint)
            progress.update(task, completed=True)
            
            # Step 3: Fetch transactions
            task = progress.add_task("Fetching recent transactions...", total=None)
            transactions = await self.fetch_token_transactions(token_mint, limit=100)
            progress.update(task, completed=True)
            
            if not transactions:
                console.print("[red]No transactions found for token[/red]")
                return
            
            # Step 4: Parse swaps
            task = progress.add_task("Parsing swap transactions...", total=None)
            swaps_df = self.parse_swap_transactions(transactions, token_mint)
            progress.update(task, completed=True)
            
            if swaps_df.empty:
                console.print("[red]No swap transactions found[/red]")
                return
            
            console.log(f"[green]✓[/green] Found {len(swaps_df)} swap transactions")
            
            # Step 5: Analyze token statistics
            task = progress.add_task("Analyzing token trading patterns...", total=None)
            self.analyze_token_statistics(swaps_df, token_mint)
            progress.update(task, completed=True)
            
            # Step 6: Match trades for ML analysis
            task = progress.add_task("Matching buy/sell pairs for analysis...", total=None)
            matched_trades_df = self.match_trades(swaps_df)
            progress.update(task, completed=True)
            
            if matched_trades_df.empty:
                console.print("[yellow]No matched trades found for ML analysis[/yellow]")
                console.print("\n[cyan]Showing token statistics only:[/cyan]")
                # Still show token statistics even without ML predictions
                self.display_results(token_mint, metadata, pd.DataFrame())
                return
            
            console.log(f"[green]✓[/green] Matched {len(matched_trades_df)} trade pairs for analysis")
            
            # Update token stats with matched trade info
            self.token_stats['matched_trades'] = len(matched_trades_df)
            self.token_stats['avg_roi'] = matched_trades_df['roi_percentage'].mean()
            self.token_stats['win_rate'] = (matched_trades_df['label_3cls'] == 2).mean() * 100
            self.token_stats['avg_hold_duration'] = matched_trades_df['hold_duration_hours'].mean()
            
            # Step 7: Prepare features
            task = progress.add_task("Preparing features for ML analysis...", total=None)
            features_df = self.prepare_features_for_inference(matched_trades_df)
            progress.update(task, completed=True)
            
            # Step 8: Run ML inference
            task = progress.add_task("Running ML model predictions...", total=None)
            try:
                predictions_df = self.run_inference(features_df)
                progress.update(task, completed=True)
            except Exception as e:
                progress.update(task, completed=True)
                console.print(f"\n[red]❌ ML predictions failed: {e}[/red]")
                console.print("[yellow]This could be due to:[/yellow]")
                console.print("  • Missing or incompatible model file")
                console.print("  • Feature mismatch between training and inference")
                console.print("  • Missing dependencies")
                console.print("\n[cyan]Try running ./run_ml_pipeline.sh first to train the model[/cyan]")
                console.print("\n[cyan]Showing token statistics without ML predictions:[/cyan]")
                # Show results without predictions
                self.display_results(token_mint, metadata, pd.DataFrame())
                return
        
        # Display comprehensive results
        console.print("\n")
        self.display_results(token_mint, metadata, predictions_df)
        
        # Save results with token analysis
        output_file = f"token_analysis_{token_mint[:8]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        # Add token statistics to the output
        predictions_df['token_mint'] = token_mint
        predictions_df['token_price_trend'] = self.token_stats['recent_price_trend']
        predictions_df['token_buy_sell_ratio'] = self.token_stats.get('buy_sell_ratio', 0)
        predictions_df['token_trades_per_hour'] = self.token_stats.get('trades_per_hour', 0)
        
        predictions_df.to_csv(output_file, index=False)
        console.print(f"\n[green]✓[/green] Analysis saved to: [cyan]{output_file}[/cyan]")


async def main():
    """Main entry point."""
    console.print(Panel.fit("[bold cyan]Token Trading Analysis with ML Predictions[/bold cyan]", border_style="cyan"))
    console.print()
    console.print("[dim]This tool analyzes trading patterns for a random token using machine learning[/dim]")
    console.print("[dim]to predict likely outcomes of trades and provide trading insights.[/dim]")
    console.print()
    
    runner = TokenTradeAnalyzer()
    await runner.run()
    
    if runner.db_conn:
        runner.db_conn.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc() 