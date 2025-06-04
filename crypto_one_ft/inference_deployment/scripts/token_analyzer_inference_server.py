#!/usr/bin/env python3
"""
Token Analyzer using the Inference Server (DexScreener Only)

- Starts the inference server if not running
- Waits for server health
- Prompts for token address via a rich interface
- Fetches required features from DexScreener API ONLY
- Sends request to inference server and prints prediction using rich tables/panels
- Offers single prediction or continuous watch mode
- Cleans up server process on exit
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

# Suppress all output until Rich UI starts
import warnings
warnings.filterwarnings("ignore")

# Add parent directory to path for deployment structure
script_dir = Path(__file__).parent.resolve()
deployment_root = script_dir.parent  # inference_deployment directory
sys.path.append(str(deployment_root))

# Import NUM_COLS from the local models directory
try:
    from models.train import NUM_COLS # Assuming NUM_COLS is a list of feature names
except ImportError:
    # Fallback NUM_COLS if import fails - updated to match the 17 features the model expects
    _DEFAULT_FALLBACK_NUM_COLS = [
        # Fast metrics
        "price", "volume_m5", "trend5m", "trend15m", "rsi14", 
        "macd_fast", "macd_slow", "macd_hist", "buys_per_min", "buyer_sell_gap",
        # Slow metrics
        "liquidity", "buyers_total", "sellers_total", "age_min",
        "buyers_total_log", "pair_age_log", "sellers_total_log"
    ] # 17 features matching the retrained model
    NUM_COLS = list(_DEFAULT_FALLBACK_NUM_COLS) # Use a copy

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- Rich Console and Logging Configuration ---
# --- Logging Configuration ---
console = Console()

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False, show_level=False, show_time=False)]
)

logger = logging.getLogger("rich")

# File-based logging for debugging container crashes
log_dir = deployment_root / "logs"
log_dir.mkdir(exist_ok=True)
file_handler = logging.FileHandler(log_dir / "token_analyzer.log")
file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
file_handler.setLevel(logging.DEBUG)
logger.addHandler(file_handler)
logger.setLevel(logging.DEBUG)
# Disable specific loggers
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)

# --- Server and API Configuration ---
INFERENCE_SERVER_HOST = "localhost"
INFERENCE_SERVER_PORT = 8000
INFERENCE_SERVER_URL = f"http://{INFERENCE_SERVER_HOST}:{INFERENCE_SERVER_PORT}"

# Point to the local inference server script in deployment
SERVER_SCRIPT = deployment_root / "scripts" / "run_inference_server.py"
if not SERVER_SCRIPT.exists():
    # Try alternative location - models directory
    alt_server_script = deployment_root / "models" / "inference_server.py"
    if alt_server_script.exists():
        SERVER_SCRIPT = alt_server_script

DEX_URL = "https://api.dexscreener.com/latest/dex/tokens/{}"

_cprint = console.print  # use this everywhere for rich markup

# --- API-based Feature Fetching (DexScreener Only) ---
async def fetch_dex_data(client: httpx.AsyncClient, token_mint: str, retry_count: int = 0) -> Optional[dict]:
    """Fetch data from DexScreener with retry logic"""
    try:
        r = await client.get(DEX_URL.format(token_mint), timeout=10)
        
        if r.status_code == 200:
            data = r.json()
            if data.get("pairs") and len(data["pairs"]) > 0:
                pairs = sorted(data["pairs"], 
                             key=lambda x: float(x.get("liquidity", {}).get("usd", 0)), 
                             reverse=True)
                return pairs[0]
        elif r.status_code == 429:
            if retry_count < 3:
                wait_time = (retry_count + 1) * 5 # Adjusted backoff
                await asyncio.sleep(wait_time)
                return await fetch_dex_data(client, token_mint, retry_count + 1)
    except httpx.TimeoutException:
        pass
    except Exception:
        pass
    return None

async def fetch_features_for_token(token_mint: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Fetch all required features for a token using DexScreener API only.
    Uses the same calculation methods as the enricher to ensure consistency.
    Returns a tuple of (features_dict, token_symbol_str).
    """
    features = {col: 0.0 for col in NUM_COLS} # Initialize with all known numeric columns
    features["token_mint"] = token_mint
    token_symbol: Optional[str] = None
    
    async with httpx.AsyncClient() as client:
        dex_data = await fetch_dex_data(client, token_mint)
        
        if dex_data:
            token_symbol = dex_data.get("baseToken", {}).get("symbol", "N/A")
            
            # Price
            price_usd_str = dex_data.get("priceUsd")
            if price_usd_str:
                features["price"] = float(price_usd_str)

            # Liquidity
            liquidity_data = dex_data.get("liquidity", {})
            if "usd" in liquidity_data:
                features["liquidity"] = float(liquidity_data["usd"])

            # Volume
            volume_data = dex_data.get("volume", {})
            if "m5" in volume_data:
                features["volume_m5"] = float(volume_data["m5"])
            
            # Price changes
            price_change = dex_data.get("priceChange", {})
            price_change_5m = float(price_change.get("m5", 0))
            price_change_1h = float(price_change.get("h1", 0))
            price_change_24h = float(price_change.get("h24", 0))
            
            # Trends - using same methods as enricher
            features["trend5m"] = price_change_5m
            features["trend15m"] = price_change_5m * 3  # Estimate like enricher does
            
            # RSI estimation - same weighted formula as enricher
            weighted_change = (price_change_5m * 0.5) + (price_change_1h * 0.3) + (price_change_24h * 0.2)
            if weighted_change > 20:
                features["rsi14"] = min(90, 70 + weighted_change * 0.5)
            elif weighted_change > 0:
                features["rsi14"] = 50 + weighted_change * 0.5
            else:
                features["rsi14"] = max(10, 50 + weighted_change * 0.5)
            
            # MACD estimation - same as enricher
            features["macd_fast"] = price_change_5m * 0.01
            features["macd_slow"] = price_change_1h * 0.005
            features["macd_hist"] = features["macd_fast"] - features["macd_slow"]
            
            # Transaction data
            txns = dex_data.get("txns", {})
            txns_5m = txns.get("m5", {})
            txns_24h = txns.get("h24", {})
            
            buys_5m = int(txns_5m.get("buys", 0))
            sells_5m = int(txns_5m.get("sells", 0))
            buys_24h = int(txns_24h.get("buys", 0))
            sells_24h = int(txns_24h.get("sells", 0))
            
            # Calculate buys per minute and buyer-sell gap
            features["buys_per_min"] = buys_5m / 5.0 if buys_5m else 0.0
            features["buyer_sell_gap"] = float(buys_5m - sells_5m)
            
            # Estimate buyer/seller counts like enricher does
            features["buyers_total"] = float(int(buys_24h * 0.7))  # Assume 30% repeat buyers
            features["sellers_total"] = float(int(sells_24h * 0.7))
            features["buyers_total_log"] = log1p(features["buyers_total"])
            features["sellers_total_log"] = log1p(features["sellers_total"])
            
            # Pair age calculation - same as enricher
            pair_created_ts_str = dex_data.get("pairCreatedAt")
            if pair_created_ts_str:
                try:
                    pair_created_ts = int(pair_created_ts_str) / 1000  # Convert from ms to seconds
                    age_min = (datetime.utcnow().timestamp() - pair_created_ts) / 60
                    features["age_min"] = age_min
                    features["pair_age_log"] = log1p(max(0, age_min))
                except (ValueError, TypeError):
                    # Default to 1 day like enricher does
                    features["age_min"] = 1440.0
                    features["pair_age_log"] = log1p(1440)
            else:
                # Default to 1 day like enricher does
                features["age_min"] = 1440.0
                features["pair_age_log"] = log1p(1440)

            pass  # Successfully fetched data
        else:
            # Set defaults for missing data
            features["rsi14"] = 50.0  # Neutral RSI
            features["age_min"] = 1440.0  # Default 1 day
            features["pair_age_log"] = log1p(1440)
        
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
                    except (ValueError, ProcessLookupError):
                        pass
        except FileNotFoundError:
            # lsof not available, try netstat
            pass
    # For Windows, would need different approach using netstat

def start_inference_server() -> Optional[subprocess.Popen]:
    # Kill any existing server first to avoid port conflicts
    kill_existing_server()
    time.sleep(0.5)  # Give OS time to free the port
    
    if not SERVER_SCRIPT.exists():
        return None
    try:
        # Run from the deployment root directory
        working_dir = deployment_root
        env = os.environ.copy()
        # Ensure PYTHONPATH includes the deployment directory
        python_path = str(deployment_root)
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = f"{python_path}{os.pathsep}{env['PYTHONPATH']}"
        else:
            env["PYTHONPATH"] = python_path
        
        log_path = log_dir / "inference_server.log"
        proc = subprocess.Popen(
            [sys.executable, str(SERVER_SCRIPT)],
            stdout=open(log_path, "a"),
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(working_dir),
            env=env
        )
        logger.debug(f"Started inference server, logging to {log_path}")
        
        # Check if process started successfully
        time.sleep(1)  # Give it a moment to start
        if proc.poll() is not None:
            # Process already terminated
            stdout, stderr = proc.communicate()
            return None
            
        return proc
    except Exception as e:
        logger.error(f"[bold red]Failed to start inference server: {e}[/bold red]", extra={"markup":True})
        return None


async def wait_for_server(timeout: int = 30, server_proc: Optional[subprocess.Popen] = None):
    for i in range(timeout):
        # Check if server process died
        if server_proc and server_proc.poll() is not None:
            return False
            
        if is_server_running():
            return True
        await asyncio.sleep(1)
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
            # Don't retry on 4xx client errors, only on 5xx server errors
            if e.response.status_code >= 500 and retry_count < max_retries:
                wait_time = (retry_count + 1) * 2  # 2, 4 seconds
                await asyncio.sleep(wait_time)
                return await fetch_prediction(features, retry_count + 1)
        except httpx.RequestError:
            # Retry on connection errors
            if retry_count < max_retries:
                wait_time = (retry_count + 1) * 2  # 2, 4 seconds
                await asyncio.sleep(wait_time)
                return await fetch_prediction(features, retry_count + 1)
        except (json.JSONDecodeError, Exception):
            pass
        return None

# --- Main Application Logic with Rich UI ---
async def process_token_once(
    token_mint: str,
    token_symbol: Optional[str] # Symbol is fetched by the caller (main or single mode logic)
) -> None: # Returns None as it now only prints for single mode
    """
    Fetches features, gets prediction, and displays results for Single Prediction mode.
    """
    display_name = f"{token_symbol} ({token_mint[:8]})" if token_symbol and token_symbol != "N/A" else token_mint[:8]
    _cprint(f"🔍 Fetching features for [cyan]{display_name}[/cyan]...", style="bold yellow")

    current_features, actual_symbol = await fetch_features_for_token(token_mint)
    display_token_symbol = actual_symbol if actual_symbol else token_symbol
    current_prediction = await fetch_prediction(current_features)

    title_name = f"{display_token_symbol} ({token_mint})" if display_token_symbol and display_token_symbol != "N/A" else token_mint
    feature_table = Table(title=f"📊 Features for {title_name}", show_header=True, header_style="bold magenta")
    feature_table.add_column("Feature", style="dim cyan", width=20)
    feature_table.add_column("Current Value", style="green", width=18)

    display_cols = NUM_COLS
    for k in display_cols:
        current_val = current_features.get(k)
        current_val_str = f"{current_val:.4f}" if isinstance(current_val, float) else str(current_val)
        feature_table.add_row(k, current_val_str)

    def format_prediction_panel(prediction_data: Optional[Dict[str, Any]], title_prefix: str = "") -> Panel:
        if prediction_data:
            class_name = prediction_data.get("class_name", "N/A")
            conf = prediction_data.get("conf", 0.0)
            pred_color = "green" if class_name.lower() == "profit" else "red" if class_name.lower() == "loss" else "yellow"
            return Panel(
                Text(f"Class: {class_name.upper()}\nConfidence: {conf:.1%}", style=f"bold {pred_color}", justify="center"),
                title=f"{title_prefix}🔮 Prediction",
                border_style="bold blue"
            )
        return Panel(Text("Prediction failed or server unavailable.", style="bold red"), title=f"{title_prefix}🔮 Prediction", border_style="red")

    current_prediction_panel = format_prediction_panel(current_prediction, "Current ")

    console.print(feature_table)
    console.print(current_prediction_panel)


# --- New Display Function for Watch Mode ---
def _build_watch_mode_layout(
    token_mint: str,
    token_symbol: Optional[str],
    current_features: Dict[str, Any],
    current_prediction: Optional[Dict[str, Any]],
    previous_features: Optional[Dict[str, Any]],
    previous_prediction: Optional[Dict[str, Any]],
    is_holding: bool,
    buy_price: Optional[float],
    buy_confidence: Optional[float],
    buy_timestamp: Optional[datetime],
    current_price_for_roi: Optional[float],
    session_trades: List[Dict[str, Any]],
    cumulative_session_roi: float,
    highest_price_while_holding: Optional[float] = None,
    stop_loss_percentage: float = 0.0,
    stop_loss_enabled: bool = False
) -> Layout:
    """Constructs the Rich Layout for watch mode."""
    layout = Layout(name="root")
    layout.split_column(
        Layout(name="main_info", ratio=3),
        Layout(name="paper_trade_status", ratio=1, size=7),
        Layout(name="session_summary", ratio=1, size=5),
        Layout(name="trade_log_display", ratio=2, minimum_size=5)
    )

    display_name = f"{token_symbol} ({token_mint[:8]})" if token_symbol and token_symbol != "N/A" else token_mint[:8]
    feature_table = Table(title=f"📊 Features for {display_name} [Refreshed: {datetime.now().strftime('%H:%M:%S')}]", show_header=True, header_style="bold magenta")
    feature_table.add_column("Feature", style="dim cyan", width=20)
    feature_table.add_column("Current Value", style="green", width=18)
    feature_table.add_column("Previous Value", style="yellow", width=18)
    feature_table.add_column("Change", style="blue", width=15)

    display_cols = NUM_COLS
    for k in display_cols:
        current_val = current_features.get(k)
        current_val_str = f"{current_val:.4f}" if isinstance(current_val, float) else str(current_val)
        prev_val = previous_features.get(k) if previous_features else None
        prev_val_str = f"{prev_val:.4f}" if isinstance(prev_val, float) else str(prev_val) if prev_val is not None else "N/A"
        change_str = "N/A"
        if isinstance(current_val, (int, float)) and isinstance(prev_val, (int, float)):
            diff = current_val - prev_val
            if diff > 0:
                change_str = f"[green]+{diff:.4f}[/green]" if isinstance(diff, float) else f"[green]+{diff}[/green]"
            elif diff < 0:
                change_str = f"[red]{diff:.4f}[/red]" if isinstance(diff, float) else f"[red]{diff}[/red]"
            else:
                change_str = "0.0"
        change_cell = Text.from_markup(change_str)
        feature_table.add_row(k, current_val_str, prev_val_str, change_cell)

    def format_prediction_panel(prediction_data: Optional[Dict[str, Any]], title_prefix: str = "") -> Panel:
        if prediction_data:
            class_name = prediction_data.get("class_name", "N/A")
            conf = prediction_data.get("conf", 0.0)
            pred_color = "green" if class_name.lower() == "profit" else "red" if class_name.lower() == "loss" else "yellow"
            return Panel(
                Text(f"Class: {class_name.upper()}\nConfidence: {conf:.1%}", style=f"bold {pred_color}", justify="center"),
                title=f"{title_prefix}🔮 Prediction", border_style="bold blue"
            )
        return Panel(Text("Prediction N/A", style="bold red"), title=f"{title_prefix}🔮 Prediction", border_style="red")

    main_info_layout = Layout(name="features_and_predictions")
    main_info_layout.split_column(
        Layout(renderable=feature_table),
        Layout(renderable=format_prediction_panel(current_prediction, "Current "), size=5),
    )
    if previous_prediction: # Check if previous_prediction is not None
         main_info_layout.add_split(Layout(renderable=format_prediction_panel(previous_prediction, "Previous "), size=5))

    layout["main_info"].update(main_info_layout)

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
        status_text.append_text(Text.from_markup(f"Unrealized P/L: [{pnl_color}]{unrealized_pnl:.2f}%[/{pnl_color}]"))
    else:
        status_text.append("Status: ", style="white")
        status_text.append("NOT HOLDING", style="bold red")
        if stop_loss_enabled:
            status_text.append_text(Text.from_markup(f"\nStop Loss: [yellow]{stop_loss_percentage}%[/yellow] (Adaptive)"))
    layout["paper_trade_status"].update(Panel(status_text, title="📈 Trading Desk", border_style="yellow"))

    summary_text = Text()
    roi_color = 'green' if cumulative_session_roi >= 0 else 'red'
    summary_text.append_text(Text.from_markup(f"Cumulative ROI: [bold {roi_color}]{cumulative_session_roi:.2f}%[/bold {roi_color}]\n"))
    if session_trades:
        last_trade = session_trades[-1]
        trade_type = last_trade.get("type", "N/A").upper()
        trade_roi = last_trade.get("roi_percent", 0.0)
        trade_color = "green" if trade_roi >=0 else "red" if trade_type == "SELL" else "white"
        if trade_type == "BUY":
            last_trade_str = f"Last Action: BUY @ {last_trade.get('price',0):.6f}"
        else:
            last_trade_str = f"Last Trade ({trade_type}): [{trade_color}]{trade_roi:.2f}%[/{trade_color}] @ {last_trade.get('price',0):.6f}"
        summary_text.append_text(Text.from_markup(last_trade_str))
    else:
        summary_text.append("Last Trade: N/A", style="white")
    layout["session_summary"].update(Panel(summary_text, title="💰 Performance", border_style="blue"))

    if session_trades:
        trade_log_table = Table(title="📜 Trade Log", show_header=True, header_style="bold magenta")
        trade_log_table.add_column("Time", style="dim", width=10)
        trade_log_table.add_column("Type", width=6)
        trade_log_table.add_column("Price", style="yellow", width=15)
        trade_log_table.add_column("Confidence", style="cyan", width=12)
        trade_log_table.add_column("Reason/ROI", style="green", width=15)
        for trade in reversed(session_trades[-10:]):
            ts = trade.get('timestamp')
            time_str = ts.strftime('%H:%M:%S') if isinstance(ts, datetime) else str(ts)
            trade_type = trade.get('type', 'N/A').upper()
            price_str = f"{trade.get('price', 0.0):.6f}"
            conf_str = f"{trade.get('confidence', 0.0):.1%}" if trade.get('confidence') is not None else "N/A"
            reason_roi_str = ""
            if trade_type == "SELL":
                roi = trade.get('roi_percent', 0.0)
                reason_roi_str = f"[{'green' if roi >= 0 else 'red'}]{roi:.2f}%[/{'green' if roi >= 0 else 'red'}]"
            elif trade.get('reason'):
                 reason_roi_str = trade.get('reason')
            trade_log_table.add_row(time_str, trade_type, price_str, conf_str, Text.from_markup(reason_roi_str, overflow="fold"))
        layout["trade_log_display"].update(trade_log_table)
    else:
        layout["trade_log_display"].update(Panel(Text("No trades yet in this session.", justify="center"), title="📜 Trade Log", border_style="dim"))
    return layout

async def run_watch_mode(token_mint: str):
    """Runs continuous monitoring and paper trading for a token using Rich Live."""
    initial_features, initial_token_symbol = await fetch_features_for_token(token_mint)
    display_name_init = f"{initial_token_symbol} ({token_mint[:8]})" if initial_token_symbol and initial_token_symbol != "N/A" else token_mint[:8]

    # Get stop loss configuration from user
    _cprint(Panel("📉 Stop Loss Configuration", border_style="cyan"))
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
                _cprint("❌ Please enter a value between 0 and 50.", style="bold red")
        except ValueError:
            _cprint("❌ Please enter a valid number.", style="bold red")
    
    stop_loss_enabled = stop_loss_percentage > 0
    stop_loss_text = f"{stop_loss_percentage}%" if stop_loss_enabled else "Disabled"
    
    _cprint(Panel(f"🚀 Starting Paper Trading Watch Mode for [cyan]{display_name_init}[/cyan]\n"
                  f"📉 Adaptive Stop Loss: [yellow]{stop_loss_text}[/yellow]\n"
                  f"Press [bold]Ctrl+C[/bold] to stop.",
                  title="[Paper Trading Watch Mode]", border_style="yellow"), justify="center")

    is_holding: bool = False
    buy_price: Optional[float] = None
    buy_confidence: Optional[float] = None
    buy_timestamp: Optional[datetime] = None
    highest_price_while_holding: Optional[float] = None  # Track highest price for stop loss
    current_price_for_roi: Optional[float] = initial_features.get("price")
    session_trades: List[Dict[str, Any]] = []
    cumulative_session_roi: float = 0.0
    prev_class: Optional[str] = None
    prev_conf: Optional[float] = None
    
    initial_layout = _build_watch_mode_layout(
        token_mint, initial_token_symbol, initial_features, None, None, None, # None for initial predictions
        is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
        session_trades, cumulative_session_roi, highest_price_while_holding, 
        stop_loss_percentage, stop_loss_enabled
    )
    initial_layout["main_info"].update( # Temporary message while first prediction is fetched
        Panel(Text("Fetching initial prediction & data...", justify="center"), 
              title=f"👀 Watching & Paper Trading {display_name_init}...", 
              border_style="yellow")
    )

    refresh_interval_seconds = 1
    ui_refresh_rate = 1
    server_down_warning_interval = 10  # Only warn about server down every 10 seconds
    last_server_warning_time = 0
    
    current_features: Dict[str, Any] = initial_features # Start with already fetched features
    previous_features: Optional[Dict[str, Any]] = None # No previous features for the very first actual display cycle
    current_prediction: Optional[Dict[str, Any]] = None 
    previous_prediction: Optional[Dict[str, Any]] = None

    with Live(initial_layout, console=console, refresh_per_second=ui_refresh_rate, vertical_overflow="visible") as live:
        try:
            # Initial fetch and display
            current_prediction = await fetch_prediction(current_features)
            current_price_for_roi = current_features.get("price")
            live.update(_build_watch_mode_layout(
                token_mint, initial_token_symbol, current_features, current_prediction,
                previous_features, previous_prediction, 
                is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                session_trades, cumulative_session_roi, highest_price_while_holding,
                stop_loss_percentage, stop_loss_enabled
            ))

            while True:
                previous_features = current_features
                previous_prediction = current_prediction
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
                
                # Check if server is healthy before making prediction request
                current_time = time.time()
                if not is_server_running():
                    if current_time - last_server_warning_time > server_down_warning_interval:
                        last_server_warning_time = current_time
                    current_prediction = None
                else:
                    current_prediction = await fetch_prediction(current_features)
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



                    # BUY: any time prediction says PROFIT and we are not already in.
                    if not is_holding and pred_class.lower() == "profit":
                        is_holding = True
                        buy_price = current_price_for_roi
                        buy_confidence = pred_conf
                        buy_timestamp = datetime.now()
                        highest_price_while_holding = current_price_for_roi  # Initialize highest price
                        trade_info = {
                            "type": "BUY", "price": buy_price, "confidence": buy_confidence,
                            "timestamp": buy_timestamp, "reason": "PROFIT prediction"
                        }
                        session_trades.append(trade_info)
                        _cprint(f"[bold green]PAPER BUY[/bold green]: {display_name_init} at {buy_price:.6f}, Confidence: {buy_confidence:.1%}")

                    # SELL: Check multiple conditions for selling, but first update highest price
                    if is_holding and buy_price is not None:
                        # Update highest price while holding for stop loss tracking
                        if highest_price_while_holding is not None and current_price_for_roi > highest_price_while_holding:
                            highest_price_while_holding = current_price_for_roi
                        should_sell = False
                        sell_reason = ""
                        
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
                        
                        # 3. If still predicting profit but confidence dropped by more than 0.5%, sell
                        elif not should_sell and pred_class.lower() == "profit" and prev_conf is not None:
                            confidence_drop = prev_conf - pred_conf
                            if confidence_drop > 0.005:  # More than 0.5% confidence drop
                                should_sell = True
                                sell_reason = f"Profit confidence dropped by {confidence_drop:.1%}"
                        
                        if should_sell:
                            sell_price = current_price_for_roi
                            roi_percent = ((sell_price - buy_price) / buy_price) * 100
                            cumulative_session_roi += roi_percent
                            trade_info = {
                                "type": "SELL", "price": sell_price, "confidence": pred_conf,
                                "timestamp": datetime.now(), "buy_price": buy_price,
                                "roi_percent": roi_percent, "reason": sell_reason,
                                "highest_price": highest_price_while_holding
                            }
                            session_trades.append(trade_info)
                            _cprint(f"[bold red]PAPER SELL[/bold red]: {display_name_init} at {sell_price:.6f}. ROI: {roi_percent:.2f}%. Reason: {sell_reason}")
                            is_holding = False
                            buy_price = None
                            buy_confidence = None
                            buy_timestamp = None
                            highest_price_while_holding = None  # Reset highest price

                # SELL: If holding but no prediction available (N/A), sell for safety
                elif is_holding and buy_price is not None and (not current_prediction or not pred_class or pred_class.lower() in ["n/a", "na"]):
                    sell_price = current_price_for_roi
                    roi_percent = ((sell_price - buy_price) / buy_price) * 100
                    cumulative_session_roi += roi_percent
                    trade_info = {
                        "type": "SELL", "price": sell_price, "confidence": 0.0,
                        "timestamp": datetime.now(), "buy_price": buy_price,
                        "roi_percent": roi_percent, "reason": "Prediction unavailable (N/A)",
                        "highest_price": highest_price_while_holding
                    }
                    session_trades.append(trade_info)
                    _cprint(f"[bold red]PAPER SELL[/bold red]: {display_name_init} at {sell_price:.6f}. ROI: {roi_percent:.2f}%. Reason: Prediction unavailable")
                    is_holding = False
                    buy_price = None
                    buy_confidence = None
                    buy_timestamp = None
                    highest_price_while_holding = None  # Reset highest price

                live.update(_build_watch_mode_layout(
                    token_mint, initial_token_symbol, current_features, current_prediction,
                    previous_features, previous_prediction,
                    is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                    session_trades, cumulative_session_roi, highest_price_while_holding,
                    stop_loss_percentage, stop_loss_enabled
                ))

        except KeyboardInterrupt:
            live.update(Panel(Text(f"🛑 Paper Trading Watch Mode for [cyan]{display_name_init}[/cyan] stopped.", style="bold yellow", justify="center"), border_style="yellow"))
        except Exception as e:
            logger.error(f"❌ Unexpected error in watch mode for [cyan]{display_name_init}[/cyan]: {e}", extra={"markup":True})
            live.update(Panel(Text(f"Error in watch mode: {e}", style="bold red"), border_style="red"))

async def main():
    server_proc: Optional[subprocess.Popen] = None
    
    _cprint(Panel(Text("📈 Crypto Token Analyzer 📈", justify="center"), title="[bold green]Welcome![/bold green]", border_style="green"))

    if not is_server_running():
        # Automatically start the server without asking
        server_proc = start_inference_server()
        if server_proc and not await wait_for_server(server_proc=server_proc):
            _cprint("[bold red]Failed to start inference server. Please check the logs.[/bold red]")
            if server_proc and server_proc.poll() is None: 
                server_proc.terminate()
            sys.exit(1)
        elif not server_proc: # Failed to even start the process
             _cprint("[bold red]Failed to start server. Please ensure all files are present.[/bold red]")
             sys.exit(1)

    try:
        while True:
            mode_choice = Prompt.ask(
                choices=["1", "2", "exit"],
                default="1",
                console=console,
                show_choices=False, # Custom prompt text below
                prompt="[b]Mode Selection:[/b]\n  [cyan]1.[/cyan] Single Prediction\n  [cyan]2.[/cyan] Watch Mode (continuous updates)\n  [magenta]exit[/magenta] to quit\nEnter choice"
            ).strip().lower()


            if mode_choice == "exit":
                _cprint("👋 Exiting application. Goodbye!", style="bold magenta")
                break

            if mode_choice not in {"1", "2"}:
                _cprint("❌ Invalid choice. Please enter 1, 2, or 'exit'.", style="bold red")
                continue

            token_mint = Prompt.ask("🪙 Enter token mint address").strip()
            if not token_mint or not (32 <= len(token_mint) <= 44): # Basic Solana address length check
                _cprint("❌ Invalid token address format. Please enter a valid Solana mint address.", style="bold red")
                continue

            if mode_choice == "1":
                # Fetch symbol for single prediction as well for consistent display
                _, token_symbol = await fetch_features_for_token(token_mint)
                await process_token_once(token_mint, token_symbol)
            elif mode_choice == "2":
                await run_watch_mode(token_mint)

    finally:
        if server_proc:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _cprint("\nApplication interrupted by user. Exiting.", style="bold yellow")
    except Exception as e:
        _cprint(f"\n[bold red]An unexpected error occurred:[/bold red] {e}")
        console.print_exception(show_locals=True) # Rich traceback
