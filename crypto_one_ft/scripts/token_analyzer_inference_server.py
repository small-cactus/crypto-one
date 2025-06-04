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

# Add parent directory to path
script_dir = Path(__file__).parent.resolve()
project_root = script_dir.parent.parent # crypto-one-ft -> crypto-one
sys.path.append(str(project_root))
sys.path.append(str(script_dir.parent)) # for models/features if they are in crypto_one_ft

# Now we can import from the project
try:
    from crypto_one_ft.models.train import NUM_COLS # Assuming NUM_COLS is a list of feature names
    # If FAST_COLS, SLOW_COLS are needed and defined elsewhere, import them too.
    # from crypto_one_ft.features.feature_builder import FAST_COLS, SLOW_COLS
except ImportError:
    print("Error: Could not import NUM_COLS. Ensure paths are correct and module exists.")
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
    print(f"Warning: Using fallback NUM_COLS with {len(NUM_COLS)} features")


from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- Rich Console and Logging Configuration ---
console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)]
)
logger = logging.getLogger("rich") # Use rich logger

# --- Server and API Configuration ---
INFERENCE_SERVER_HOST = "localhost"
INFERENCE_SERVER_PORT = 8000
INFERENCE_SERVER_URL = f"http://{INFERENCE_SERVER_HOST}:{INFERENCE_SERVER_PORT}"

# Point directly to the actual inference server script
SERVER_SCRIPT = project_root / "crypto_one_ft" / "models" / "inference_server.py"
if not SERVER_SCRIPT.exists():
    # Try alternative path if running from different location
    alt_server_script = project_root / "models" / "inference_server.py"
    if alt_server_script.exists():
        SERVER_SCRIPT = alt_server_script
    else:
        # Last resort - try relative to this script
        alt_server_script2 = script_dir.parent / "models" / "inference_server.py"
        if alt_server_script2.exists():
            SERVER_SCRIPT = alt_server_script2
        else:
            logger.error(f"Could not find inference_server.py at any expected location")
            logger.error(f"Tried: {SERVER_SCRIPT}, {alt_server_script}, {alt_server_script2}")

DEX_URL = "https://api.dexscreener.com/latest/dex/tokens/{}"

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
    available_models = scan_available_models()
    existing_models = {k: v for k, v in available_models.items() if v["exists"]}
    
    if not existing_models:
        _cprint("[bold red]❌ No trained models found in the models directory![/bold red]")
        _cprint("Please train a model first using:")
        _cprint("  • [cyan]./start_training.sh[/cyan]")
        sys.exit(1)
    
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
    
    # Create a beautiful model selection table
    model_table = Table(title="🤖 Available Models", show_header=True, header_style="bold magenta")
    model_table.add_column("ID", style="cyan", width=8)
    model_table.add_column("Model Name", style="green", width=30)
    model_table.add_column("Description", style="white", width=50)
    model_table.add_column("Created", style="yellow", width=15)
    model_table.add_column("Size", style="blue", width=8)
    
    model_keys = list(existing_models.keys())
    for i, (model_key, model_info) in enumerate(existing_models.items(), 1):
        time_ago_str = format_time_ago(model_info["modified"])
        size_str = f"{model_info['size_mb']:.1f} MB"
        model_table.add_row(
            str(i),
            model_info["name"],
            model_info["description"],
            time_ago_str,
            size_str
        )
    
    console.print(model_table)
    
    # Add recommendation based on performance
    _cprint("\n💡 [bold cyan]Recommendations:[/bold cyan]")
    if "balanced" in existing_models:
        _cprint("  ⚖️ [bold green]SMOTE Balanced[/bold green] - BEST PERFORMANCE: 59.2% F1, excellent profit detection")
    if "ensemble" in existing_models:
        _cprint("  🎯 [green]5-Fold Ensemble[/green] - Most stable & consistent predictions")
    if "focal" in existing_models:
        _cprint("  🔥 [yellow]Focal Loss[/yellow] - Good for imbalanced data & rare profits")
    if "optuna" in existing_models:
        _cprint("  🎯 [cyan]Optuna-Optimized[/cyan] - Best hyperparameters found automatically")
    if "capped" in existing_models:
        _cprint("  ⚖️ [blue]Class-Capped[/blue] - Perfect balance, no class bias")
    if "standard" in existing_models:
        _cprint("  📊 [white]Standard[/white] - Fast & simple baseline model")
    
    # Get user selection
    while True:
        try:
            choice = Prompt.ask(
                f"\n🔮 Select model [1-{len(existing_models)}]",
                choices=[str(i) for i in range(1, len(existing_models) + 1)],
                default="1"
            )
            selected_index = int(choice) - 1
            selected_model_key = model_keys[selected_index]
            selected_model = existing_models[selected_model_key]
            
            # Confirm selection
            _cprint(f"\n✅ Selected: [bold green]{selected_model['name']}[/bold green]")
            _cprint(f"📄 {selected_model['description']}")
            
            if Confirm.ask("Proceed with this model?", default=True):
                return selected_model_key
                
        except (ValueError, IndexError):
            _cprint("❌ Invalid selection. Please try again.", style="bold red")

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
                logger.warning(f"Rate limited by DexScreener for [cyan]{token_mint[:8]}[/cyan]... waiting {wait_time}s (retry {retry_count + 1})", extra={"markup": True})
                await asyncio.sleep(wait_time)
                return await fetch_dex_data(client, token_mint, retry_count + 1)
            else:
                logger.warning(f"Max retries reached for DexScreener [cyan]{token_mint[:8]}[/cyan]...", extra={"markup": True})
        elif r.status_code != 404:
            logger.warning(f"DexScreener returned {r.status_code} for [cyan]{token_mint[:8]}[/cyan]...", extra={"markup": True})
    except httpx.TimeoutException:
        logger.error(f"Timeout fetching DEX data for [cyan]{token_mint[:8]}[/cyan].", extra={"markup": True})
    except Exception as e:
        logger.error(f"Error fetching DEX data for [cyan]{token_mint[:8]}[/cyan]: {e}", extra={"markup": True})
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

            logger.info(f"Successfully fetched data from DexScreener for [cyan]{token_mint[:8]} ({token_symbol})[/cyan].", extra={"markup": True})
        else:
            logger.warning(f"No DexScreener data found for [cyan]{token_mint[:8]}[/cyan]. Using default values.", extra={"markup": True})
            # Set defaults for missing data
            features["rsi14"] = 50.0  # Neutral RSI
            features["age_min"] = 1440.0  # Default 1 day
            features["pair_age_log"] = log1p(1440)

    # Log which features were populated vs. defaults
    populated_count = sum(1 for col in NUM_COLS if features.get(col, 0.0) != 0.0)
    logger.info(f"Populated [bold green]{populated_count}/{len(NUM_COLS)}[/bold green] features for [cyan]{token_mint[:8]} ({token_symbol})[/cyan].", extra={"markup": True})
        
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
        # Change to the crypto_one_ft directory to ensure proper imports
        working_dir = SERVER_SCRIPT.parent.parent  # Go to crypto_one_ft directory
        env = os.environ.copy()
        # Ensure PYTHONPATH includes the project directories
        python_path = str(project_root)
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = f"{python_path}{os.pathsep}{env['PYTHONPATH']}"
        else:
            env["PYTHONPATH"] = python_path
            
        logger.info(f"Starting server from directory: {working_dir}")
        logger.info(f"Using Python: {sys.executable}")
        logger.info(f"Selected model: {model_key}")
        
        # Get the model file path
        model_info = AVAILABLE_MODELS.get(model_key, AVAILABLE_MODELS["standard"])
        model_file = model_info["file"]
        
        proc = subprocess.Popen(
            [sys.executable, str(SERVER_SCRIPT), "--model", model_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True, # For easier debugging of server output
            cwd=str(working_dir),  # Run from crypto_one_ft directory
            env=env
        )
        logger.info(f"Inference server process started (PID: {proc.pid}). Waiting for it to become healthy...")
        
        # Check if process started successfully
        time.sleep(1)  # Give it a moment to start
        if proc.poll() is not None:
            # Process already terminated
            stdout, stderr = proc.communicate()
            logger.error(f"[bold red]Server process terminated immediately.[/bold red]", extra={"markup":True})
            if stdout:
                logger.error(f"Server stdout: {stdout}")
            if stderr:
                logger.error(f"Server stderr: {stderr}")
            return None
            
        return proc
    except Exception as e:
        logger.error(f"[bold red]Failed to start inference server: {e}[/bold red]", extra={"markup":True})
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

# --- Main Application Logic with Rich UI ---
async def process_token_once(
    token_mint: str,
    token_symbol: Optional[str], # Symbol is fetched by the caller (main or single mode logic)
    model_key: str = "standard"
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
            model_name = AVAILABLE_MODELS[model_key]["name"]
            return Panel(
                Text(f"Class: {class_name.upper()}\nConfidence: {conf:.1%}\nModel: {model_name}", style=f"bold {pred_color}", justify="center"),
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
    stop_loss_enabled: bool = False,
    model_key: str = "standard",
    server_status: str = "healthy",
    na_grace_remaining: Optional[float] = None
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
    
    # Add server status indicator to title
    server_indicator = ""
    if server_status == "restarting":
        server_indicator = " [🔄 Server Restarting...]"
    elif server_status == "down":
        server_indicator = " [❌ Server Down]"
    elif server_status == "healthy":
        server_indicator = " [✅ Server OK]"
    
    feature_table = Table(title=f"📊 Features for {display_name} [Refreshed: {datetime.now().strftime('%H:%M:%S')}]{server_indicator}", show_header=True, header_style="bold magenta")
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
            model_name = AVAILABLE_MODELS[model_key]["name"]
            return Panel(
                Text(f"Class: {class_name.upper()}\nConfidence: {conf:.1%}\nModel: {model_name}", style=f"bold {pred_color}", justify="center"),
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
        
        # Show N/A grace period warning if active
        if na_grace_remaining is not None and na_grace_remaining > 0:
            status_text.append_text(Text.from_markup(f"\n⏳ [yellow]N/A Grace Period: {na_grace_remaining:.0f}s remaining[/yellow]"))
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

async def run_watch_mode(token_mint: str, model_key: str = "standard"):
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
    
    # Track server restart attempts
    server_restart_attempts = 0
    max_server_restart_attempts = 3
    server_proc: Optional[subprocess.Popen] = None
    
    # Track N/A prediction grace period
    na_prediction_start_time: Optional[float] = None
    na_prediction_grace_period = 10.0  # 10 seconds grace period
    
    initial_layout = _build_watch_mode_layout(
        token_mint, initial_token_symbol, initial_features, None, None, None, # None for initial predictions
        is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
        session_trades, cumulative_session_roi, highest_price_while_holding, 
        stop_loss_percentage, stop_loss_enabled, model_key, "healthy", None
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
    server_status = "healthy"  # Track server status for UI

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
                stop_loss_percentage, stop_loss_enabled, model_key, server_status, None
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
                        logger.warning("⚠️  Inference server appears to be down. Attempting to restart...")
                        last_server_warning_time = current_time
                        
                        # Try to restart the server
                        if server_restart_attempts < max_server_restart_attempts:
                            server_restart_attempts += 1
                            logger.info(f"🔄 Attempting server restart {server_restart_attempts}/{max_server_restart_attempts}...")
                            server_status = "restarting"
                            
                            # Update UI to show restarting status
                            live.update(_build_watch_mode_layout(
                                token_mint, initial_token_symbol, current_features, current_prediction,
                                previous_features, previous_prediction,
                                is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                                session_trades, cumulative_session_roi, highest_price_while_holding,
                                stop_loss_percentage, stop_loss_enabled, model_key, server_status, None
                            ))
                            
                            # Kill any existing server process
                            kill_existing_server()
                            await asyncio.sleep(1)  # Give OS time to free the port
                            
                            # Start new server instance
                            server_proc = start_inference_server(model_key)
                            if server_proc and await wait_for_server(timeout=15, server_proc=server_proc):
                                logger.info("✅ [bold green]Server restarted successfully! Continuing with current holding status.[/bold green]", extra={"markup": True})
                                server_restart_attempts = 0  # Reset counter on successful restart
                                server_status = "healthy"
                                current_prediction = await fetch_prediction(current_features)
                            else:
                                logger.error(f"❌ Failed to restart server (attempt {server_restart_attempts}/{max_server_restart_attempts})")
                                server_status = "down"
                                current_prediction = None
                                
                                # If max attempts reached and we're holding, force sell for safety
                                if server_restart_attempts >= max_server_restart_attempts and is_holding and buy_price is not None:
                                    logger.error("⚠️  [bold red]Max server restart attempts reached. Force selling position for safety.[/bold red]", extra={"markup": True})
                                    sell_price = current_price_for_roi
                                    roi_percent = ((sell_price - buy_price) / buy_price) * 100
                                    cumulative_session_roi += roi_percent
                                    trade_info = {
                                        "type": "SELL", "price": sell_price, "confidence": 0.0,
                                        "timestamp": datetime.now(), "buy_price": buy_price,
                                        "roi_percent": roi_percent, "reason": "Server failure - safety sell",
                                        "highest_price": highest_price_while_holding
                                    }
                                    session_trades.append(trade_info)
                                    _cprint(f"[bold red]FORCED SELL[/bold red]: {display_name_init} at {sell_price:.6f}. ROI: {roi_percent:.2f}%. Reason: Server failure")
                                    is_holding = False
                                    buy_price = None
                                    buy_confidence = None
                                    buy_timestamp = None
                                    highest_price_while_holding = None
                        else:
                            logger.error("❌ Max server restart attempts exceeded. Predictions unavailable.")
                            current_prediction = None
                    else:
                        current_prediction = None
                else:
                    # Server is running, reset restart counter
                    if server_restart_attempts > 0:
                        server_restart_attempts = 0
                    if server_status != "healthy":
                        server_status = "healthy"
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

                    # Debug: log prediction details (only occasionally to avoid spam)
                    import random
                    if random.random() < 0.1:  # Log ~10% of predictions for debugging
                        logger.debug(f"Prediction debug - class: '{pred_class}', conf: {pred_conf:.3f}, is_holding: {is_holding}")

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
                            if confidence_drop > 0.1:  # More than 10% confidence drop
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

                # SELL: If holding but no prediction available (N/A), wait for grace period before selling
                elif is_holding and buy_price is not None and (not current_prediction or not pred_class or pred_class.lower() in ["n/a", "na"]):
                    current_time = time.time()
                    
                    # Start tracking N/A time if not already tracking
                    if na_prediction_start_time is None:
                        na_prediction_start_time = current_time
                        logger.warning(f"⏳ Prediction unavailable. Starting {na_prediction_grace_period}s grace period before selling...")
                    
                    # Check if grace period has elapsed
                    elif current_time - na_prediction_start_time >= na_prediction_grace_period:
                        # Grace period expired, proceed with sell
                        sell_price = current_price_for_roi
                        roi_percent = ((sell_price - buy_price) / buy_price) * 100
                        cumulative_session_roi += roi_percent
                        trade_info = {
                            "type": "SELL", "price": sell_price, "confidence": 0.0,
                            "timestamp": datetime.now(), "buy_price": buy_price,
                            "roi_percent": roi_percent, "reason": f"Prediction unavailable for {na_prediction_grace_period}s",
                            "highest_price": highest_price_while_holding
                        }
                        session_trades.append(trade_info)
                        _cprint(f"[bold red]PAPER SELL[/bold red]: {display_name_init} at {sell_price:.6f}. ROI: {roi_percent:.2f}%. Reason: Prediction unavailable for {na_prediction_grace_period}s")
                        is_holding = False
                        buy_price = None
                        buy_confidence = None
                        buy_timestamp = None
                        highest_price_while_holding = None  # Reset highest price
                        na_prediction_start_time = None  # Reset N/A tracking
                    else:
                        # Still in grace period
                        remaining_time = na_prediction_grace_period - (current_time - na_prediction_start_time)
                        if int(remaining_time) % 3 == 0:  # Log every 3 seconds to avoid spam
                            logger.info(f"⏳ Waiting {remaining_time:.0f}s more before selling due to N/A prediction...")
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

                live.update(_build_watch_mode_layout(
                    token_mint, initial_token_symbol, current_features, current_prediction,
                    previous_features, previous_prediction,
                    is_holding, buy_price, buy_confidence, buy_timestamp, current_price_for_roi,
                    session_trades, cumulative_session_roi, highest_price_while_holding,
                    stop_loss_percentage, stop_loss_enabled, model_key, server_status, na_grace_remaining
                ))

        except KeyboardInterrupt:
            live.update(Panel(Text(f"🛑 Paper Trading Watch Mode for [cyan]{display_name_init}[/cyan] stopped.", style="bold yellow", justify="center"), border_style="yellow"))
            _cprint("\nReturning to main menu...")
        except Exception as e:
            logger.error(f"❌ Unexpected error in watch mode for [cyan]{display_name_init}[/cyan]: {e}", extra={"markup":True})
            live.update(Panel(Text(f"Error in watch mode: {e}", style="bold red"), border_style="red"))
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
    
    _cprint(Panel(Text("📈 Crypto Token Analyzer 📈", justify="center"), title="[bold green]Welcome![/bold green]", border_style="green"))

    # Model selection first
    _cprint(Panel("🤖 First, let's select which trained model to use for predictions.", title="Model Selection", border_style="cyan"))
    selected_model_key = display_model_selection_menu()
    
    if not is_server_running():
        # Start the server with the selected model
        _cprint(f"[yellow]Inference server not running. Starting with {AVAILABLE_MODELS[selected_model_key]['name']}...[/yellow]")
        server_proc = start_inference_server(selected_model_key)
        if server_proc and not await wait_for_server(server_proc=server_proc):
            _cprint("[bold red]Failed to start or connect to the inference server. Exiting.[/bold red]")
            if server_proc and server_proc.poll() is None: 
                server_proc.terminate()
            sys.exit(1)
        elif not server_proc: # Failed to even start the process
             _cprint("[bold red]Failed to initiate server process. Exiting.[/bold red]")
             sys.exit(1)
    else:
        logger.warning("⚠️  [yellow]Inference server is already running. It may be using a different model.[/yellow]", extra={"markup":True})
        if Confirm.ask("Do you want to restart the server with your selected model?", default=True):
            # Kill existing server and restart with selected model
            kill_existing_server()
            time.sleep(1)
            _cprint(f"[yellow]Starting server with {AVAILABLE_MODELS[selected_model_key]['name']}...[/yellow]")
            server_proc = start_inference_server(selected_model_key)
            if server_proc and not await wait_for_server(server_proc=server_proc):
                _cprint("[bold red]Failed to start or connect to the inference server. Exiting.[/bold red]")
                if server_proc and server_proc.poll() is None: 
                    server_proc.terminate()
                sys.exit(1)
        else:
            logger.info("✅ [bold green]Continuing with existing server.[/bold green]", extra={"markup":True})

    try:
        # Display current model info
        current_model = AVAILABLE_MODELS[selected_model_key]
        model_info_panel = Panel(
            f"🤖 [bold green]{current_model['name']}[/bold green]\n"
            f"📄 {current_model['description']}",
            title="Current Model",
            border_style="green"
        )
        
        while True:
            _cprint("\nReturning to main menu...")
            console.print(model_info_panel)

            mode_choice = Prompt.ask(
                choices=["1", "2", "3", "exit"],
                default="1",
                console=console,
                show_choices=False, # Custom prompt text below
                prompt="[b]Mode Selection:[/b]\n  [cyan]1.[/cyan] Single Prediction\n  [cyan]2.[/cyan] Watch Mode (continuous updates)\n  [cyan]3.[/cyan] Switch Model\n  [magenta]exit[/magenta] to quit\nEnter choice"
            ).strip().lower()


            if mode_choice == "exit":
                _cprint("👋 Exiting application. Goodbye!", style="bold magenta")
                break

            if mode_choice == "3":
                # Switch model
                _cprint(Panel("🔄 Switching to a different model...", title="Model Switch", border_style="yellow"))
                new_model_key = display_model_selection_menu()
                
                if new_model_key != selected_model_key:
                    # Kill existing server and restart with new model
                    _cprint("🔄 Restarting server with new model...")
                    kill_existing_server()
                    time.sleep(1)
                    
                    server_proc = start_inference_server(new_model_key)
                    if server_proc and await wait_for_server(server_proc=server_proc):
                        selected_model_key = new_model_key
                        current_model = AVAILABLE_MODELS[selected_model_key]
                        model_info_panel = Panel(
                            f"🤖 [bold green]{current_model['name']}[/bold green]\n"
                            f"📄 {current_model['description']}",
                            title="Current Model",
                            border_style="green"
                        )
                        _cprint("✅ [bold green]Model switched successfully![/bold green]")
                    else:
                        _cprint("[bold red]Failed to restart server with new model. Exiting.[/bold red]")
                        if server_proc and server_proc.poll() is None:
                            server_proc.terminate()
                        sys.exit(1)
                else:
                    _cprint("ℹ️ Same model selected. No changes made.")
                continue

            if mode_choice not in {"1", "2"}:
                _cprint("❌ Invalid choice. Please enter 1, 2, 3, or 'exit'.", style="bold red")
                continue

            token_mint = Prompt.ask("🪙 Enter token mint address").strip()
            if not token_mint or not (32 <= len(token_mint) <= 44): # Basic Solana address length check
                _cprint("❌ Invalid token address format. Please enter a valid Solana mint address.", style="bold red")
                continue

            if mode_choice == "1":
                # Fetch symbol for single prediction as well for consistent display
                _, token_symbol = await fetch_features_for_token(token_mint)
                await process_token_once(token_mint, token_symbol, selected_model_key)
            elif mode_choice == "2":
                await run_watch_mode(token_mint, selected_model_key)

    finally:
        if server_proc:
            logger.info("Shutting down local inference server...")
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
                logger.info("Server stopped gracefully.")
            except subprocess.TimeoutExpired:
                logger.warning("Server did not stop in time, killing process.")
                server_proc.kill()
            except Exception as e: # Catch any other exceptions during termination
                logger.error(f"Error during server shutdown: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _cprint("\nApplication interrupted by user. Exiting.", style="bold yellow")
    except Exception as e:
        _cprint(f"\n[bold red]An unexpected error occurred:[/bold red] {e}")
        console.print_exception(show_locals=True) # Rich traceback
