import asyncpg, asyncio, os, aiohttp, json
from collections import defaultdict
from aiolimiter import AsyncLimiter
import logging
import yaml
import time
from rich.console import Console, Group
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.align import Align
from rich.text import Text
from rich.progress import Progress, BarColumn, TextColumn
from rich.rule import Rule
from rich import box
import threading
from crypto_pipeline.utils.rich_logger import RichLogger, console, Panel, Table, ROUNDED, Dashboard
import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Load config
try:
    with open("crypto_pipeline/config.yaml", 'r') as f:
        cfg = yaml.safe_load(f)
    logging.info("Configuration loaded successfully.")
except Exception as e:
    logging.error(f"Error loading config: {e}")
    cfg = {}  # Default empty config

# Environment variables
DB = os.getenv("DB_URL")
API_KEY = os.getenv("HELIUS_API_KEY")

# Fix for base URL to prevent double /rpc
base = os.getenv("HELIUS_RPC_URL", "").rstrip("/")
if base.endswith("/rpc"):  # strip if already present
    base = base[:-4]
DAS_URL = f"{base}/rpc"  # guaranteed single /rpc

# Get ROI thresholds from environment or config
roi_pos = float(os.getenv("ROI_POSITIVE", cfg.get('roi_positive', 0.03)))
roi_neg = float(os.getenv("ROI_NEGATIVE", cfg.get('roi_negative', -0.03)))

# Validate required environment variables
if not all([DB, API_KEY, DAS_URL]):
    logging.critical("Missing required environment variables: DB_URL, HELIUS_API_KEY, HELIUS_RPC_URL")
    if __name__ == "__main__":
        exit(1)

logging.info(f"Using DB: {DB}")
logging.info(f"Using Helius API URL: {DAS_URL}")
logging.info(f"ROI thresholds: positive={roi_pos}, negative={roi_neg}")

# Rate limiter for Helius API calls (increased for faster processing)
BATCH_LIM = AsyncLimiter(50, 1)  # 50 calls/second for faster processing

console = Console()

# === BEAUTIFUL LIVE DASHBOARD SETUP ===
class Stats:
    def __init__(self):
        self.total_swaps_processed = 0
        self.total_swaps_skipped = 0
        self.total_errors = 0
        self.last_error = None
        self.status_message = "[yellow]Starting...[/yellow]"
        self.status_color = "yellow"
        self.errors = []  # List of error messages to show in dashboard
        self.lock = threading.Lock()  # For thread safety

    def inc(self, attr, n=1):
        with self.lock:
            setattr(self, attr, getattr(self, attr) + n)

    def set_status(self, message, color="yellow"):
        with self.lock:
            self.status_message = message
            self.status_color = color
        dashboard.set_status(message, color)
        dashboard.add_action(f"Status: {message}", style=color)

    def add_error(self, message):
        with self.lock:
            self.errors.append(message)
            self.total_errors += 1
            if len(self.errors) > 3:
                self.errors = self.errors[-3:]
        dashboard.add_error(message)
        dashboard.add_action(f"Error: {message}", style="red")

    def summary_table(self):
        table = Table(title="Price Worker Stats", box=ROUNDED, style="bold cyan")
        table.add_column("Metric", style="bold yellow")
        table.add_column("Count", style="bold white")
        table.add_row("Swaps Processed", str(self.total_swaps_processed))
        table.add_row("Swaps Skipped", str(self.total_swaps_skipped))
        table.add_row("Errors", str(self.total_errors))
        return table

# Initialize rich logger, dashboard, and stats
rich_log = RichLogger("price_worker")
dashboard = Dashboard(stats_obj=None)
stats = Stats()
dashboard.stats = stats  # Link dashboard to stats

# === HISTORICAL PRICE DATA LIMITATIONS ===
# 
# IMPORTANT: Helius API does NOT provide historical price data!
# The getAsset API only returns current prices for Jupiter-verified tokens.
# This is why all our ROI calculations currently show 0% - we have current 
# prices but no historical prices to compare against.
#
# REAL SOLUTIONS FOR HISTORICAL PRICING:
# 
# 1. EXTERNAL APIS:
#    - CoinGecko API: /coins/{id}/history?date=31-12-2017
#    - CoinMarketCap API: historical endpoints
#    - DexScreener API: chart data endpoints  
#    - Jupiter API: may have some historical data
#
# 2. DEX PRICE FEEDS:
#    - Pyth Network: price history for supported tokens
#    - Switchboard: oracle price feeds with history
#    - Raydium: pool price history via transaction parsing
#
# 3. BUILD OUR OWN:
#    - Run price_worker continuously to accumulate price snapshots
#    - Store in price_history table over time
#    - Query historical data from our own database
#
# 4. TRANSACTION PARSING:
#    - Extract prices from actual swap transactions
#    - Use AMM pool ratios at specific block times
#    - Calculate implied prices from DEX trades
#
# CURRENT STATUS: Using placeholder/fake data until proper historical
# price integration is implemented.

async def helius_batch(session, mints):
    """
    Fetch asset data in batch from Helius DAS API.
    Args:
        session: aiohttp client session
        mints: list of token mint addresses (max 256)
    Returns:
        Dictionary mapping mint addresses to asset data
    """
    logging.info(f"helius_batch: Requesting data for {len(mints)} mints. First 5: {mints[:5]}")
    payload = {
        "jsonrpc": "2.0",
        "id": "getAssetBatch",
        "method": "getAssetBatch",
        "params": {"ids": mints},
    }
    url = f"{DAS_URL}?api-key={API_KEY}"
    text_response_sample = "No response yet"
    status_code = -1

    try:
        async with BATCH_LIM, session.post(url, json=payload, timeout=20) as r:
            status_code = r.status
            text = await r.text()
            text_response_sample = text[:1000] # Log a larger sample of the raw text
            logging.info(f"helius_batch: Received status {status_code}. Raw response sample: {text_response_sample}...")
            r.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
            data = json.loads(text)
    except aiohttp.ClientResponseError as e:
        logging.error(f"helius_batch: HTTP error {e.status} for mints {mints[:5]}... - {e.message}. Response: {text_response_sample}")
        return {}
    except asyncio.TimeoutError:
        logging.error(f"helius_batch: Timeout error for mints {mints[:5]}...")
        return {}
    except Exception as e:
        logging.error(f"helius_batch: Generic error fetching/parsing for mints {mints[:5]}...: {e}. Status: {status_code}. Response: {text_response_sample}")
        return {}

    if "error" in data:
        helius_error_message = data['error'].get('message', 'Unknown Helius error')
        logging.warning(f"helius_batch: Helius API returned an error: {helius_error_message}. Mints (first 5): {mints[:5]}")
        return {}

    result_list = data.get("result")
    if result_list is None:
        logging.warning(f"helius_batch: Helius returned null or missing 'result' field. Full response data: {json.dumps(data)[:500]}... Mints (first 5): {mints[:5]}")
        return {}
    
    if not isinstance(result_list, list):
        logging.warning(f"helius_batch: Unexpected 'result' type: {type(result_list)}. Expected list. Data: {str(result_list)[:500]}... Mints (first 5): {mints[:5]}")
        return {}

    logging.info(f"helius_batch: Received 'result' list with {len(result_list)} items. Mints requested: {len(mints)}.")
    # Log the full result list if it's not excessively long, or a good portion of it, to see the nulls
    try:
        logging.info(f"helius_batch: Full 'result' list (or sample): {json.dumps(result_list[:50]) if len(result_list) > 50 else json.dumps(result_list)}...")
    except TypeError as e:
        logging.error(f"helius_batch: Error trying to json.dumps result_list for logging: {e}. result_list sample: {str(result_list)[:500]}")

    # Correlate requested mints with results, especially to see which ones are null
    # Helius *should* return results in the same order as requested IDs, with null for not found.
    processed_assets = {}
    null_results_count = 0
    valid_results_count = 0
    
    if len(mints) == len(result_list):
        logging.info("helius_batch: Length of mints matches length of results. Correlating...")
        for i, asset_data in enumerate(result_list):
            mint_id = mints[i]
            if asset_data is None:
                null_results_count += 1
                if null_results_count <= 10: # Log first few nulls for diagnosis
                    logging.info(f"helius_batch: Result for mint {mint_id} (index {i}) is null.")
            elif isinstance(asset_data, dict) and "id" in asset_data:
                if asset_data["id"] == mint_id: # Double check ID matching
                    processed_assets[mint_id] = asset_data
                    valid_results_count +=1
                else:
                    # This case should ideally not happen if Helius preserves order and IDs
                    logging.warning(f"helius_batch: ID mismatch! Requested mint {mint_id} at index {i}, but got asset with ID {asset_data.get('id')}. Storing by actual ID.")
                    processed_assets[asset_data["id"]] = asset_data # Store by the ID we got
                    valid_results_count +=1 # Still a valid asset, just mismatched
            else:
                # This means the item wasn't None, but also not a valid asset dict with an ID
                logging.warning(f"helius_batch: Invalid data structure for mint {mint_id} (index {i}): {str(asset_data)[:200]}...") 
    else:
        # This is a more problematic case - lengths don't match. Fallback to old filtering.
        logging.warning(f"helius_batch: Length of mints ({len(mints)}) does not match length of results ({len(result_list)}). Falling back to basic filtering. This may indicate an API issue or bug.")
        valid_assets_fallback = [a for a in result_list if a is not None and isinstance(a, dict) and "id" in a]
        processed_assets = {a["id"]: a for a in valid_assets_fallback}
        null_results_count = len(result_list) - len(processed_assets)
        valid_results_count = len(processed_assets)

    logging.info(f"helius_batch: Finished processing results. Valid assets found: {valid_results_count}. Null/Invalid results: {null_results_count}.")
    if not processed_assets:
        logging.warning(f"helius_batch: No valid assets were processed from this batch. Mints (first 5): {mints[:5]}")
        
    return processed_assets

async def fetch_single_asset(session, mint):
    """
    Fetch a single asset from Helius using getAsset (for one-at-a-time processing).
    Returns the asset dict or None.
    """
    payload = {
        "jsonrpc": "2.0",
        "id": "getAsset",
        "method": "getAsset",
        "params": {
            "id": mint,
            "displayOptions": {"showFungible": True}
        },
    }
    url = f"{DAS_URL}?api-key={API_KEY}"
    try:
        async with session.post(url, json=payload, timeout=20) as r:
            text = await r.text()
            rich_log.debug(f"Raw response for {mint}: {text[:300]}...")
            data = json.loads(text)
            if "result" in data and isinstance(data["result"], dict):
                rich_log.debug(f"✅ Successfully fetched asset data for {mint}")
                return data["result"]
            else:
                rich_log.warning(f"❌ No result for mint {mint}. Response: {text[:300]}...")
                return None
    except Exception as e:
        rich_log.error(f"❌ Error fetching single asset for mint {mint}: {e}")
        return None

async def fetch_price_for_swap(session, mint):
    """
    Fetch price for a single swap using getAsset with CORRECT parsing.
    
    Based on our API testing, the structure is:
    result.token_info.price_info.price_per_token
    
    Returns (price, context_tuple) or (None, None) if not found.
    """
    asset = await fetch_single_asset(session, mint)
    if asset is None:
        rich_log.info(f"❌ No asset data returned for {mint}")
        return None, None
    
    # FIXED: Parse price using the correct API structure
    token_info = asset.get("token_info", {})
    price_info = token_info.get("price_info", {})
    price_per_token = price_info.get("price_per_token")
    
    rich_log.debug(f"🔍 Token info structure for {mint}: {list(token_info.keys()) if token_info else 'None'}")
    rich_log.debug(f"🔍 Price info for {mint}: {price_info}")
    
    if price_per_token is not None:
        try:
            price_value = float(price_per_token)
            
            # Get additional context data
            liquidity = token_info.get("liquidity", 0)
            volume = token_info.get("volume24h", 0) 
            fdv = token_info.get("fdv", 0)
            first_seen = token_info.get("firstSeenSlot", 0)
            
            # Convert to proper types with error handling
            try:
                liquidity = float(liquidity) if liquidity is not None else 0.0
                volume = float(volume) if volume is not None else 0.0
                fdv = float(fdv) if fdv is not None else 0.0
                first_seen = int(first_seen) if first_seen is not None else 0
            except (ValueError, TypeError):
                liquidity, volume, fdv, first_seen = 0.0, 0.0, 0.0, 0
            
            rich_log.info(f"💰 SUCCESS! Found price for {mint}: ${price_value:.6f}")
            return price_value, (liquidity, volume, fdv, first_seen)
            
        except Exception as e:
            rich_log.error(f"❌ Error converting price for {mint}: {e}")
            return None, None
    else:
        rich_log.warning(f"❌ No price_per_token found for {mint}. Token info keys: {list(token_info.keys()) if token_info else 'None'}")
        return None, None

async def fetch_historical_price(session, mint, target_date):
    """
    Fetch historical price for a mint at a specific date.
    
    TODO: This is a placeholder for future historical price fetching.
    Current options:
    1. Build our own price history by running price_worker continuously
    2. Integrate with CoinGecko/CoinMarketCap historical APIs  
    3. Use DeFi price feeds with historical data
    4. Store price snapshots and interpolate
    
    Args:
        session: aiohttp session
        mint: token mint address
        target_date: datetime when we want the price
        
    Returns:
        (price, confidence) tuple or (None, 0)
    """
    rich_log.warning(f"Historical price fetch not implemented yet for {mint} at {target_date}")
    
    # For now, return None to indicate no historical price available
    # In the future, this could:
    # - Query a price_history table we build over time
    # - Call external APIs with historical data
    # - Interpolate from nearby price points
    
    return None, 0

async def validate_price_data(mint, price, context=None):
    """
    Validate price data quality for ML training.
    
    Args:
        mint: token mint address  
        price: price value to validate
        context: optional context tuple (liquidity, volume, fdv, first_seen)
        
    Returns:
        (is_valid, confidence_score, issues) tuple
    """
    issues = []
    confidence = 1.0
    
    # Basic price validation
    if price is None or price <= 0:
        return False, 0.0, ["Invalid or zero price"]
    
    # Check for reasonable price ranges (avoid obvious data errors)
    if price > 1000000:  # > $1M per token is suspicious
        issues.append("Extremely high price (>$1M)")
        confidence *= 0.5
        
    if price < 0.000000001:  # < 1 gwei is suspicious  
        issues.append("Extremely low price (<1 gwei)")
        confidence *= 0.7
    
    # Validate context if available
    if context:
        liquidity, volume, fdv, first_seen = context
        
        # Low liquidity tokens are riskier for ML
        if liquidity and liquidity < 1000:  # < $1K liquidity
            issues.append("Low liquidity (<$1K)")
            confidence *= 0.8
            
        # Very new tokens might have unstable prices
        if first_seen and first_seen > 0:
            # This would need slot-to-time conversion for proper validation
            pass
            
        # Check for reasonable FDV
        if fdv and fdv > 1000000000000:  # > $1T FDV is suspicious
            issues.append("Extremely high FDV (>$1T)")
            confidence *= 0.6
    
    is_valid = confidence > 0.3  # Require at least 30% confidence
    
    if issues:
        rich_log.warning(f"Price validation issues for {mint}: {', '.join(issues)} (confidence: {confidence:.2%})")
    
    return is_valid, confidence, issues

async def get_price_with_quality_check(session, mint, target_date=None):
    """
    Fetch price with comprehensive quality checking for ML training.
    
    Args:
        session: aiohttp session
        mint: token mint address
        target_date: optional datetime for historical price
        
    Returns:
        (price, context, quality_info) tuple
    """
    quality_info = {
        'source': 'unknown',
        'confidence': 0.0,
        'issues': [],
        'is_historical': target_date is not None
    }
    
    if target_date:
        # Try to get historical price
        price, confidence = await fetch_historical_price(session, mint, target_date)
        quality_info['source'] = 'historical_api'
        quality_info['confidence'] = confidence
        
        if price is None:
            rich_log.info(f"No historical price available for {mint} at {target_date}, falling back to current")
            # Fallback to current price
            price, context = await fetch_price_for_swap(session, mint)
            quality_info['source'] = 'current_fallback'
        else:
            context = None  # Historical APIs might not have full context
    else:
        # Get current price
        price, context = await fetch_price_for_swap(session, mint)
        quality_info['source'] = 'current_helius'
    
    # Validate the price data
    is_valid, confidence, issues = await validate_price_data(mint, price, context)
    quality_info['confidence'] = min(quality_info['confidence'], confidence) if quality_info['confidence'] > 0 else confidence
    quality_info['issues'] = issues
    quality_info['is_valid'] = is_valid
    
    rich_log.info(f"Price quality check for {mint}: valid={is_valid}, confidence={confidence:.2%}, source={quality_info['source']}")
    
    return price, context, quality_info

async def ensure_tables(conn):
    """
    Ensure all required database tables and columns exist.
    
    Args:
        conn: asyncpg connection
    """
    logging.info("Ensuring required database tables and columns exist")
    
    try:
        # Add columns to raw_swaps for on-chain analysis
        await conn.execute("""
            ALTER TABLE raw_swaps
              ADD COLUMN IF NOT EXISTS price_out_usd_at_trade DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS price_out_usd_tplus24h DOUBLE PRECISION, 
              ADD COLUMN IF NOT EXISTS roi_24h DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS label_3cls SMALLINT,
              ADD COLUMN IF NOT EXISTS price_in_sol DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS swap_type TEXT,
              ADD COLUMN IF NOT EXISTS token_delta DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS sol_delta DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS analysis_source TEXT DEFAULT 'on_chain',
              ADD COLUMN IF NOT EXISTS last_attempt TIMESTAMPTZ;
        """)
        
        # Create index for faster queries on new columns
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_swaps_price_null
              ON raw_swaps (mint_out)
              WHERE price_out_usd_at_trade IS NULL;
        """)
        
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_swaps_sol_price_null
              ON raw_swaps (mint_out)
              WHERE price_in_sol IS NULL;
        """)
        
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_swaps_wallet_mint_time
              ON raw_swaps (wallet_pk, mint_out, block_time);
        """)
        
        # Create token_context table if it doesn't exist
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS token_context (
              mint TEXT PRIMARY KEY,
              liquidity_24h DOUBLE PRECISION,
              volume_24h DOUBLE PRECISION,
              fdv DOUBLE PRECISION,
              first_seen_slot BIGINT,
              fetched_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        
        # Create matched_trades table for tracking buy/sell pairs
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS matched_trades (
              id BIGSERIAL PRIMARY KEY,
              buy_swap_id BIGINT NOT NULL REFERENCES raw_swaps(id),
              sell_swap_id BIGINT NOT NULL REFERENCES raw_swaps(id),
              wallet_address TEXT NOT NULL,
              token_mint TEXT NOT NULL,
              buy_time TIMESTAMPTZ NOT NULL,
              sell_time TIMESTAMPTZ NOT NULL,
              buy_price_sol DOUBLE PRECISION NOT NULL,
              sell_price_sol DOUBLE PRECISION NOT NULL,
              roi_pct DOUBLE PRECISION NOT NULL,
              label_3cls SMALLINT NOT NULL,
              hold_duration_hours DOUBLE PRECISION NOT NULL,
              created_at TIMESTAMPTZ DEFAULT NOW(),
              
              -- Constraints
              CONSTRAINT matched_trades_valid_roi CHECK (roi_pct > -1.0 AND roi_pct < 100.0),
              CONSTRAINT matched_trades_valid_label CHECK (label_3cls IN (-1, 0, 1)),
              CONSTRAINT matched_trades_positive_prices CHECK (buy_price_sol > 0 AND sell_price_sol > 0),
              CONSTRAINT matched_trades_valid_duration CHECK (hold_duration_hours >= 0),
              
              -- Unique constraint to prevent duplicate matches
              UNIQUE(buy_swap_id, sell_swap_id)
            );
        """)
        
        # Indexes for matched_trades
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_matched_trades_wallet_token
              ON matched_trades (wallet_address, token_mint);
        """)
        
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_matched_trades_roi
              ON matched_trades (roi_pct DESC);
        """)
        
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_matched_trades_time
              ON matched_trades (sell_time DESC);
        """)
        
        # Add index on fetched_at to efficiently find stale token context
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_token_context_fetched_at
              ON token_context (fetched_at);
        """)
        
        logging.info("Database schema verified/updated successfully with on-chain analysis support")
    except Exception as e:
        logging.error(f"Error ensuring database tables: {e}", exc_info=True)
        raise

async def setup_price_history_tables(conn):
    """
    Create tables for tracking price history over time.
    This enables us to build our own historical price database for better ML training.
    """
    rich_log.info("Setting up price history tracking tables")
    
    try:
        # Table to store price snapshots over time
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS price_history (
                id BIGSERIAL PRIMARY KEY,
                mint TEXT NOT NULL,
                price_usd DOUBLE PRECISION NOT NULL,
                liquidity_usd DOUBLE PRECISION,
                volume_24h_usd DOUBLE PRECISION,
                fdv_usd DOUBLE PRECISION,
                source TEXT NOT NULL DEFAULT 'helius',
                confidence_score DOUBLE PRECISION DEFAULT 1.0,
                recorded_at TIMESTAMPTZ DEFAULT NOW(),
                block_slot BIGINT,
                
                -- Constraints
                CONSTRAINT price_history_positive_price CHECK (price_usd > 0),
                CONSTRAINT price_history_valid_confidence CHECK (confidence_score >= 0 AND confidence_score <= 1)
            );
        """)
        
        # Indexes for efficient querying
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_history_mint_time 
            ON price_history (mint, recorded_at DESC);
        """)
        
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_history_time 
            ON price_history (recorded_at DESC);
        """)
        
        # Table to track which tokens we should monitor for price history
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS price_monitoring (
                mint TEXT PRIMARY KEY,
                last_recorded TIMESTAMPTZ,
                priority INTEGER DEFAULT 1,  -- Higher = more important to track
                enabled BOOLEAN DEFAULT TRUE,
                added_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        
        rich_log.info("Price history tables created successfully")
        
    except Exception as e:
        rich_log.error(f"Error setting up price history tables: {e}")
        raise

async def store_price_snapshot(conn, mint, price, context=None, quality_info=None):
    """
    Store a price snapshot for historical tracking.
    
    Args:
        conn: database connection
        mint: token mint address
        price: current price in USD
        context: optional (liquidity, volume, fdv, first_seen) tuple
        quality_info: optional quality metadata
    """
    try:
        liquidity = context[0] if context else None
        volume = context[1] if context else None  
        fdv = context[2] if context else None
        source = quality_info.get('source', 'helius') if quality_info else 'helius'
        confidence = quality_info.get('confidence', 1.0) if quality_info else 1.0
        
        await conn.execute("""
            INSERT INTO price_history 
                (mint, price_usd, liquidity_usd, volume_24h_usd, fdv_usd, source, confidence_score)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
        """, mint, price, liquidity, volume, fdv, source, confidence)
        
        # Update monitoring table
        await conn.execute("""
            INSERT INTO price_monitoring (mint, last_recorded)
            VALUES ($1, NOW())
            ON CONFLICT (mint) DO UPDATE SET 
                last_recorded = NOW()
        """, mint)
        
        rich_log.debug(f"Stored price snapshot for {mint}: ${price:.6f}")
        
    except Exception as e:
        rich_log.error(f"Error storing price snapshot for {mint}: {e}")

async def get_historical_price_from_db(conn, mint, target_time, tolerance_hours=24):
    """
    Get historical price from our own price_history table.
    
    Args:
        conn: database connection
        mint: token mint address
        target_time: datetime to find price for
        tolerance_hours: how many hours +/- to search
        
    Returns:
        (price, actual_time, confidence) tuple or (None, None, 0)
    """
    try:
        # Look for prices within tolerance window
        result = await conn.fetchrow("""
            SELECT price_usd, recorded_at, confidence_score,
                   ABS(EXTRACT(EPOCH FROM (recorded_at - $2))) AS time_diff_seconds
            FROM price_history 
            WHERE mint = $1 
            AND recorded_at BETWEEN $2 - INTERVAL '%s hours' AND $2 + INTERVAL '%s hours'
            ORDER BY time_diff_seconds ASC
            LIMIT 1
        """ % (tolerance_hours, tolerance_hours), mint, target_time)
        
        if result:
            price = result['price_usd']
            actual_time = result['recorded_at']
            confidence = result['confidence_score']
            time_diff_hours = result['time_diff_seconds'] / 3600
            
            # Reduce confidence based on time distance
            time_penalty = min(time_diff_hours / tolerance_hours, 1.0)
            adjusted_confidence = confidence * (1.0 - 0.5 * time_penalty)
            
            rich_log.info(f"Found historical price for {mint}: ${price:.6f} at {actual_time} (diff: {time_diff_hours:.1f}h, confidence: {adjusted_confidence:.2%})")
            return price, actual_time, adjusted_confidence
        else:
            rich_log.debug(f"No historical price found for {mint} near {target_time}")
            return None, None, 0
            
    except Exception as e:
        rich_log.error(f"Error querying historical price for {mint}: {e}")
        return None, None, 0

async def calculate_roi_from_history(conn, mint, trade_time, roi_window_hours=24):
    """
    Calculate ROI using historical price data from our database.
    
    Args:
        conn: database connection
        mint: token mint address  
        trade_time: when the trade happened
        roi_window_hours: how many hours later to measure ROI
        
    Returns:
        (roi, price_at_trade, price_later, confidence) tuple
    """
    try:
        # Get price at trade time
        price_at_trade, _, conf1 = await get_historical_price_from_db(conn, mint, trade_time, tolerance_hours=2)
        
        if price_at_trade is None:
            rich_log.warning(f"No price at trade time for {mint} at {trade_time}")
            return None, None, None, 0
        
        # Get price after ROI window
        target_time = trade_time + datetime.timedelta(hours=roi_window_hours)
        price_later, _, conf2 = await get_historical_price_from_db(conn, mint, target_time, tolerance_hours=4)
        
        if price_later is None:
            rich_log.warning(f"No price after {roi_window_hours}h for {mint} at {target_time}")
            return None, price_at_trade, None, conf1
        
        # Calculate ROI
        roi = (price_later - price_at_trade) / price_at_trade
        confidence = min(conf1, conf2)  # Use lowest confidence
        
        rich_log.info(f"Calculated ROI for {mint}: {roi:.4%} (${price_at_trade:.6f} -> ${price_later:.6f}, confidence: {confidence:.2%})")
        return roi, price_at_trade, price_later, confidence
        
    except Exception as e:
        rich_log.error(f"Error calculating ROI from history for {mint}: {e}")
        return None, None, None, 0

async def continuous_price_tracker(pool, refresh_interval=300):
    """
    Continuously track prices for all monitored tokens to build price history.
    This should run as a background task to accumulate historical data.
    
    Args:
        pool: database connection pool
        refresh_interval: seconds between price snapshots
    """
    rich_log.info(f"Starting continuous price tracker (interval: {refresh_interval}s)")
    
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with pool.acquire() as conn:
                    # Get list of tokens to monitor
                    tokens = await conn.fetch("""
                        SELECT DISTINCT mint_out as mint FROM raw_swaps 
                        WHERE mint_out IS NOT NULL
                        AND mint_out NOT IN (SELECT mint FROM skipped_mints)
                        ORDER BY RANDOM()
                        LIMIT 100  -- Track top 100 tokens per cycle
                    """)
                    
                    rich_log.info(f"Tracking prices for {len(tokens)} tokens...")
                    
                    for token_record in tokens:
                        mint = token_record['mint']
                        
                        try:
                            # Get current price with quality check
                            price, context, quality_info = await get_price_with_quality_check(session, mint)
                            
                            if price and quality_info.get('is_valid', False):
                                await store_price_snapshot(conn, mint, price, context, quality_info)
                            
                            # Small delay to avoid overwhelming APIs
                            await asyncio.sleep(0.1)
                            
                        except Exception as e:
                            rich_log.warning(f"Error tracking price for {mint}: {e}")
                            continue
                    
                    rich_log.info("Price tracking cycle completed")
                    
            except Exception as e:
                rich_log.error(f"Error in continuous price tracker: {e}")
                
            await asyncio.sleep(refresh_interval)

# === ON-CHAIN SWAP ANALYSIS FOR ACCURATE ROI ===
#
# BREAKTHROUGH: We don't need USD prices at all!
# Solana's on-chain data gives us everything to compute actual profit/loss:
# 1. Pull exact amounts in/out from swap transaction
# 2. Compute per-token price in base token (SOL/USDC) terms  
# 3. Match buys→sells to calculate real profit/loss
# 4. Label based on actual performance, not fake price data
#
# This eliminates all the historical price fetching complexity and gives
# us ground truth data for ML training!

async def get_transaction_data(session, signature):
    """
    Fetch full transaction data including balance changes.
    
    Args:
        session: aiohttp session
        signature: transaction signature
        
    Returns:
        Transaction metadata with balance changes or None
    """
    payload = {
        "jsonrpc": "2.0",
        "id": "getTransaction",
        "method": "getTransaction", 
        "params": [
            signature,
            {
                "encoding": "jsonParsed",
                "maxSupportedTransactionVersion": 0,
                "commitment": "confirmed"
            }
        ]
    }
    
    url = f"{DAS_URL}?api-key={API_KEY}"
    
    try:
        async with BATCH_LIM, session.post(url, json=payload, timeout=30) as r:
            r.raise_for_status()
            data = await r.json()
            
            if "error" in data:
                rich_log.warning(f"RPC error for tx {signature}: {data['error']}")
                return None
                
            result = data.get("result")
            if not result:
                rich_log.warning(f"No result for tx {signature}")
                return None
                
            # Check if transaction was successful
            if result.get("meta", {}).get("err") is not None:
                rich_log.info(f"Transaction {signature} failed: {result['meta']['err']}")
                return None
                
            rich_log.debug(f"✅ Successfully fetched transaction data for {signature}")
            return result
            
    except Exception as e:
        rich_log.error(f"❌ Error fetching transaction {signature}: {e}")
        return None

def parse_swap_amounts(tx_data, wallet_address, token_mint):
    """
    Parse exact token and SOL amounts from transaction data.
    
    FIXED: Analyze actual balance changes in the transaction rather than 
    trying to match specific wallet token accounts.
    
    Args:
        tx_data: full transaction result from getTransaction
        wallet_address: the wallet that made the swap
        token_mint: the token being swapped
        
    Returns:
        {
            'token_delta': float,  # change in token balance (+ = received, - = sent)
            'sol_delta': float,    # change in SOL balance (+ = received, - = sent)  
            'price_in_sol': float, # price per token in SOL terms
            'swap_type': str,      # 'buy' or 'sell'
            'success': bool
        }
    """
    try:
        meta = tx_data.get("meta", {})
        message = tx_data.get("transaction", {}).get("message", {})
        account_keys = message.get("accountKeys", [])
        
        # Extract pubkeys from account key objects
        pubkeys = []
        for acc in account_keys:
            if isinstance(acc, dict) and 'pubkey' in acc:
                pubkeys.append(acc['pubkey'])
            elif isinstance(acc, str):
                pubkeys.append(acc)
            else:
                rich_log.warning(f"🔍 Unexpected account key format: {acc}")
                
        rich_log.debug(f"🔍 Extracted pubkeys ({len(pubkeys)}): {pubkeys[:5] if pubkeys else 'None'}...")
        
        # Find wallet's account index for SOL balance changes
        try:
            wallet_idx = pubkeys.index(wallet_address)
            rich_log.debug(f"✅ Found wallet at index {wallet_idx}")
        except ValueError:
            rich_log.warning(f"❌ Wallet {wallet_address} not found in transaction pubkeys")
            return {'success': False, 'error': 'wallet_not_found'}
        
        # Get SOL balance changes for the wallet
        pre_balances = meta.get("preBalances", [])
        post_balances = meta.get("postBalances", [])
        
        if len(pre_balances) <= wallet_idx or len(post_balances) <= wallet_idx:
            rich_log.warning(f"Balance data incomplete for wallet index {wallet_idx}")
            return {'success': False, 'error': 'incomplete_balance_data'}
            
        sol_delta_lamports = post_balances[wallet_idx] - pre_balances[wallet_idx]
        sol_delta = sol_delta_lamports / 1e9  # Convert lamports to SOL
        
        # FIXED: Analyze ALL token balance changes for our mint, not just wallet-specific ones
        pre_token_balances = meta.get("preTokenBalances", [])
        post_token_balances = meta.get("postTokenBalances", [])
        
        # Find the largest token balance change for our mint (indicates the main swap)
        max_token_change = 0.0
        token_change_details = None
        
        # Create lookup dictionaries by (account_index, mint) for precise matching
        pre_lookup = {}
        post_lookup = {}
        
        for balance in pre_token_balances:
            if balance.get("mint") == token_mint:
                account_idx = balance.get("accountIndex")
                amount = float(balance.get("uiTokenAmount", {}).get("uiAmount", 0) or 0)
                pre_lookup[account_idx] = amount
                
        for balance in post_token_balances:
            if balance.get("mint") == token_mint:
                account_idx = balance.get("accountIndex") 
                amount = float(balance.get("uiTokenAmount", {}).get("uiAmount", 0) or 0)
                post_lookup[account_idx] = amount
        
        # Calculate changes for each account that had this token
        all_account_indices = set(pre_lookup.keys()) | set(post_lookup.keys())
        
        for account_idx in all_account_indices:
            pre_amount = pre_lookup.get(account_idx, 0.0)
            post_amount = post_lookup.get(account_idx, 0.0)
            change = post_amount - pre_amount
            
            rich_log.debug(f"Token mint {token_mint[:8]}... in account {account_idx}: {pre_amount:.6f} -> {post_amount:.6f} (Δ{change:.6f})")
            
            if abs(change) > abs(max_token_change):
                max_token_change = change
                token_change_details = {
                    'account_idx': account_idx,
                    'pre_amount': pre_amount,
                    'post_amount': post_amount,
                    'change': change
                }
        
        if abs(max_token_change) < 1e-9:  # No meaningful token change
            rich_log.warning(f"No significant token balance change detected for mint {token_mint[:8]}...")
            return {'success': False, 'error': 'no_token_change'}
            
        if abs(sol_delta) < 1e-9:  # No meaningful SOL change
            rich_log.warning(f"No significant SOL balance change detected")
            return {'success': False, 'error': 'no_sol_change'}
        
        # Determine swap type from the perspective of what the wallet did
        # If the largest token change was negative, tokens left the system (wallet sold)
        # If positive, tokens entered the system (wallet bought)
        if max_token_change > 0:
            swap_type = 'buy'  # Tokens increased overall (wallet bought)
        else:
            swap_type = 'sell'  # Tokens decreased overall (wallet sold)
            
        # Calculate price per token
        price_in_sol = abs(sol_delta) / abs(max_token_change)
        
        rich_log.info(f"📊 Parsed swap: {swap_type} {abs(max_token_change):.6f} tokens at {price_in_sol:.9f} SOL/token (SOL Δ: {sol_delta:.6f})")
        rich_log.debug(f"🔍 Token change details: {token_change_details}")
        
        return {
            'token_delta': max_token_change,
            'sol_delta': sol_delta,
            'price_in_sol': price_in_sol,
            'swap_type': swap_type,
            'success': True,
            'token_change_details': token_change_details
        }
        
    except Exception as e:
        rich_log.error(f"Error parsing swap amounts: {e}")
        return {'success': False, 'error': str(e)}

async def analyze_swap_transaction(session, signature, wallet_address, token_mint):
    """
    Analyze a swap transaction to extract trading metrics.
    
    Args:
        session: aiohttp session
        signature: transaction signature
        wallet_address: wallet that made the swap
        token_mint: token being traded
        
    Returns:
        Swap analysis dict with price and type info
    """
    rich_log.info(f"🔍 Analyzing swap transaction: {signature}")
    
    # Fetch transaction data
    tx_data = await get_transaction_data(session, signature)
    if not tx_data:
        return {'success': False, 'error': 'failed_to_fetch_transaction'}
    
    # Parse swap amounts
    swap_analysis = parse_swap_amounts(tx_data, wallet_address, token_mint)
    
    if swap_analysis['success']:
        rich_log.info(f"✅ Successfully analyzed swap {signature}: {swap_analysis['swap_type']} at {swap_analysis['price_in_sol']:.9f} SOL/token")
    else:
        rich_log.warning(f"❌ Failed to analyze swap {signature}: {swap_analysis.get('error', 'unknown')}")
    
    return swap_analysis

def calculate_profitability(buy_price_sol, sell_price_sol, tolerance=1e-9):
    """
    Calculate profitability label based on buy vs sell prices in SOL terms.
    
    Args:
        buy_price_sol: price paid when buying (SOL per token)
        sell_price_sol: price received when selling (SOL per token)
        tolerance: minimum difference to consider profitable/loss
        
    Returns:
        (label, roi_pct, status)
        label: -1 (loss), 0 (neutral), 1 (profit)
        roi_pct: actual ROI percentage
        status: human readable description
    """
    if buy_price_sol <= 0 or sell_price_sol <= 0:
        return 0, 0.0, "invalid_prices"
    
    roi_pct = (sell_price_sol - buy_price_sol) / buy_price_sol
    
    if sell_price_sol > buy_price_sol + tolerance:
        return 1, roi_pct, "profit"
    elif abs(sell_price_sol - buy_price_sol) <= tolerance:
        return 0, roi_pct, "neutral"
    else:
        return -1, roi_pct, "loss"

async def match_buys_to_sells(conn, wallet_address, token_mint, time_window_hours=168):
    """
    Match buy transactions to sell transactions for profit/loss calculation.
    Uses FIFO (First In, First Out) matching.
    Also labels unmatched buys and sells as neutral (label_3cls=0, roi_24h=0).
    
    Args:
        conn: database connection
        wallet_address: wallet to analyze
        token_mint: token to analyze
        time_window_hours: maximum time between buy and sell (default 1 week)
        
    Returns:
        dict: { 
            'paired_trades': list_of_matched_trade_dicts,
            'unmatched_buys_labeled': count_of_newly_labeled_unmatched_buys,
            'unmatched_sells_labeled': count_of_newly_labeled_unmatched_sells
        }
    """
    rich_log.info(f"🔗 Matching buys/sells & labeling unmatched for wallet {wallet_address[:8]}... token {token_mint[:8]}...")
    
    # Initialize return values for the summary
    analysis_summary = {
        'paired_trades': [],
        'unmatched_buys_labeled': 0,
        'unmatched_sells_labeled': 0
    }
    # Log entry into the function with wallet/token
    rich_log.info(f"[MBS_DEBUG] Entered match_buys_to_sells for wallet {wallet_address[:8]}, token {token_mint[:8]}")

    try:
        swaps = await conn.fetch("""
            SELECT tx_sig, block_time, mint_out, wallet_pk, 
                   qty_in, qty_out, price_in_sol, swap_type, id, analysis_source
            FROM raw_swaps
            WHERE wallet_pk = $1 AND mint_out = $2
            AND block_time > NOW() - INTERVAL '%s hours'
            AND tx_sig IS NOT NULL
            ORDER BY block_time ASC
        """ % time_window_hours, wallet_address, token_mint)
        
        rich_log.info(f"[MBS_DEBUG] Wallet {wallet_address[:8]}/{token_mint[:8]}: Fetched {len(swaps)} raw swaps from DB.")

        if not swaps:
            rich_log.info(f"[MBS_DEBUG] No swaps found for wallet {wallet_address[:8]}/{token_mint[:8]} in window. Returning empty summary.")
            return analysis_summary
        
        buys = []
        sells = []
        
        async with aiohttp.ClientSession() as session: # Session for potential re-analysis
            for i, swap_record in enumerate(swaps):
                swap_data = dict(swap_record)
                rich_log.debug(f"[MBS_DEBUG] Processing raw swap {i+1}/{len(swaps)}: id={swap_data['id']}, type={swap_data['swap_type']}, price={swap_data['price_in_sol']}, source={swap_data['analysis_source']}")
                if not swap_data['price_in_sol'] or not swap_data['swap_type']:
                    rich_log.warning(f"[MBS_DEBUG] Re-analyzing swap id={swap_data['id']} for {wallet_address[:8]}/{token_mint[:8]} as price/type was missing.")
                    # Re-analysis logic (ensure it uses the passed conn for DB updates)
                    analysis_result = await analyze_swap_transaction(session, swap_data['tx_sig'], wallet_address, token_mint) # Original analyze_swap_transaction
                    if analysis_result['success']:
                        await conn.execute("""UPDATE raw_swaps SET price_in_sol = $1, swap_type = $2, token_delta = $3, sol_delta = $4, analysis_source = 'on_chain_direct_reanalyzed', last_attempt = NOW() WHERE id = $5""",
                                             analysis_result['price_in_sol'], analysis_result['swap_type'], analysis_result['token_delta'], analysis_result['sol_delta'], swap_data['id'])
                        swap_data.update(analysis_result) # Update local copy for current processing
                        swap_data['analysis_source'] = 'on_chain_direct_reanalyzed'
                        rich_log.info(f"[MBS_DEBUG] Re-analysis success for id={swap_data['id']}: type={swap_data['swap_type']}, price={swap_data['price_in_sol']}")
                    else:
                        rich_log.error(f"[MBS_DEBUG] Failed to re-analyze swap id={swap_data['id']} during matching: {analysis_result.get('error')}")
                        continue # Skip this swap if re-analysis fails
                
                if swap_data['swap_type'] == 'buy':
                    buys.append(swap_data)
                elif swap_data['swap_type'] == 'sell':
                    sells.append(swap_data)
                else:
                    rich_log.warning(f"[MBS_DEBUG] Swap id={swap_data['id']} has unknown type: {swap_data['swap_type']}")

        rich_log.info(f"[MBS_DEBUG] Wallet {wallet_address[:8]}/{token_mint[:8]}: Classified into {len(buys)} buys, {len(sells)} sells.")
        if buys: rich_log.debug(f"[MBS_DEBUG] Buy IDs: {[b['id'] for b in buys]}")
        if sells: rich_log.debug(f"[MBS_DEBUG] Sell IDs: {[s['id'] for s in sells]}")
        
        buy_queue = buys.copy()
        matched_buy_ids = set()
        matched_sell_ids = set()
        
        for sell_idx, sell_swap in enumerate(sells):
            rich_log.debug(f"[MBS_DEBUG] Attempting to match Sell #{sell_idx+1} (ID: {sell_swap['id']}, Time: {sell_swap['block_time']}, Price: {sell_swap['price_in_sol']})")
            if not buy_queue:
                rich_log.info(f"[MBS_DEBUG] No more buys in queue for wallet {wallet_address[:8]}/{token_mint[:8]}.")
                break
            
            buy_swap = buy_queue.pop(0) # FIFO
            rich_log.debug(f"[MBS_DEBUG]  Comparing with Buy (ID: {buy_swap['id']}, Time: {buy_swap['block_time']}, Price: {buy_swap['price_in_sol']})")
            
            buy_time = buy_swap['block_time']
            sell_time = sell_swap['block_time']
            if buy_time >= sell_time:
                rich_log.warning(f"[MBS_DEBUG] Skipping invalid pair: BuyID={buy_swap['id']} (time={buy_time}) is NOT before SellID={sell_swap['id']} (time={sell_time}). Re-adding buy to queue for next sell.")
                # This buy was popped too early for this sell. Put it back if there are more sells, 
                # or handle it in unmatched. For simplicity now, we just skip pairing it with *this* sell.
                # A more complex FIFO might re-evaluate, but current logic will make this buy unmatched if no other sell pairs it.
                buy_queue.insert(0, buy_swap) # Put it back at the front to be considered for the *next* sell
                continue # Try the next sell with the same buy queue head
            
            matched_buy_ids.add(buy_swap['id'])
            matched_sell_ids.add(sell_swap['id'])
            
            label, roi_pct, status = calculate_profitability(buy_swap['price_in_sol'], sell_swap['price_in_sol'])
            paired_trade_info = {
                'buy_id': buy_swap['id'], 'sell_id': sell_swap['id'],
                'buy_time': buy_time, 'sell_time': sell_time,
                'buy_price_sol': buy_swap['price_in_sol'], 'sell_price_sol': sell_swap['price_in_sol'],
                'roi_pct': roi_pct, 'label': label, 'status': status,
                'hold_duration_hours': (sell_time - buy_time).total_seconds() / 3600
            }
            analysis_summary['paired_trades'].append(paired_trade_info)
            rich_log.info(f"[MBS_DEBUG] 🎉 Matched trade for {wallet_address[:8]}/{token_mint[:8]}: {status} ROI={roi_pct:.2%} (BuyID:{buy_swap['id']}@${buy_swap['price_in_sol']:.6f} -> SellID:{sell_swap['id']}@${sell_swap['price_in_sol']:.6f})")

        # --- Label Unmatched Buys ---
        unmatched_buy_count_for_log = 0
        for buy_swap in buys: # Iterate original buys list
            if buy_swap['id'] not in matched_buy_ids:
                unmatched_buy_count_for_log += 1
                rich_log.debug(f"[MBS_DEBUG] Unmatched Buy candidate: id={buy_swap['id']}, source={buy_swap['analysis_source']}")
                if buy_swap['analysis_source'] in ('on_chain_direct', 'combined_optimized', 'on_chain_direct_reanalyzed', None, '') or buy_swap['analysis_source'] is None:
                    rich_log.info(f"[MBS_DEBUG] 🔸 Labeling unmatched BUY swap id={buy_swap['id']} for {wallet_address[:8]}/{token_mint[:8]} (source: {buy_swap['analysis_source']}) as INCOMPLETE (label_3cls/roi_24h=NULL)")
                    await conn.execute("""UPDATE raw_swaps SET roi_24h = NULL, label_3cls = NULL, analysis_source = 'on_chain_unmatched_buy', last_attempt = NOW() WHERE id = $1""", buy_swap['id'])
                    analysis_summary['unmatched_buys_labeled'] += 1
                else:
                    rich_log.debug(f"[MBS_DEBUG] Unmatched Buy id={buy_swap['id']} (source: {buy_swap['analysis_source']}) already in final state, not relabeling as unmatched.")
        rich_log.info(f"[MBS_DEBUG] Wallet {wallet_address[:8]}/{token_mint[:8]}: Checked {unmatched_buy_count_for_log} potential unmatched buys. Labeled {analysis_summary['unmatched_buys_labeled']} as neutral.")

        # --- Label Unmatched Sells ---
        unmatched_sell_count_for_log = 0
        for sell_swap in sells: # Iterate original sells list
            if sell_swap['id'] not in matched_sell_ids:
                unmatched_sell_count_for_log += 1
                rich_log.debug(f"[MBS_DEBUG] Unmatched Sell candidate: id={sell_swap['id']}, source={sell_swap['analysis_source']}")
                if sell_swap['analysis_source'] in ('on_chain_direct', 'combined_optimized', 'on_chain_direct_reanalyzed', None, '') or sell_swap['analysis_source'] is None:
                    rich_log.info(f"[MBS_DEBUG] 🔸 Labeling unmatched SELL swap id={sell_swap['id']} for {wallet_address[:8]}/{token_mint[:8]} (source: {sell_swap['analysis_source']}) as INCOMPLETE (label_3cls/roi_24h=NULL)")
                    await conn.execute("""UPDATE raw_swaps SET roi_24h = NULL, label_3cls = NULL, analysis_source = 'on_chain_unmatched_sell', last_attempt = NOW() WHERE id = $1""", sell_swap['id'])
                    analysis_summary['unmatched_sells_labeled'] += 1
                else:
                    rich_log.debug(f"[MBS_DEBUG] Unmatched Sell id={sell_swap['id']} (source: {sell_swap['analysis_source']}) already in final state, not relabeling as unmatched.")
        rich_log.info(f"[MBS_DEBUG] Wallet {wallet_address[:8]}/{token_mint[:8]}: Checked {unmatched_sell_count_for_log} potential unmatched sells. Labeled {analysis_summary['unmatched_sells_labeled']} as neutral.")
        
        rich_log.info(f"[MBS_DEBUG] Exiting match_buys_to_sells for wallet {wallet_address[:8]}/{token_mint[:8]}. Paired: {len(analysis_summary['paired_trades'])}, Unmatched Buys Labeled: {analysis_summary['unmatched_buys_labeled']}, Unmatched Sells Labeled: {analysis_summary['unmatched_sells_labeled']}.")
        return analysis_summary
            
    except Exception as e:
        rich_log.error(f"Error in match_buys_to_sells for wallet {wallet_address[:8]} token {token_mint[:8]}: {e}", exc_info=True)
        return analysis_summary # Return current summary, possibly empty or partial, on error

async def price_worker_on_chain_analysis(forever_mode=False, db_min_size=2, db_max_size=4, http_concurrency=10):
    """
    ON-CHAIN ANALYSIS VERSION - NO USD PRICES NEEDED!
    If forever_mode=True, uses higher DB pool and concurrency.
    """
    print("🔍 Starting price_worker_on_chain_analysis function")
    rich_log.info("🚀 Starting ON-CHAIN ANALYSIS price worker - no USD prices needed!")
    stats.set_status("[cyan]Starting on-chain swap analysis...[/cyan]", "cyan")
    print(f"🔍 Environment variables:")
    print(f"  DB: {DB[:50] if DB else 'NOT SET'}...")
    print(f"  API_KEY: {API_KEY[:20] if API_KEY else 'NOT SET'}...")
    print(f"  DAS_URL: {DAS_URL if DAS_URL else 'NOT SET'}")
    if forever_mode:
        print(f"[FOREVER MODE] Using DB pool min_size={db_min_size}, max_size={db_max_size}")
        print(f"[FOREVER MODE] Using HTTP concurrency={http_concurrency}")
    try:
        print("🔍 Creating database connection pool")
        rich_log.info("Creating database connection pool")
        stats.set_status("[cyan]Connecting to database...[/cyan]", "cyan")
        pool = await asyncpg.create_pool(DB, min_size=db_min_size, max_size=db_max_size, command_timeout=120)
        print("✅ Database pool created successfully")
    except Exception as e:
        print(f"❌ Failed to create database pool: {e}")
        rich_log.error(f"Failed to create database pool: {e}", exc_info=True)
        stats.add_error(f"Failed to create database pool: {e}")
        return
    refresh_interval = 1.0  # Slower since we're doing more complex analysis
    try:
        print("🔍 Acquiring database connection and HTTP session")
        async with pool.acquire() as conn, aiohttp.ClientSession() as session:
            print("✅ Connection and session acquired")
            print("🔍 Ensuring database tables exist")
            await ensure_tables(conn)
            print("✅ Database tables ensured")
            stats.set_status("[green]Database schema ready![/green]", "green")
            print("🔍 Starting live dashboard and main processing loop")
            with Live(dashboard.render(), refresh_per_second=2, console=console) as live:
                iteration = 0
                while True:
                    iteration += 1
                    print(f"🔄 Processing loop iteration {iteration}")
                    
                    # Priority 1: Swaps missing on-chain analysis
                    # FIXED: Exclude swaps that have already been attempted (have analysis_source set)
                    print("🔍 Querying for unanalyzed swaps")
                    unanalyzed_swaps = await conn.fetch("""
                        SELECT id, tx_sig, mint_out, wallet_pk, block_time,
                               COALESCE(
                                   EXTRACT(EPOCH FROM (NOW() - COALESCE(last_attempt, block_time))) / 3600,
                                   999
                               ) as hours_since_attempt
                        FROM raw_swaps 
                        WHERE tx_sig IS NOT NULL
                        AND price_in_sol IS NULL
                        AND (
                            -- Never attempted
                            (analysis_source IS NULL OR analysis_source = '')
                            -- Or temporary failure more than 4 hours ago (for retry)
                            OR (analysis_source LIKE 'failed: %' AND last_attempt < NOW() - INTERVAL '4 hours')
                            -- Or processing stuck more than 10 minutes ago
                            OR (analysis_source = 'processing' AND last_attempt < NOW() - INTERVAL '10 minutes')
                        )
                        -- Exclude invalid swaps (not real swap transactions)
                        AND analysis_source != 'invalid_swap'
                        AND block_time < NOW() - INTERVAL '1 hour'  -- Give time for RPC data to be available
                        ORDER BY 
                            CASE 
                                WHEN analysis_source IS NULL THEN 0  -- Prioritize never-attempted
                                WHEN analysis_source = 'processing' THEN 1  -- Then stuck processing
                                ELSE 2  -- Then retries
                            END,
                            block_time DESC  -- Start with recent ones (better RPC availability)
                        LIMIT 50  -- Increased batch size for parallel processing
                    """)
                    
                    print(f"📊 Found {len(unanalyzed_swaps)} unanalyzed swaps")
                    
                    if not unanalyzed_swaps:
                        print("🔍 No unanalyzed swaps found, checking for trade matching opportunities")
                        # Priority 2: Match trades for profitability analysis
                        # MODIFIED: Query for wallets/tokens that have had initial analysis but not yet pairing/unmatched labeling
                        unmatched_wallets = await conn.fetch("""
                            WITH RelevantSwaps AS (
                                SELECT 
                                    wallet_pk, 
                                    mint_out,
                                    id,
                                    block_time,
                                    analysis_source
                                FROM raw_swaps
                                WHERE price_in_sol IS NOT NULL
                                  AND swap_type IS NOT NULL
                                  AND tx_sig IS NOT NULL  -- Ensure tx_sig is not null for relevant swaps
                                  AND (
                                    -- Swaps that were directly analyzed but not yet processed by matching logic
                                    analysis_source = 'on_chain_direct' 
                                    -- Or swaps that are part of a previously *incomplete* match attempt 
                                    -- (e.g. a buy was matched, but its sell partner wasn't, or vice-versa, 
                                    -- and the partner needs labeling as unmatched)
                                    OR analysis_source = 'on_chain_matched' 
                                    OR analysis_source = 'on_chain_unmatched_buy' 
                                    OR analysis_source = 'on_chain_unmatched_sell'
                                  )
                                  -- Exclude if this wallet/token pair has *already* been fully processed by matched_trades table
                                  AND NOT EXISTS (
                                      SELECT 1 FROM matched_trades mt 
                                      WHERE mt.wallet_address = raw_swaps.wallet_pk 
                                        AND mt.token_mint = raw_swaps.mint_out
                                  )
                            ),
                            GroupedSwaps AS (
                                SELECT
                                    wallet_pk,
                                    mint_out,
                                    COUNT(id) as swap_count,
                                    MIN(block_time) as first_swap,
                                    MAX(block_time) as last_swap,
                                    -- Check if there are any swaps *still* needing full pairing/unmatched labeling
                                    SUM(CASE WHEN analysis_source = 'on_chain_direct' THEN 1 ELSE 0 END) as needs_further_labeling_count
                                FROM RelevantSwaps
                                GROUP BY wallet_pk, mint_out
                            )
                            SELECT 
                                wallet_pk, mint_out, swap_count, first_swap, last_swap
                            FROM GroupedSwaps
                            WHERE swap_count >= 1 -- Process even single swaps for unmatched labeling
                              AND needs_further_labeling_count > 0 -- Ensure there are swaps actually needing this phase
                            ORDER BY swap_count DESC, first_swap ASC -- Process larger groups first, then older ones
                            LIMIT 10 -- Process in batches for this phase too
                        """)
                        
                        print(f"📊 Found {len(unmatched_wallets)} wallet/token pairs for matching/unmatched labeling phase")
                        
                        if unmatched_wallets:
                            rich_log.info(f"Found {len(unmatched_wallets)} wallet/token pairs for matching & unmatched labeling phase.")
                            
                            for wallet_data in unmatched_wallets:
                                wallet = wallet_data['wallet_pk']
                                token = wallet_data['mint_out']
                                swap_count = wallet_data['swap_count']
                                
                                msg = f"Processing matching/unmatched labeling for wallet {wallet[:8]}... token {token[:8]}... ({swap_count} swaps)"
                                print(f"🧩 {msg}")
                                rich_log.info(msg)
                                stats.set_status(f"[cyan]{msg}[/cyan]", "cyan")
                                dashboard.add_action(msg, style="cyan")
                                
                                try:
                                    # Match buys to sells & label unmatched for this wallet/token
                                    # This function now returns a summary dictionary
                                    match_summary = await match_buys_to_sells(conn, wallet, token)
                                    
                                    paired_trades_count = len(match_summary['paired_trades'])
                                    unmatched_buys_labeled = match_summary['unmatched_buys_labeled']
                                    unmatched_sells_labeled = match_summary['unmatched_sells_labeled']

                                    if paired_trades_count > 0:
                                        # Store newly paired trades in the database
                                        for trade in match_summary['paired_trades']:
                                            try:
                                                await conn.execute("""
                                                    INSERT INTO matched_trades 
                                                    (buy_swap_id, sell_swap_id, wallet_address, token_mint,
                                                     buy_time, sell_time, buy_price_sol, sell_price_sol, 
                                                     roi_pct, label_3cls, hold_duration_hours)
                                                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                                                    ON CONFLICT (buy_swap_id, sell_swap_id) DO NOTHING
                                                """, trade['buy_id'], trade['sell_id'], wallet, token,
                                                     trade['buy_time'], trade['sell_time'], 
                                                     trade['buy_price_sol'], trade['sell_price_sol'],
                                                     trade['roi_pct'], trade['label'], trade['hold_duration_hours'])
                                                
                                                # === UPDATE RAW_SWAPS FOR DASHBOARD VISIBILITY ===
                                                #
                                                # CRITICAL FIX: Both the BUY and SELL side swaps in raw_swaps 
                                                # MUST be updated with the final roi_24h and label_3cls.
                                                # The dashboard reads these fields directly from raw_swaps.
                                                # analysis_source is set to 'on_chain_matched' for both.
                                                #
                                                # Update the SELL swap in raw_swaps
                                                # This record gets the calculated ROI and label.
                                                rich_log.info(f"DB_UPDATE: Updating SELL swap_id={trade['sell_id']} in raw_swaps with ROI={trade['roi_pct']:.4f}, Label={trade['label']}, Source='on_chain_matched'")
                                                await conn.execute("""
                                                    UPDATE raw_swaps 
                                                    SET roi_24h = $1, 
                                                        label_3cls = $2, 
                                                        analysis_source = 'on_chain_matched', 
                                                        last_attempt = NOW()
                                                    WHERE id = $3
                                                """, trade['roi_pct'], trade['label'], trade['sell_id'])

                                                # Update the BUY swap in raw_swaps
                                                # This record ALSO gets the same calculated ROI and label as the pair.
                                                rich_log.info(f"DB_UPDATE: Updating BUY swap_id={trade['buy_id']} in raw_swaps with ROI={trade['roi_pct']:.4f}, Label={trade['label']}, Source='on_chain_matched'")
                                                await conn.execute("""
                                                    UPDATE raw_swaps
                                                    SET roi_24h = $1, 
                                                        label_3cls = $2, 
                                                        analysis_source = 'on_chain_matched', 
                                                        last_attempt = NOW()
                                                    WHERE id = $3
                                                """, trade['roi_pct'], trade['label'], trade['buy_id'])

                                                msg = f"✅ Stored paired trade & updated raw_swaps: {trade['status']} ROI={trade['roi_pct']:.2%}"
                                                print(f"  {msg}")
                                                rich_log.info(msg)
                                                stats.inc('total_swaps_processed', 1) # Count the sell-side of the pair as processed for ROI
                                                dashboard.add_action(msg, style="green")
                                                
                                            except Exception as e:
                                                err = f"Error storing paired trade (BuyID: {trade.get('buy_id')}, SellID: {trade.get('sell_id')}): {e}"
                                                print(f"❌ {err}")
                                                rich_log.error(err, exc_info=True)
                                                stats.add_error(err)
                                    
                                    # Log how many unmatched buys/sells were newly labeled
                                    if unmatched_buys_labeled > 0:
                                        msg = f"Labeled {unmatched_buys_labeled} unmatched BUY swaps as neutral for {wallet[:8]}/{token[:8]}"
                                        print(f"  {msg}")
                                        rich_log.info(msg)
                                        stats.inc('total_swaps_processed', unmatched_buys_labeled) # These are also now fully processed
                                        dashboard.add_action(msg, style="yellow")
                                    
                                    if unmatched_sells_labeled > 0:
                                        msg = f"Labeled {unmatched_sells_labeled} unmatched SELL swaps as neutral for {wallet[:8]}/{token[:8]}"
                                        print(f"  {msg}")
                                        rich_log.info(msg)
                                        stats.inc('total_swaps_processed', unmatched_sells_labeled) # These are also now fully processed
                                        dashboard.add_action(msg, style="yellow")

                                    if paired_trades_count == 0 and unmatched_buys_labeled == 0 and unmatched_sells_labeled == 0:
                                        msg = f"No new pairings or unmatched labels applied for wallet {wallet[:8]}... token {token[:8]}... in this cycle."
                                        print(f"  ⓘ {msg}")
                                        rich_log.info(msg)
                                        dashboard.add_action(msg, style="blue")
                                
                                except Exception as e:
                                    err = f"Error in matching/labeling phase for wallet {wallet[:8]}... token {token[:8]}...: {e}"
                                    print(f"❌ {err}")
                                    rich_log.error(err, exc_info=True)
                                    stats.add_error(err)
                                
                                live.update(dashboard.render())
                                await asyncio.sleep(0.2)  # Brief pause between wallet/token pair analyses
                        else:
                            # All caught up on pairing/unmatched labeling!
                            total_on_chain_direct = await conn.fetchval("""
                                SELECT COUNT(*) FROM raw_swaps WHERE analysis_source = 'on_chain_direct'
                            """)
                            total_fully_labeled = await conn.fetchval("""
                                SELECT COUNT(*) FROM raw_swaps 
                                WHERE analysis_source IN ('on_chain_matched', 'on_chain_unmatched_buy', 'on_chain_unmatched_sell')
                            """)
                            total_matched_table = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")

                            msg_parts = [
                                "✅ All swaps individually analyzed or fully labeled.",
                                f"Swaps awaiting pairing/unmatched labeling: {total_on_chain_direct}.",
                                f"Swaps fully labeled (matched/unmatched): {total_fully_labeled}.",
                                f"Entries in matched_trades: {total_matched_table}.",
                                "Waiting for new data or retries..."
                            ]
                            full_msg = " ".join(msg_parts)
                            print(f"🎯 {full_msg}")
                            rich_log.info(full_msg)
                            stats.set_status(f"[green]{full_msg}[/green]", "green")
                            
                            await asyncio.sleep(30)  # Longer wait when caught up
                            continue
                    
                    # FIXED: Process unanalyzed swaps in parallel with proper rate limiting
                    # First, mark all swaps as "processing" to avoid re-selecting them
                    swap_ids = [swap['id'] for swap in unanalyzed_swaps]
                    await conn.execute("""
                        UPDATE raw_swaps 
                        SET analysis_source = 'processing'
                        WHERE id = ANY($1::bigint[])
                    """, swap_ids)
                    
                    msg = f"Processing {len(unanalyzed_swaps)} swaps in parallel..."
                    print(f"🚀 {msg}")
                    rich_log.info(msg)
                    stats.set_status(f"[cyan]{msg}[/cyan]", "cyan")
                    dashboard.add_action(msg, style="cyan")
                    
                    # Create semaphore to limit concurrent requests
                    semaphore = asyncio.Semaphore(http_concurrency if forever_mode else 10)  # Max 10 concurrent RPC calls
                    
                    async def process_single_swap(swap):
                        """Process a single swap with proper error handling"""
                        swap_id = swap['id']
                        signature = swap['tx_sig']
                        mint = swap['mint_out']
                        wallet = swap['wallet_pk']
                        
                        async with semaphore:  # Rate limiting
                            # Each task gets its own database connection from the pool
                            async with pool.acquire() as task_conn:
                                try:
                                    # Log progress
                                    rich_log.debug(f"Processing swap id={swap_id}, sig={signature[:8]}...")
                                    # Always update last_attempt
                                    await task_conn.execute("""
                                        UPDATE raw_swaps
                                        SET last_attempt = NOW()
                                        WHERE id = $1
                                    """, swap_id)
                                    # Analyze the swap transaction
                                    analysis = await analyze_swap_transaction(session, signature, wallet, mint)
                                    
                                    if analysis['success']:
                                        # Store the analysis results
                                        await task_conn.execute("""
                                            UPDATE raw_swaps
                                            SET price_in_sol = $1,
                                                swap_type = $2,
                                                token_delta = $3,
                                                sol_delta = $4,
                                                analysis_source = 'on_chain_direct',
                                                last_attempt = NOW()
                                            WHERE id = $5
                                        """, analysis['price_in_sol'], analysis['swap_type'],
                                             analysis['token_delta'], analysis['sol_delta'], swap_id)
                                        
                                        msg = f"✅ Analyzed swap id={swap_id}: {analysis['swap_type']} at {analysis['price_in_sol']:.9f} SOL/token"
                                        rich_log.info(msg)
                                        stats.inc('total_swaps_processed', 1)
                                        dashboard.add_action(msg[:80], style="green")  # Truncate for dashboard
                                        
                                    else:
                                        error_type = analysis.get('error', 'unknown')
                                        
                                        # Handle non-swap transactions differently
                                        if error_type in ('no_token_change', 'no_sol_change'):
                                            # Mark as invalid swap (not a real swap transaction)
                                            await task_conn.execute("""
                                                UPDATE raw_swaps
                                                SET analysis_source = 'invalid_swap',
                                                    last_attempt = NOW()
                                                WHERE id = $1
                                            """, swap_id)
                                            
                                            msg = f"⚠️ Swap id={swap_id} is not a valid swap transaction: {error_type}"
                                            rich_log.info(msg)  # Changed to info, not warning
                                            stats.inc('total_swaps_skipped', 1)
                                            dashboard.add_action(msg[:80], style="blue")  # Blue for invalid, not yellow
                                        else:
                                            # Mark as failed but allow retries for real errors
                                            await task_conn.execute("""
                                                UPDATE raw_swaps
                                                SET analysis_source = $1,
                                                    last_attempt = NOW()
                                                WHERE id = $2
                                            """, f"failed: {error_type}", swap_id)
                                            
                                            msg = f"❌ Failed to analyze swap id={swap_id}: {error_type}"
                                            rich_log.warning(msg)
                                            stats.inc('total_swaps_skipped', 1)
                                            dashboard.add_action(msg[:80], style="yellow")
                                
                                except Exception as e:
                                    stats.inc('total_errors', 1)
                                    err_msg = f"Error analyzing swap id={swap_id}: {str(e)[:100]}"
                                    rich_log.error(err_msg)
                                    stats.add_error(err_msg)
                                    
                                    # Mark as error to avoid infinite retries
                                    try:
                                        await task_conn.execute("""
                                            UPDATE raw_swaps
                                            SET analysis_source = $1,
                                                last_attempt = NOW()
                                            WHERE id = $2
                                        """, f"error: {str(e)[:100]}", swap_id)
                                    except:
                                        pass
                    
                    # Process all swaps in parallel
                    tasks = [asyncio.create_task(process_single_swap(swap)) for swap in unanalyzed_swaps]
                    
                    # Update dashboard while processing
                    done_count = 0
                    pending = set(tasks)
                    
                    while pending:
                        # Wait for at least one task to complete
                        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                        done_count += len(done)
                        
                        # Update progress
                        progress_msg = f"Progress: {done_count}/{len(tasks)} swaps processed..."
                        stats.set_status(f"[cyan]{progress_msg}[/cyan]", "cyan")
                        live.update(dashboard.render())
                    
                    msg = f"Batch complete! Processed {len(unanalyzed_swaps)} swaps"
                    print(f"✅ {msg}")
                    rich_log.info(msg)
                    stats.set_status(f"[green]{msg}[/green]", "green")
                    live.update(dashboard.render())
                    
                    # Brief pause before next iteration
                    await asyncio.sleep(2.0)
                    
    except Exception as e:
        err = f"Error in on-chain analysis worker: {e}"
        print(f"❌ {err}")
        rich_log.error(err, exc_info=True)
        stats.add_error(err)
    finally:
        if 'pool' in locals():
            print("🔍 Closing database connection pool")
            rich_log.info("Closing database connection pool")
            stats.set_status("[yellow]Closing database connection pool...[/yellow]", "yellow")
            await pool.close()
            print("✅ Database pool closed")
    
    print("🏁 On-chain analysis worker completed")
    rich_log.info("On-chain analysis worker completed")
    stats.set_status("[green]On-chain analysis worker completed![/green]", "green")

async def price_worker_coordinator_mode(instance_id: int):
    """
    Price worker that operates under coordinator management.
    Gets work assignments from the coordinator instead of self-selecting.
    """
    print(f"🔍 Starting price_worker_coordinator_mode with instance_id={instance_id}")
    rich_log.info(f"🚀 Starting coordinated price worker instance {instance_id}")
    stats.set_status(f"[cyan]Starting coordinated instance {instance_id}...[/cyan]", "cyan")
    
    coordinator_pool = None
    
    try:
        print("🔍 Creating coordinator database connection pool")
        rich_log.info("Creating coordinator database connection pool")
        coordinator_pool = await asyncpg.create_pool(DB, min_size=1, max_size=3, command_timeout=60)
        print("✅ Coordinator database pool created successfully")
        
        # Register with coordinator
        async with coordinator_pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO price_worker_instances(instance_id, status)
                VALUES($1, 'idle')
                ON CONFLICT (instance_id) 
                DO UPDATE SET last_heartbeat = NOW(), status = 'idle'
            """, instance_id)
        rich_log.info(f"Registered instance {instance_id} with coordinator")
        
        async with aiohttp.ClientSession() as session:
            with Live(dashboard.render(), refresh_per_second=2, console=console) as live:
                iteration = 0
                while True:
                    iteration += 1
                    print(f"🔄 Coordinator processing loop iteration {iteration}")
                    
                    # Update heartbeat
                    async with coordinator_pool.acquire() as conn:
                        await conn.execute("""
                            UPDATE price_worker_instances 
                            SET last_heartbeat = NOW(), status = 'active'
                            WHERE instance_id = $1
                        """, instance_id)
                    
                    # Get assigned work from coordinator
                    async with coordinator_pool.acquire() as conn:
                        assigned_swaps = await conn.fetch("""
                            SELECT psa.swap_id, psa.analysis_type, psa.status
                            FROM price_swap_assignments psa
                            WHERE psa.instance_id = $1
                            ORDER BY psa.assigned_at ASC
                            LIMIT 25
                        """, instance_id)
                    
                    if not assigned_swaps:
                        print("🔍 No assigned work from coordinator, waiting...")
                        stats.set_status(f"[yellow]Instance {instance_id}: Waiting for work from coordinator...[/yellow]", "yellow")
                        await asyncio.sleep(5)
                        live.update(dashboard.render())
                        continue
                    
                    print(f"📊 Coordinator assigned {len(assigned_swaps)} tasks")
                    stats.set_status(f"[cyan]Instance {instance_id}: Processing {len(assigned_swaps)} assigned tasks...[/cyan]", "cyan")
                    
                    # Process assigned work
                    processed_count = 0
                    success_count = 0
                    
                    for assignment in assigned_swaps:
                        swap_id = assignment['swap_id']
                        analysis_type = assignment['analysis_type']
                        assignment_status = assignment['status']
                        
                        try:
                            if analysis_type == 'phase1':
                                # Phase 1: Analyze individual swap
                                async with coordinator_pool.acquire() as conn:
                                    swap_data = await conn.fetchrow("""
                                        SELECT id, tx_sig, mint_out, wallet_pk, block_time
                                        FROM raw_swaps WHERE id = $1
                                    """, swap_id)
                                
                                if swap_data:
                                    analysis = await analyze_swap_transaction(
                                        session, swap_data['tx_sig'], swap_data['wallet_pk'], swap_data['mint_out']
                                    )
                                    
                                    if analysis['success']:
                                        async with coordinator_pool.acquire() as conn:
                                            await conn.execute("""
                                                UPDATE raw_swaps
                                                SET price_in_sol = $1, swap_type = $2,
                                                    token_delta = $3, sol_delta = $4,
                                                    analysis_source = 'coordinated_analysis'
                                                WHERE id = $5
                                            """, analysis['price_in_sol'], analysis['swap_type'],
                                                 analysis['token_delta'], analysis['sol_delta'], swap_id)
                                        
                                        # Report success to coordinator
                                        async with coordinator_pool.acquire() as conn:
                                            await conn.execute("""
                                                DELETE FROM price_swap_assignments
                                                WHERE swap_id = $1 AND instance_id = $2
                                            """, swap_id, instance_id)
                                            
                                            await conn.execute("""
                                                UPDATE price_worker_instances 
                                                SET assigned_swaps = assigned_swaps - 1,
                                                    swaps_analyzed = swaps_analyzed + 1
                                                WHERE instance_id = $1
                                            """, instance_id)
                                        
                                        success_count += 1
                                        stats.inc('total_swaps_processed', 1)
                                        msg = f"✅ Instance {instance_id}: Analyzed swap {swap_id}"
                                        print(f"  {msg}")
                                        dashboard.add_action(msg[:80], style="green")
                                    else:
                                        # Report failure to coordinator
                                        async with coordinator_pool.acquire() as conn:
                                            # For invalid swaps, update the raw_swaps table to mark as invalid
                                            error_type = analysis.get('error', 'unknown')
                                            if error_type in ('no_token_change', 'no_sol_change'):
                                                await conn.execute("""
                                                    UPDATE raw_swaps
                                                    SET analysis_source = 'invalid_swap',
                                                        last_attempt = NOW()
                                                    WHERE id = $1
                                                """, swap_id)
                                            
                                            # Always remove from assignments
                                            await conn.execute("""
                                                DELETE FROM price_swap_assignments
                                                WHERE swap_id = $1 AND instance_id = $2
                                            """, swap_id, instance_id)
                                            
                                            # Update instance stats
                                            await conn.execute("""
                                                UPDATE price_worker_instances 
                                                SET assigned_swaps = assigned_swaps - 1,
                                                    swaps_failed = swaps_failed + 1
                                                WHERE instance_id = $1
                                            """, instance_id)
                                        
                                        stats.inc('total_swaps_skipped', 1)
                                        
                                        # Different message style for invalid swaps vs real failures
                                        if error_type in ('no_token_change', 'no_sol_change'):
                                            msg = f"⚠️ Instance {instance_id}: Swap {swap_id} is not a valid swap: {error_type}"
                                            print(f"  {msg}")
                                            dashboard.add_action(msg[:80], style="blue")
                                        else:
                                            msg = f"❌ Instance {instance_id}: Failed to analyze swap {swap_id}: {error_type}"
                                            print(f"  {msg}")
                                            dashboard.add_action(msg[:80], style="yellow")
                            
                            elif analysis_type == 'phase2':
                                # Phase 2: Match trades for wallet/token pair
                                wallet_pk = assignment_status.split('wallet:')[1].split(',token:')[0]
                                mint_out = assignment_status.split('token:')[1]
                                
                                match_summary = await match_buys_to_sells(coordinator_pool, wallet_pk, mint_out)
                                
                                trades_matched = len(match_summary['paired_trades'])
                                total_labeled = match_summary['unmatched_buys_labeled'] + match_summary['unmatched_sells_labeled']
                                
                                # Store matched trades
                                if trades_matched > 0:
                                    async with coordinator_pool.acquire() as conn:
                                        for trade in match_summary['paired_trades']:
                                            await conn.execute("""
                                                INSERT INTO matched_trades 
                                                (buy_swap_id, sell_swap_id, wallet_address, token_mint,
                                                 buy_time, sell_time, buy_price_sol, sell_price_sol, 
                                                 roi_pct, label_3cls, hold_duration_hours)
                                                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                                                ON CONFLICT (buy_swap_id, sell_swap_id) DO NOTHING
                                            """, trade['buy_id'], trade['sell_id'], wallet_pk, mint_out,
                                                 trade['buy_time'], trade['sell_time'], 
                                                 trade['buy_price_sol'], trade['sell_price_sol'],
                                                 trade['roi_pct'], trade['label'], trade['hold_duration_hours'])
                                
                                # Report completion to coordinator
                                async with coordinator_pool.acquire() as conn:
                                    await conn.execute("""
                                        DELETE FROM price_swap_assignments
                                        WHERE swap_id = $1 AND instance_id = $2
                                    """, swap_id, instance_id)
                                    
                                    await conn.execute("""
                                        UPDATE price_worker_instances 
                                        SET assigned_swaps = assigned_swaps - 1,
                                            trades_matched = trades_matched + $2
                                        WHERE instance_id = $1
                                    """, instance_id, trades_matched + total_labeled)
                                
                                success_count += 1
                                msg = f"✅ Instance {instance_id}: Matched {trades_matched} trades, labeled {total_labeled} unmatched for {wallet_pk[:8]}.../{mint_out[:8]}..."
                                print(f"  {msg}")
                                dashboard.add_action(msg[:80], style="green")
                            
                            processed_count += 1
                            
                        except Exception as e:
                            # Clean up assignment on error
                            try:
                                async with coordinator_pool.acquire() as conn:
                                    await conn.execute("""
                                        DELETE FROM price_swap_assignments
                                        WHERE swap_id = $1 AND instance_id = $2
                                    """, swap_id, instance_id)
                                    
                                    await conn.execute("""
                                        UPDATE price_worker_instances 
                                        SET assigned_swaps = assigned_swaps - 1,
                                            swaps_failed = swaps_failed + 1
                                        WHERE instance_id = $1
                                    """, instance_id)
                            except:
                                pass
                            
                            stats.inc('total_errors', 1)
                            err_msg = f"Error processing {analysis_type} assignment {swap_id}: {str(e)[:100]}"
                            rich_log.error(err_msg)
                            stats.add_error(err_msg)
                        
                        live.update(dashboard.render())
                        await asyncio.sleep(0.1)  # Small delay between assignments
                    
                    msg = f"Instance {instance_id}: Completed batch - {success_count}/{processed_count} successful"
                    print(f"✅ {msg}")
                    rich_log.info(msg)
                    stats.set_status(f"[green]{msg}[/green]", "green")
                    live.update(dashboard.render())
                    
                    # Brief pause before next batch
                    await asyncio.sleep(2.0)
                    
    except Exception as e:
        err = f"Error in coordinated price worker instance {instance_id}: {e}"
        print(f"❌ {err}")
        rich_log.error(err, exc_info=True)
        stats.add_error(err)
    finally:
        if coordinator_pool:
            print("🔍 Closing coordinator database connection pool")
            rich_log.info("Closing coordinator database connection pool")
            stats.set_status("[yellow]Closing coordinator database connection pool...[/yellow]", "yellow")
            await coordinator_pool.close()
            print("✅ Coordinator database pool closed")
    
    print(f"🏁 Coordinated price worker instance {instance_id} completed")
    rich_log.info(f"Coordinated price worker instance {instance_id} completed")
    stats.set_status(f"[green]Instance {instance_id} completed![/green]", "green")

async def batch_analyze_swaps(pool, batch_size=50, max_batches=None):
    """
    Batch process multiple swaps for on-chain analysis.
    More efficient than one-by-one processing.
    
    Args:
        pool: database connection pool
        batch_size: number of swaps to process per batch
        max_batches: maximum number of batches to process (None = unlimited)
        
    Returns:
        Analysis statistics
    """
    rich_log.info(f"🔄 Starting batch analysis: batch_size={batch_size}, max_batches={max_batches}")
    
    stats_dict = {
        'total_processed': 0,
        'successful_analyses': 0,
        'failed_analyses': 0,
        'matched_trades': 0,
        'start_time': datetime.datetime.now()
    }
    
    batch_count = 0
    
    async with aiohttp.ClientSession() as session:
        while True:
            if max_batches and batch_count >= max_batches:
                rich_log.info(f"Reached maximum batch limit: {max_batches}")
                break
                
            async with pool.acquire() as conn:
                # Get next batch of unanalyzed swaps
                swaps = await conn.fetch("""
                    SELECT id, tx_sig, mint_out, wallet_pk, block_time
                    FROM raw_swaps
                    WHERE tx_sig IS NOT NULL
                    AND price_in_sol IS NULL
                    AND analysis_source IS NULL
                    AND block_time < NOW() - INTERVAL '1 hour'
                    ORDER BY block_time DESC
                    LIMIT $1
                """, batch_size)
                
                if not swaps:
                    rich_log.info("No more swaps to analyze")
                    break
                
                rich_log.info(f"Processing batch {batch_count + 1} with {len(swaps)} swaps")
                
                # Process swaps in parallel (but with rate limiting)
                semaphore = asyncio.Semaphore(10)  # Max 10 concurrent RPC calls
                
                async def analyze_single_swap(swap):
                    async with semaphore:
                        try:
                            analysis = await analyze_swap_transaction(
                                session, swap['tx_sig'], swap['wallet_pk'], swap['mint_out']
                            )
                            
                            if analysis['success']:
                                await conn.execute("""
                                    UPDATE raw_swaps
                                    SET price_in_sol = $1, swap_type = $2,
                                        token_delta = $3, sol_delta = $4,
                                        analysis_source = 'batch_analysis'
                                    WHERE id = $5
                                """, analysis['price_in_sol'], analysis['swap_type'],
                                     analysis['token_delta'], analysis['sol_delta'], swap['id'])
                                
                                stats_dict['successful_analyses'] += 1
                                rich_log.debug(f"✅ Analyzed swap {swap['id']}: {analysis['swap_type']}")
                            else:
                                await conn.execute("""
                                    UPDATE raw_swaps
                                    SET analysis_source = $1
                                    WHERE id = $2
                                """, f"batch_failed: {analysis.get('error', 'unknown')}", swap['id'])
                                
                                stats_dict['failed_analyses'] += 1
                                rich_log.warning(f"❌ Failed to analyze swap {swap['id']}: {analysis.get('error')}")
                                
                            stats_dict['total_processed'] += 1
                            
                        except Exception as e:
                            rich_log.error(f"Error in batch processing swap {swap['id']}: {e}")
                            stats_dict['failed_analyses'] += 1
                            
                            try:
                                await conn.execute("""
                                    UPDATE raw_swaps
                                    SET analysis_source = $1
                                    WHERE id = $2
                                """, f"batch_error: {str(e)[:100]}", swap['id'])
                            except:
                                pass
                
                # Execute all analyses in parallel
                await asyncio.gather(*[analyze_single_swap(swap) for swap in swaps])
                
                # Brief pause between batches
                await asyncio.sleep(2.0)
                batch_count += 1
                
                # Progress update
                elapsed = (datetime.datetime.now() - stats_dict['start_time']).total_seconds()
                rate = stats_dict['total_processed'] / elapsed if elapsed > 0 else 0
                rich_log.info(f"Batch {batch_count} completed. Total: {stats_dict['total_processed']}, Success: {stats_dict['successful_analyses']}, Rate: {rate:.1f}/sec")
    
    return stats_dict

async def generate_roi_analysis_report(pool):
    """
    Generate comprehensive analysis report of ROI calculations.
    """
    rich_log.info("📊 Generating comprehensive ROI analysis report")
    
    async with pool.acquire() as conn:
        # Overall statistics
        stats = await conn.fetchrow("""
            SELECT 
                COUNT(*) as total_swaps,
                COUNT(price_in_sol) as analyzed_swaps,
                COUNT(CASE WHEN swap_type = 'buy' THEN 1 END) as buys,
                COUNT(CASE WHEN swap_type = 'sell' THEN 1 END) as sells,
                COUNT(CASE WHEN analysis_source LIKE 'failed%' THEN 1 END) as failed_analyses,
                AVG(price_in_sol) as avg_price_sol,
                MIN(block_time) as earliest_swap,
                MAX(block_time) as latest_swap
            FROM raw_swaps
            WHERE signature IS NOT NULL
        """)
        
        # Matched trades statistics
        matched_stats = await conn.fetchrow("""
            SELECT 
                COUNT(*) as total_matched_trades,
                COUNT(CASE WHEN label_3cls = 1 THEN 1 END) as profitable_trades,
                COUNT(CASE WHEN label_3cls = 0 THEN 1 END) as neutral_trades,
                COUNT(CASE WHEN label_3cls = -1 THEN 1 END) as loss_trades,
                AVG(roi_pct) as avg_roi,
                MAX(roi_pct) as max_roi,
                MIN(roi_pct) as min_roi,
                AVG(hold_duration_hours) as avg_hold_duration
            FROM matched_trades
        """)
        
        # Top performing tokens
        top_tokens = await conn.fetch("""
            SELECT 
                token_mint,
                COUNT(*) as trade_count,
                AVG(roi_pct) as avg_roi,
                COUNT(CASE WHEN label_3cls = 1 THEN 1 END) as profitable_count,
                MAX(roi_pct) as best_roi
            FROM matched_trades
            GROUP BY token_mint
            HAVING COUNT(*) >= 3
            ORDER BY avg_roi DESC
            LIMIT 10
        """)
        
        # Generate report
        report = {
            'timestamp': datetime.datetime.now().isoformat(),
            'overall_stats': dict(stats) if stats else {},
            'matched_trades_stats': dict(matched_stats) if matched_stats else {},
            'top_performing_tokens': [dict(row) for row in top_tokens],
            'analysis_quality': {
                'coverage_pct': (stats['analyzed_swaps'] / stats['total_swaps'] * 100) if stats['total_swaps'] > 0 else 0,
                'success_rate_pct': ((stats['analyzed_swaps'] - stats['failed_analyses']) / stats['analyzed_swaps'] * 100) if stats['analyzed_swaps'] > 0 else 0
            }
        }
        
        # Pretty print report
        rich_log.info("=" * 60)
        rich_log.info("📊 ON-CHAIN ROI ANALYSIS REPORT")
        rich_log.info("=" * 60)
        rich_log.info(f"Total Swaps: {stats['total_swaps']:,}")
        rich_log.info(f"Analyzed Swaps: {stats['analyzed_swaps']:,} ({report['analysis_quality']['coverage_pct']:.1f}%)")
        rich_log.info(f"Success Rate: {report['analysis_quality']['success_rate_pct']:.1f}%")
        rich_log.info(f"Buy Swaps: {stats['buys']:,}")
        rich_log.info(f"Sell Swaps: {stats['sells']:,}")
        rich_log.info(f"Average Price (SOL): {stats['avg_price_sol']:.9f}" if stats['avg_price_sol'] else "N/A")
        
        if matched_stats and matched_stats['total_matched_trades'] > 0:
            rich_log.info("")
            rich_log.info("🔗 MATCHED TRADES ANALYSIS")
            rich_log.info("-" * 40)
            rich_log.info(f"Total Matched Trades: {matched_stats['total_matched_trades']:,}")
            rich_log.info(f"Profitable: {matched_stats['profitable_trades']:,} ({matched_stats['profitable_trades']/matched_stats['total_matched_trades']*100:.1f}%)")
            rich_log.info(f"Neutral: {matched_stats['neutral_trades']:,} ({matched_stats['neutral_trades']/matched_stats['total_matched_trades']*100:.1f}%)")
            rich_log.info(f"Losses: {matched_stats['loss_trades']:,} ({matched_stats['loss_trades']/matched_stats['total_matched_trades']*100:.1f}%)")
            rich_log.info(f"Average ROI: {matched_stats['avg_roi']:.2%}")
            rich_log.info(f"Best Trade: {matched_stats['max_roi']:.2%}")
            rich_log.info(f"Worst Trade: {matched_stats['min_roi']:.2%}")
            rich_log.info(f"Average Hold Duration: {matched_stats['avg_hold_duration']:.1f} hours")
        
        if top_tokens:
            rich_log.info("")
            rich_log.info("🏆 TOP PERFORMING TOKENS")
            rich_log.info("-" * 40)
            for i, token in enumerate(top_tokens, 1):
                rich_log.info(f"{i}. {token['token_mint'][:8]}... - Avg ROI: {token['avg_roi']:.2%} ({token['profitable_count']}/{token['trade_count']} profitable)")
        
        rich_log.info("=" * 60)
        
        return report 

# === COMBINED FOREVER LABELING ENTRY POINT ===
def main_combined_forever():
    """
    Combined optimized annotation (phase 1) and pairing/labeling (phase 2) in a single forever-running worker.
    Annotates up to 10 swaps/sec, then immediately runs pairing/labeling for all wallet/token pairs with new data.
    Runs forever, logging all actions. Uses a single DB pool and HTTP session for efficiency.
    """
    import logging
    import time
    import asyncio
    from aiolimiter import AsyncLimiter
    global stats
    global dashboard
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    print("\n🚀 [COMBINED FOREVER MODE] Starting combined annotation+labeling worker (no coordinator)...")
    # Configuration for alternating mode
    ANNOTATION_CYCLES_PER_ROUND = 10  # Number of annotation cycles (each up to 10 swaps) per round
    MAX_PAIRS_TO_PROCESS_PER_ROUND = 50 # Max wallet/token pairs in Phase 2 of a round
    SLEEP_BETWEEN_ROUNDS_SECONDS = 5
    SLEEP_IF_NO_ANNOTATION_WORK_SECONDS = 1

    print(f"[COMBINED FOREVER MODE] Config: {ANNOTATION_CYCLES_PER_ROUND} annotation cycles, then max {MAX_PAIRS_TO_PROCESS_PER_ROUND} pairs.")
    print(f"[COMBINED FOREVER MODE] Setting Helius API rate limit: 10 req/sec (safe max)")
    print(f"[COMBINED FOREVER MODE] Setting DB pool: min_size=10, max_size=20")
    print(f"[COMBINED FOREVER MODE] Setting HTTP concurrency: 10 (via limiter)")
    
    limiter = AsyncLimiter(10, 1) # Max 10 Helius API calls per second
    stats = Stats() # Reset stats for this worker instance
    dashboard.stats = stats # Link dashboard

    async def forever_loop():
        import asyncpg, aiohttp
        DB_URL_EFFECTIVE = os.getenv("DB_URL") # Ensure DB_URL is fetched correctly
        if not DB_URL_EFFECTIVE:
            print("[COMBINED FOREVER MODE] CRITICAL: DB_URL not found in environment!")
            logging.critical("[COMBINED FOREVER MODE] DB_URL not found!")
            return # Cannot proceed without DB_URL

        pool = await asyncpg.create_pool(DB_URL_EFFECTIVE, min_size=10, max_size=20, command_timeout=120)
        print(f"[COMBINED FOREVER MODE] Database pool created for {DB_URL_EFFECTIVE[:50]}...")
        
        async with aiohttp.ClientSession() as session:
            master_round = 0
            while True:
                master_round += 1
                print(f"\n🔄 [COMBINED ALTERNATING] Starting Round {master_round}")

                # --- BULK ANNOTATION PHASE ---
                print(f"  🚀 Round {master_round}: Bulk Annotation Phase ({ANNOTATION_CYCLES_PER_ROUND} cycles)")
                total_annotated_this_round = 0
                for i in range(ANNOTATION_CYCLES_PER_ROUND):
                    print(f"    Annotation Cycle {i+1}/{ANNOTATION_CYCLES_PER_ROUND} of Round {master_round}")
                    swaps_in_cycle = []
                    # Define the limit value as a variable for clarity and to test f-string interpolation
                    ANNOTATION_SWAPS_PER_CYCLE_LIMIT = 10
                    async with pool.acquire() as conn_fetch:
                        # Use f-string to embed the limit value. This is just for testing if the literal '10' was an issue.
                        # Standard SQL syntax is just 'LIMIT 10'.
                        swaps_in_cycle = await conn_fetch.fetch(f"""
                            SELECT id, tx_sig, mint_out, wallet_pk, block_time
                            FROM raw_swaps
                            WHERE tx_sig IS NOT NULL
                              AND price_in_sol IS NULL
                              AND (analysis_source IS NULL OR analysis_source = '')
                              AND block_time < NOW() - INTERVAL '1 hour'
                            ORDER BY block_time DESC
                            LIMIT {ANNOTATION_SWAPS_PER_CYCLE_LIMIT} 
                        """)
                    
                    if not swaps_in_cycle:
                        print(f"    Annotation Cycle {i+1}: No unanalyzed swaps found. Sleeping for {SLEEP_IF_NO_ANNOTATION_WORK_SECONDS}s.")
                        await asyncio.sleep(SLEEP_IF_NO_ANNOTATION_WORK_SECONDS)
                        continue # Next annotation cycle

                    print(f"    Annotation Cycle {i+1}: Annotating {len(swaps_in_cycle)} swaps (max 10/sec)...")
                    
                    async def annotate_swap(swap_data, db_pool, http_session, api_limiter):
                        async with db_pool.acquire() as task_conn, api_limiter:
                            try:
                                from crypto_pipeline.collector.optimized_price_worker import analyze_swap_transaction_optimized
                                analysis = await analyze_swap_transaction_optimized(
                                    http_session, swap_data['tx_sig'], swap_data['wallet_pk'], swap_data['mint_out']
                                )
                                if analysis['success']:
                                    await task_conn.execute("""UPDATE raw_swaps SET price_in_sol = $1, swap_type = $2, token_delta = $3, sol_delta = $4, analysis_source = 'combined_optimized', last_attempt = NOW() WHERE id = $5""", 
                                                            analysis['price_in_sol'], analysis['swap_type'], analysis['token_delta'], analysis['sol_delta'], swap_data['id'])
                                    print(f"      ✅ Annotated swap id={swap_data['id']} as {analysis['swap_type']} at {analysis['price_in_sol']:.9f} SOL/token")
                                    return True # Indicate success
                                else:
                                    await task_conn.execute("""UPDATE raw_swaps SET analysis_source = $1, last_attempt = NOW() WHERE id = $2""", 
                                                            f"combined_failed: {analysis.get('error', 'unknown')}", swap_data['id'])
                                    print(f"      ❌ Failed to annotate swap id={swap_data['id']}: {analysis.get('error')}")
                            except Exception as e:
                                print(f"      ❌ Exception annotating swap id={swap_data['id']}: {e}")
                            return False # Indicate failure or exception
                    
                    annotation_results = await asyncio.gather(*[annotate_swap(s, pool, session, limiter) for s in swaps_in_cycle])
                    successful_annotations_in_cycle = sum(1 for r in annotation_results if r is True)
                    total_annotated_this_round += successful_annotations_in_cycle
                    print(f"    Annotation Cycle {i+1} complete. Successfully annotated: {successful_annotations_in_cycle}/{len(swaps_in_cycle)}.")
                
                print(f"  🏁 Round {master_round}: Bulk Annotation Phase Complete. Total successfully annotated in round: {total_annotated_this_round}.")

                # --- BULK PAIRING PHASE ---
                print(f"  🔗 Round {master_round}: Bulk Pairing Phase (Up to {MAX_PAIRS_TO_PROCESS_PER_ROUND} wallet/token pairs)")
                pairs_processed_this_round = 0
                async with pool.acquire() as conn_pairing:
                    pairs_to_match = await conn_pairing.fetch(f"""
                        WITH RelevantSwaps AS (
                            SELECT wallet_pk, mint_out
                            FROM raw_swaps
                            WHERE price_in_sol IS NOT NULL
                              AND swap_type IS NOT NULL
                              AND tx_sig IS NOT NULL
                              AND (analysis_source = 'combined_optimized' OR analysis_source = 'on_chain_direct')
                            GROUP BY wallet_pk, mint_out
                        )
                        SELECT wallet_pk, mint_out FROM RelevantSwaps
                        LIMIT {MAX_PAIRS_TO_PROCESS_PER_ROUND} 
                    """)
                    print(f"    Found {len(pairs_to_match)} wallet/token pairs for matching/labeling.")
                    for pair_data in pairs_to_match:
                        pairs_processed_this_round +=1
                        wallet = pair_data['wallet_pk']
                        token = pair_data['mint_out']
                        print(f"    Matching/labeling for wallet {wallet[:8]}... token {token[:8]}... ({pairs_processed_this_round}/{len(pairs_to_match)})")
                        try:
                            match_summary = await match_buys_to_sells(conn_pairing, wallet, token)
                            # ... (rest of existing pairing logic: INSERT to matched_trades, UPDATE raw_swaps for pairs, log unmatched) ...
                            # This part is already correct from previous edits
                            paired_trades_count = len(match_summary['paired_trades'])
                            unmatched_buys_labeled = match_summary['unmatched_buys_labeled']
                            unmatched_sells_labeled = match_summary['unmatched_sells_labeled']
                            if paired_trades_count > 0:
                                for trade in match_summary['paired_trades']:
                                    try:
                                        await conn_pairing.execute("""INSERT INTO matched_trades (buy_swap_id, sell_swap_id, wallet_address, token_mint, buy_time, sell_time, buy_price_sol, sell_price_sol, roi_pct, label_3cls, hold_duration_hours) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11) ON CONFLICT (buy_swap_id, sell_swap_id) DO NOTHING""", 
                                                                     trade['buy_id'], trade['sell_id'], wallet, token, trade['buy_time'], trade['sell_time'], trade['buy_price_sol'], trade['sell_price_sol'], trade['roi_pct'], trade['label'], trade['hold_duration_hours'])
                                        print(f"      DB_UPDATE_COMBINED: Updating SELL swap_id={trade['sell_id']} in raw_swaps with ROI={trade['roi_pct']:.4f}, Label={trade['label']}")
                                        await conn_pairing.execute("""UPDATE raw_swaps SET roi_24h = $1, label_3cls = $2, analysis_source = 'on_chain_matched', last_attempt = NOW() WHERE id = $3""", 
                                                                     trade['roi_pct'], trade['label'], trade['sell_id'])
                                        print(f"      DB_UPDATE_COMBINED: Updating BUY swap_id={trade['buy_id']} in raw_swaps with ROI={trade['roi_pct']:.4f}, Label={trade['label']}")
                                        await conn_pairing.execute("""UPDATE raw_swaps SET roi_24h = $1, label_3cls = $2, analysis_source = 'on_chain_matched', last_attempt = NOW() WHERE id = $3""", 
                                                                     trade['roi_pct'], trade['label'], trade['buy_id'])
                                        print(f"      ✅ Stored paired trade & updated raw_swaps: {trade['status']} ROI={trade['roi_pct']:.2%}")
                                    except Exception as e:
                                        print(f"      ❌ Error storing paired trade or updating raw_swaps (BuyID: {trade.get('buy_id')}, SellID: {trade.get('sell_id')}): {e}")
                            if unmatched_buys_labeled > 0:
                                print(f"      Labeled {unmatched_buys_labeled} unmatched BUY swaps as neutral.")
                            if unmatched_sells_labeled > 0:
                                print(f"      Labeled {unmatched_sells_labeled} unmatched SELL swaps as neutral.")
                            if paired_trades_count == 0 and unmatched_buys_labeled == 0 and unmatched_sells_labeled == 0:
                                print(f"      ⓘ No new pairings or unmatched labels applied for this pair.")
                        except Exception as e:
                            print(f"    ❌ Error in matching/labeling for wallet {wallet[:8]} token {token[:8]}: {e}")
                
                print(f"  🏁 Round {master_round}: Bulk Pairing Phase Complete. Processed {pairs_processed_this_round} wallet/token pairs.")
                print(f"🔚 [COMBINED ALTERNATING] Round {master_round} Finished. Sleeping for {SLEEP_BETWEEN_ROUNDS_SECONDS}s.")
                await asyncio.sleep(SLEEP_BETWEEN_ROUNDS_SECONDS)
        
        if pool: # Should always be true here, but good practice
            await pool.close()
            print("[COMBINED FOREVER MODE] Database pool closed.")
            logging.info("[COMBINED FOREVER MODE] Database pool closed after loop exit.")

    # Main execution loop for the combined worker
    while True:
        try:
            asyncio.run(forever_loop())
        except KeyboardInterrupt:
            print("\n[COMBINED FOREVER MODE] Keyboard interrupt received. Shutting down...")
            logging.info("[COMBINED FOREVER MODE] Keyboard interrupt, shutting down.")
            break # Exit the while True loop to allow cleanup
        except Exception as e:
            print(f"[COMBINED FOREVER MODE] High-level exception in asyncio.run(forever_loop()): {e}")
            logging.error(f"[COMBINED FOREVER MODE] High-level asyncio.run exception: {e}", exc_info=True)
            print(f"[COMBINED FOREVER MODE] Restarting after {SLEEP_BETWEEN_ROUNDS_SECONDS}s due to error...")
            time.sleep(SLEEP_BETWEEN_ROUNDS_SECONDS) 
        else: # If forever_loop completes without unhandled error (should not happen for while True)
            print("[COMBINED FOREVER MODE] forever_loop completed without error. This is unexpected. Restarting...")
            time.sleep(SLEEP_BETWEEN_ROUNDS_SECONDS)
    
    print("[COMBINED FOREVER MODE] Worker shutdown complete.")

# === FOREVER LABELING ENTRY POINT ===
def main_forever():
    """
    Standalone, non-coordinator, infinite labeling worker.
    Runs price_worker_on_chain_analysis() in an infinite loop, logging all output.
    Uses the maximum safe Helius API rate (10 req/sec) and ensures DB is not a bottleneck.
    """
    import logging
    import time
    global BATCH_LIM
    global stats
    global dashboard
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    print("\n🚀 [FOREVER MODE] Starting infinite price labeling worker (no coordinator)...")
    print("[FOREVER MODE] Setting Helius API rate limit: 10 req/sec (safe max)")
    print("[FOREVER MODE] Setting DB pool: min_size=10, max_size=20")
    print("[FOREVER MODE] Setting HTTP concurrency: 10")
    # Set the global rate limiter to 10/sec
    BATCH_LIM = AsyncLimiter(10, 1)
    # Patch stats and dashboard to reset for each run
    stats = Stats()
    dashboard.stats = stats
    while True:
        try:
            print("\n[FOREVER MODE] Running price_worker_on_chain_analysis()...")
            rich_log.info("[FOREVER MODE] Running price_worker_on_chain_analysis()...")
            # Patch the DB pool and semaphore inside the analysis function
            asyncio.run(price_worker_on_chain_analysis(
                forever_mode=True,
                db_min_size=10,
                db_max_size=20,
                http_concurrency=10
            ))
        except Exception as e:
            print(f"[FOREVER MODE] Exception: {e}")
            logging.error(f"[FOREVER MODE] Exception: {e}", exc_info=True)
            time.sleep(5)  # Wait before retrying
        print("[FOREVER MODE] Restarting price_worker_on_chain_analysis() after error or completion...")
        time.sleep(1)

# Module execution support
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Price Worker with coordination support')
    parser.add_argument('--instance-id', type=int, help='Instance ID for coordination')
    parser.add_argument('--coordinator', action='store_true', help='Use coordinator mode')
    parser.add_argument('--total-instances', type=int, default=1, help='Total number of price worker instances being run')
    parser.add_argument('--forever', action='store_true', help='Run in infinite standalone labeling mode (no coordinator)')
    parser.add_argument('--combined-forever', action='store_true', help='Run combined annotation+labeling mode (no coordinator)')
    args = parser.parse_args()

    print("🚀 STARTING PRICE WORKER (direct execution)")
    print("Environment check:")
    print(f"  DB_URL: {os.getenv('DB_URL', 'NOT SET')[:50]}...")
    print(f"  HELIUS_API_KEY: {os.getenv('HELIUS_API_KEY', 'NOT SET')[:20]}...")
    print(f"  HELIUS_RPC_URL: {os.getenv('HELIUS_RPC_URL', 'NOT SET')}")

    if args.forever:
        print("  Mode: FOREVER (Standalone, infinite labeling)")
        main_forever()
    elif args.coordinator:
        print(f"  Mode: Coordinator (Instance ID: {args.instance_id})")
        print(f"  Total Instances: {args.total_instances}")
        try:
            rich_log.info("🚀 CRYPTO-ONE Price Worker - ML-Ready ROI Calculations")
            rich_log.info("Enhanced with selective updates and historical price tracking")
            print("Starting async execution...")
            if args.coordinator and args.instance_id:
                asyncio.run(price_worker_coordinator_mode(args.instance_id))
            else:
                asyncio.run(price_worker_on_chain_analysis())
        except Exception as e:
            print(f"❌ Error in main execution: {e}")
            import traceback
            traceback.print_exc()
    elif args.combined_forever:
        print("  Mode: COMBINED FOREVER (Optimized annotation + labeling)")
        main_combined_forever()
    else:
        print(f"  Mode: Standalone")
        try:
            rich_log.info("🚀 CRYPTO-ONE Price Worker (Module Mode)")
            rich_log.info("Enhanced ML-ready ROI calculations with selective updates")
            print("Starting async execution...")
            asyncio.run(price_worker_on_chain_analysis())
        except Exception as e:
            print(f"❌ Error in module execution: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Entry point for module execution"""
    print("🚀 STARTING PRICE WORKER (module execution)")
    print("Environment check:")
    print(f"  DB_URL: {os.getenv('DB_URL', 'NOT SET')[:50]}...")
    print(f"  HELIUS_API_KEY: {os.getenv('HELIUS_API_KEY', 'NOT SET')[:20]}...")
    print(f"  HELIUS_RPC_URL: {os.getenv('HELIUS_RPC_URL', 'NOT SET')}")
    
    try:
        rich_log.info("🚀 CRYPTO-ONE Price Worker (Module Mode)")
        rich_log.info("Enhanced ML-ready ROI calculations with selective updates")
        print("Starting async execution...")
        asyncio.run(price_worker_on_chain_analysis())
    except Exception as e:
        print(f"❌ Error in module execution: {e}")
        import traceback
        traceback.print_exc()