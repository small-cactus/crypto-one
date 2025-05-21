import os
import datetime
import aiohttp
import functools
import asyncio
import asyncpg
import json
import logging
import random # Added for jittered sleep
from urllib.parse import urlencode, urljoin
from aiolimiter import AsyncLimiter # Added aiolimiter import
from crypto_pipeline.utils.rich_logger import RichLogger # Import our new RichLogger
from rich.panel import Panel
from rich.table import Table

# Configure basic logging
# Ensures logger is configured. If already configured by another module, this won't override.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__) # Use a module-specific logger

# Create a rich logger instance for terminal output
rich_log = RichLogger("helpers")

# Removed old global rate limiting (RATE, DELAY, throttled_get)
# The new strategy involves jittered sleep and specific 429 handling in Helius functions.

# Log module import - REMOVE THIS, it's not standard practice
# logging.info("Loading utils/helpers.py module with new content and rate limiting")

HELIUS = "https://api.helius.xyz/v0" # This constant might become obsolete if REST_BASE is always used
_JUPITER = "https://quote-api.jup.ag/v6/price"

# --- PATCHED _find_swap as per info.info step 2 ---
# Broadened SWAP_TAGS to include all common swap types, case-insensitive (always lowercased)
SWAP_TAGS = {t.lower() for t in [
    # generic
    "swap", "token_swap", "amm_swap",
    # Jupiter
    "jupiterswap", "jupiterv3swap", "jupiterv4swap", "jupiterv6swap",
    # Raydium
    "raydiumswap", "raydiumv2swap", "raydiumv4swap",
    # Orca
    "orcaswap", "orcav2swap",
    # Meteora
    "meteoraswap", "meteorav2swap",
    # Saber / Cavern
    "cavernousswap", "saberswap",
    # Add more as you discover them!
]}

# Helius API Configuration
API_KEY = os.getenv("HELIUS_API_KEY")
REST_BASE = os.getenv("HELIUS_REST_URL", "").rstrip("/")
RPC_URL = os.getenv("HELIUS_RPC_URL")
logger.info(f"DEBUG ENV – RPC_URL='{RPC_URL}', API_KEY set={bool(API_KEY)}") # Added debug log line

if not API_KEY:
    logger.critical("CRITICAL: HELIUS_API_KEY environment variable not set. Helius calls will fail.")
if not REST_BASE:
    logger.critical("CRITICAL: HELIUS_REST_URL environment variable not set. Helius REST calls will fail.")
if not RPC_URL: # Though not used in this file directly for requests, good to check
    logger.warning("WARNING: HELIUS_RPC_URL environment variable not set. RPC calls elsewhere might fail.")

# --- Define Rate Limiters ---
holder_limiter = AsyncLimiter(1000, 1)  # 15 req / sec for getTokenLargestAccounts
tx_limiter = AsyncLimiter(250, 1)      # Changed from 15 to 10 REST calls / sec for transactions

def helius_rest(path: str, **params) -> str:
    """
    Build a fully-qualified Helius REST URL.
    Automatically includes the API key from environment variables.

    Args:
        path (str): The API path (e.g., "addresses/{wallet}/transactions").
        **params: Query parameters for the API call.

    Returns:
        str: The complete URL for the Helius REST API call.
             Returns an empty string if API_KEY or REST_BASE is not set.
    """
    if not API_KEY:
        logger.error("helius_rest: HELIUS_API_KEY is not set. Cannot build URL.")
        return "" # Return empty or raise error, consumer must check
    if not REST_BASE:
        logger.error("helius_rest: HELIUS_REST_URL is not set. Cannot build URL.")
        return "" # Return empty or raise error, consumer must check
    
    # Ensure api-key is in params, taking from the environment variable
    # This also allows overriding it if 'api-key' is explicitly passed in params, though not typical.
    # For helius_get_holders using RPC, API_KEY is added directly to the RPC_URL.
    # For REST calls, it's added here.
    if "jsonrpc" not in params: # Only add if not an RPC call (which handles api-key in URL)
        params.setdefault("api-key", API_KEY)
    
    full_url = f"{urljoin(REST_BASE + '/', path.lstrip('/'))}?{urlencode(params)}"
    logger.debug(f"helius_rest: path='{path}', params='{params}', generated_url='{full_url}'")
    return full_url

async def helius_get_txs(session: aiohttp.ClientSession, wallet: str, before: str = None, retries: int = 5, initial_delay: float = 0.2, max_delay: float = 0.6, status_update=None):
    """
    Return a list of parsed txs (up to 100) for `wallet` from Helius.
    Implements jittered sleep, exponential backoff for 429s, and uses helius_rest.
    NOW fetches ALL transaction types (no type=SWAP filter) so that all swap types can be extracted client-side.
    Args:
        session: The aiohttp ClientSession.
        wallet: The wallet public key.
        before: Signature to paginate before.
        retries: Max number of retries for the request.
        initial_delay: Minimum delay for jittered sleep.
        max_delay: Maximum delay for jittered sleep.
        status_update: Optional callback for dashboard status updates.
    Returns:
        list: A list of transaction dictionaries, or an empty list on failure after retries.
    """
    # Print rich wallet header
    rich_log.print_wallet_header(wallet)
    
    # Start the overall timer for this operation
    timer_overall = rich_log.start_timer(f"wallet_txs_{wallet}")
    
    # Helper to add errors to stats if available, specific to this function context
    def _add_tx_error_to_stats(msg_prefix, detail_msg=""):
        if 'stats' in globals() and hasattr(globals()['stats'], 'add_error'):
            full_msg = f"Tx Wallet {wallet}: {msg_prefix}" # Changed from mint to wallet context
            if detail_msg:
                full_msg += f" - {str(detail_msg)[:100]}" # Truncate long details
            globals()['stats'].add_error(full_msg)

    if status_update is None:
        status_update = lambda msg, color=None: None
    # Parameters for the Helius API call
    # --- PATCH: Add versionedTransactionDetails and maxSupportedTransactionVersion for full v0/v1 support ---
    api_params = {
        "limit": 100,
        "versionedTransactionDetails": "full",          # <-- NEW
        "maxSupportedTransactionVersion": 0              # <-- NEW
    }
    if before: 
        api_params["before"] = before
    path = f"addresses/{wallet}/transactions"
    logger.info(f"helius_get_txs: Using Helius API for ALL transaction types for wallet {wallet} (params: {api_params})")
    
    # Track transaction stats
    tx_stats = {
        "total_attempts": 0,
        "transactions_found": 0,
        "swap_transactions": 0,
        "rate_limited": 0
    }
    
    for attempt in range(retries):
        tx_stats["total_attempts"] += 1
        # REMOVED: sleep_duration = random.uniform(initial_delay, max_delay)
        # REMOVED: await asyncio.sleep(sleep_duration)
        # The global tx_limiter handles rate limiting now.
        
        url = helius_rest(path, **api_params)
        if not url:
            err_msg = "Failed to build URL for Helius txs"
            logger.error(f"helius_get_txs: {err_msg} for wallet {wallet}. Check Helius config.")
            _add_tx_error_to_stats(err_msg)
            rich_log.print_error("Transaction Fetch", "URL build failure", 
                                f"Failed to build URL for wallet {wallet}. Check Helius API configuration.")
            return [] # Return empty list if URL generation failed

        try:
            status_update(f"[cyan]Fetching transactions for wallet {wallet} (attempt {attempt+1})[/cyan]", "cyan")
            
            # Start timer for this attempt
            timer_attempt = rich_log.start_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
            
            # Print API call info
            rich_log.print_api_call_start("getTransactions", {
                "wallet": wallet,
                "limit": 100,
                "before": before if before else "None",
                "attempt": f"{attempt+1}/{retries}"
            })
            
            async with tx_limiter: # Apply the transaction rate limiter
                logger.debug(f"helius_get_txs: Attempting GET {url}") # Log URL being hit
                async with session.get(url, timeout=20) as response:
                    logger.info(f"helius_get_txs: Wallet {wallet}, URL: {url}, Status: {response.status}") # Log status
                    if response.status == 200:
                        response_json = await response.json()
                        rich_log.log_response_data("getTransactions", response_json, await response.text())
                        
                        # Record time for API call
                        attempt_time = rich_log.stop_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
                        
                        # Check for Helius error response in a 200 response (happens sometimes)
                        # Helius returns { "error": "Failed to find events…" } when there are no swaps in the window
                        if isinstance(response_json, dict) and response_json.get("error", "").startswith("Failed to find events"):
                            logger.info(f"helius_get_txs: no swaps in this page for wallet {wallet}, treating as empty")
                            
                            # Show API call result with the error but mark as "success" since it's expected
                            rich_log.print_api_call_result(
                                "getTransactions", 
                                attempt_time, 
                                True, 
                                result={
                                    "Status": "No transactions in this page",
                                    "Message": response_json.get("error", "No transactions found")[:100]
                                }
                            )
                            
                            return []
                            
                        # Log and return successful response
                        tx_count = len(response_json) if isinstance(response_json, list) else 0
                        tx_stats["transactions_found"] = tx_count
                        
                        # Track swap transactions if we can
                        swap_count = 0
                        if tx_count > 0 and isinstance(response_json, list):
                            # Count transactions that might have swap instructions
                            swap_count = sum(1 for tx in response_json if 
                                           tx.get("parsedInstructions") and 
                                           any(ix.get("type") in SWAP_TAGS for ix in tx.get("parsedInstructions", [])))
                            tx_stats["swap_transactions"] = swap_count
                        
                        # Show API call results
                        rich_log.print_api_call_result(
                            "getTransactions", 
                            attempt_time, 
                            True, 
                            result={
                                "Transactions": tx_count,
                                "Potential swaps": swap_count,
                                "Before signature": before if before else "None"
                            }
                        )
                        
                        logger.debug(f"helius_get_txs: Wallet {wallet}, Received {len(response_json)} transactions.")
                        return response_json # Successfully fetched transactions
                    elif response.status == 429:
                        # Extract Retry-After header, default to 60s if not present or invalid
                        retry_after_header = response.headers.get("Retry-After")
                        cooldown_seconds = int(retry_after_header) if retry_after_header and retry_after_header.isdigit() else 60 
                        # Clamp cooldown to a reasonable range (e.g., 30s to 600s)
                        cooldown_seconds = min(max(cooldown_seconds, 30), 600) 
                        logger.warning(f"helius_get_txs: Wallet {wallet}, Rate limited (429). Cooling down for {cooldown_seconds}s. Attempt {attempt + 1}/{retries}.")
                        status_update(f"[yellow]Rate limited on txs for {wallet}. Cooling for {cooldown_seconds}s...[/yellow]", "yellow")
                        
                        # Track rate limit
                        tx_stats["rate_limited"] += 1
                        
                        # Stop attempt timer
                        rich_log.stop_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
                        
                        # Show rate limit info
                        rich_log.print_rate_limit(
                            "getTransactions", 
                            cooldown_seconds, 
                            attempt + 1, 
                            retries
                        )
                        
                        if attempt < retries - 1:
                             await asyncio.sleep(cooldown_seconds) # Wait as per Retry-After or default
                        else:
                            logger.error(f"helius_get_txs: Wallet {wallet}, Rate limited on final attempt. Aborting.")
                            _add_tx_error_to_stats("Rate limited (429) on final attempt")
                            
                            # Final error
                            rich_log.print_error(
                                "Transaction Fetch", 
                                "Rate limited on final attempt", 
                                f"Wallet {wallet} hit rate limits on all {retries} attempts."
                            )
                            
                            rich_log.stop_timer(f"wallet_txs_{wallet}")
                            return [] # Failed after retries due to rate limiting
                    else:
                        # Handle other HTTP errors
                        error_text = await response.text()
                        logger.error(f"helius_get_txs: Wallet {wallet}, Helius API error. Status: {response.status}, Message: {error_text}. URL: {url}")
                        _add_tx_error_to_stats(f"API error {response.status}", error_text)
                        
                        # Stop attempt timer if running
                        if f"wallet_txs_attempt{attempt+1}_{wallet}" in rich_log.timers:
                            rich_log.stop_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
                            
                        # Show API error
                        rich_log.print_api_call_result(
                            "getTransactions", 
                            attempt_time if 'attempt_time' in locals() else 0.0, 
                            False, 
                            error=f"HTTP {response.status}: {error_text[:200] if error_text else 'No details'}"
                        )
                        
                        # For critical client errors (400-404 range), don't retry.
                        if response.status in [400, 401, 403, 404]:
                             logger.warning(f"helius_get_txs: Wallet {wallet}, Non-retryable client error {response.status}. Aborting.")
                             _add_tx_error_to_stats(f"Non-retryable client error {response.status}") # Added for immediate abort
                             
                             # Final error
                             rich_log.print_error(
                                "Transaction Fetch", 
                                f"Non-retryable error {response.status}", 
                                "Client error - not retrying"
                             )
                             
                             rich_log.stop_timer(f"wallet_txs_{wallet}")
                             return []
                        # For other errors, if it's the last attempt, return empty
                        if attempt == retries -1 :
                            logger.error(f"helius_get_txs: Wallet {wallet}, API error {response.status} on final attempt. Aborting.")
                            # _add_tx_error_to_stats is already called above for general API error, 
                            # this specific log is just for console distinction on final attempt.
                            
                            # Final error
                            rich_log.print_error(
                                "Transaction Fetch", 
                                f"API error {response.status} on final attempt", 
                                "All retry attempts failed"
                            )
                            
                            rich_log.stop_timer(f"wallet_txs_{wallet}")
                            return []


        except aiohttp.ClientError as e: # Covers ClientResponseError, ClientConnectorError, etc.
            err_msg_client = f"aiohttp.ClientError: {e}"
            logger.error(f"helius_get_txs: Wallet {wallet}, {err_msg_client} on attempt {attempt + 1}/{retries}. URL: {url if 'url' in locals() else 'URL not built'}")
            _add_tx_error_to_stats("ClientError", str(e)) # Add on each attempt for visibility if it repeats
            
            # Stop attempt timer if running
            if f"wallet_txs_attempt{attempt+1}_{wallet}" in rich_log.timers:
                rich_log.stop_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
                
            # Show client error
            rich_log.print_error(
                "Transaction Fetch", 
                f"HTTP Client Error (attempt {attempt+1}/{retries})", 
                str(e)
            )
            
        except asyncio.TimeoutError: # Specifically catch asyncio.TimeoutError
            err_msg_timeout = "Timeout"
            logger.error(f"helius_get_txs: Wallet {wallet}, {err_msg_timeout} on attempt {attempt + 1}/{retries}. URL: {url if 'url' in locals() else 'URL not built'}")
            _add_tx_error_to_stats("Timeout", f"attempt {attempt + 1}") # Add on each attempt
            
            # Stop attempt timer if running
            if f"wallet_txs_attempt{attempt+1}_{wallet}" in rich_log.timers:
                rich_log.stop_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
                
            # Show timeout error
            rich_log.print_error(
                "Transaction Fetch", 
                f"Request Timeout (attempt {attempt+1}/{retries})", 
                "The request timed out after 20 seconds"
            )
            
        except Exception as e: # Catch any other unexpected errors
            err_msg_exc = f"Unexpected error: {e}"
            logger.error(f"helius_get_txs: Wallet {wallet}, {err_msg_exc} on attempt {attempt + 1}/{retries}. URL: {url if 'url' in locals() else 'URL not built'}", exc_info=True)
            _add_tx_error_to_stats("Unexpected error", str(e)) # Add on each attempt
            
            # Stop attempt timer if running
            if f"wallet_txs_attempt{attempt+1}_{wallet}" in rich_log.timers:
                rich_log.stop_timer(f"wallet_txs_attempt{attempt+1}_{wallet}")
                
            # Show unexpected error
            rich_log.print_error(
                "Transaction Fetch", 
                f"Unexpected Error: {type(e).__name__}", 
                str(e)
            )
            
            # If it's the last attempt on an unexpected error, return empty
            if attempt == retries -1 :
                rich_log.stop_timer(f"wallet_txs_{wallet}")
                return []

    # If loop completes without returning, all retries failed
    logger.error(f"helius_get_txs: All {retries} retries failed for wallet {wallet}. Returning empty list.")
    status_update(f"[red]Failed to fetch transactions for {wallet} after {retries} retries.[/red]", "red")
    _add_tx_error_to_stats(f"All {retries} retries failed") # Updated message
    
    # Final error message
    rich_log.print_error(
        "Transaction Fetch", 
        "All retry attempts failed", 
        f"Failed to fetch transactions for wallet {wallet} after {retries} attempts"
    )
    
    # Stop overall timer
    rich_log.stop_timer(f"wallet_txs_{wallet}")
    
    return [] # Return empty list if all retries fail

# Loosened tag test: match any instruction whose type contains 'swap'
def _find_swap(ix_list):
    """Finds the first swap instruction in a list of instructions, matching any type containing 'swap' (case-insensitive),
    or Jupiter router by programId. EXTENDED: Accepts Jupiter v6 router by programId.
    Args:
        ix_list (list): A list of instruction dictionaries.
    Returns:
        dict or None: The swap instruction if found, otherwise None.
    """
    show_details = len(ix_list) <= 10
    if show_details:
        rich_log.debug(f"Examining {len(ix_list)} instructions for swap operations")
        instruction_types = {}
    for ix_index, ix in enumerate(ix_list):
        # Defensive: Check ix is a dict
        if not isinstance(ix, dict):
            logger.warning(f"[_find_swap] Instruction at index {ix_index} is not a dict (type={type(ix)}). Value: {repr(ix)[:200]}. Skipping.")
            continue
        t = (ix.get("type") or "").lower()
        # EXTENDED: Accept Jupiter router by programId if type is empty
        program_id = ix.get("programId")
        if show_details:
            if t:
                instruction_types[t] = instruction_types.get(t, 0) + 1
            else:
                instruction_types["<unknown>"] = instruction_types.get("<unknown>", 0) + 1
        logger.debug(f"Checking instruction type: {t}, programId: {program_id}")
        if "swap" in t or program_id == "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4":
            # Make absolutely sure what we return is a dict
            if isinstance(ix, dict):
                logger.debug(f"Found swap instruction with type '{t}' or Jupiter router: {ix}")
                if show_details:
                    rich_log.console.print(Panel(
                        f"[bold cyan]Type:[/bold cyan] [green]{t}[/green]\n"
                        f"[bold cyan]Source:[/bold cyan] [yellow]{_mint_from(ix, 'source') or 'Unknown'}[/yellow]\n"
                        f"[bold cyan]Destination:[/bold cyan] [yellow]{_mint_from(ix, 'dest') or 'Unknown'}[/yellow]\n"
                        f"[bold cyan]Amount In:[/bold cyan] [yellow]{_amount_from(ix, 'source')}[/yellow]\n"
                        f"[bold cyan]Amount Out:[/bold cyan] [yellow]{_amount_from(ix, 'dest')}[/yellow]",
                        title="[bold green]Swap Instruction Found[/bold green]",
                        border_style="green",
                        expand=False
                    ))
                return ix
    if show_details and 'instruction_types' in locals() and instruction_types and any(k != "<unknown>" for k in instruction_types):
        rich_log.debug("No swap instruction found in this transaction (at least one non-<unknown> type present)")
        types_table = Table(title="Instruction Types", border_style="yellow")
        types_table.add_column("Type", style="cyan")
        types_table.add_column("Count", style="yellow")
        for ins_type, count in instruction_types.items():
            types_table.add_row(ins_type or "<unknown>", str(count))
        rich_log.console.print(types_table)
    logger.debug("No swap instruction found in this batch.")
    return None

def _mint_from(ix, side):
    """Extracts the mint address from an instruction for a given side (source/dest).
    Handles different formats (Jupiter & Raydium).
    
    Args:
        ix (dict): The swap instruction dictionary.
        side (str): "source" or "dest".
        
    Returns:
        str or None: The mint address if found, otherwise None.
    """
    # Prioritize the specific sideMint (e.g., sourceMint, destMint)
    mint_address = ix.get(f"{side}Mint")
    if mint_address:
        # logging.debug(f"Found '{side}Mint': {mint_address} in instruction: {ix}")
        return mint_address
    # Fallback to generic "mint" if side-specific is not present (as per Raydium format indication)
    mint_address = ix.get("mint")
    # logging.debug(f"Using '{side}' (fallback to 'mint'): {mint_address} in instruction: {ix}")
    return mint_address 

def _amount_from(ix, side):
    """Extracts the amount for a given side (source/dest) from an instruction.
    Helius exposes raw integer amounts (smallest unit) – cast to float here.
    
    Args:
        ix (dict): The swap instruction dictionary.
        side (str): "source" or "dest".
        
    Returns:
        float: The amount as a float, or 0.0 if not found.
    """
    amount_raw = ix.get(f"{side}Amount") # Jupiter like, e.g. sourceAmount
    if amount_raw is None:
        pass # Handled by `or 0` in the float conversion line
    
    try:
        amount_float = float(amount_raw or 0)
        return amount_float
    except (ValueError, TypeError) as e:
        logger.warning(f"Could not convert '{side}Amount' ('{amount_raw}') to float: {e}. Defaulting to 0.0.")
        return 0.0

# Add a safe helper for first element extraction

def _safe_first(lst):
    """Return the first element of a list, or None if empty or not a list."""
    return lst[0] if isinstance(lst, list) and lst else None

def extract_swaps(txs: list, wallet: str):
    """Yield rows ready for COPY INTO raw_swaps plus next 'before' signature.
    PATCH: Now supports Helius v0/v1 events.swap structure for direct swap extraction.
    Handles empty tokenInputs/tokenOutputs safely.
    """
    # Start timer for extraction
    timer_extraction = rich_log.start_timer(f"extract_swaps_{wallet}")
    
    # Processing stats
    extraction_stats = {
        "transactions_processed": 0,
        "swaps_found": 0,
        "skipped": {
            "Missing signature": 0,
            "Missing timestamp": 0,
            "Invalid timestamp": 0,
            "No swap instructions": 0,
            "Missing mints": 0,
            "Non-dict transaction": 0,  # New: Track non-dict txs
            "Non-dict instruction": 0,  # New: Track non-dict instructions
            "Malformed swap event": 0,   # PATCH: Track malformed swap events
        }
    }
    
    # Create progress display if many transactions
    progress = None
    task_id = None
    if len(txs) > 20:
        progress = rich_log.create_progress(f"Extracting swaps from {len(txs)} transactions")
        task_id = progress.add_task("Processing transactions...", total=len(txs))
    
    logger.info(f"Extracting swaps from {len(txs)} transactions for wallet: {wallet}")
    
    rows, last_sig = [], None
    
    try:
        # DO NOT use 'with progress:' or any Live context here to avoid Rich LiveError (nested Live contexts not allowed)
        for tx_index, tx in enumerate(txs):
            # If you want, log progress or update dashboard here
            if progress:
                logger.info(f"Swap extraction progress: {tx_index+1}/{len(txs)} for wallet {wallet}")
            # Track transactions processed
            extraction_stats["transactions_processed"] += 1
            
            # Defensive: Check tx is a dict
            if not isinstance(tx, dict):
                logger.warning(f"[extract_swaps] Transaction at index {tx_index} for wallet {wallet} is not a dict (type={type(tx)}). Value: {repr(tx)[:200]}. Skipping.")
                extraction_stats["skipped"]["Non-dict transaction"] += 1
                continue
            
            last_sig = tx.get("signature") 
            if not last_sig:
                logger.warning(f"Transaction at index {tx_index} for wallet {wallet} is missing a signature. Skipping.")
                extraction_stats["skipped"]["Missing signature"] += 1
                continue
            timestamp_unix = tx.get("timestamp")
            if timestamp_unix is None:
                logger.warning(f"Transaction {last_sig} for wallet {wallet} is missing a timestamp. Skipping.")
                extraction_stats["skipped"]["Missing timestamp"] += 1
                continue
            try:
                block_datetime = datetime.datetime.fromtimestamp(timestamp_unix, tz=datetime.timezone.utc)
            except Exception as e:
                logger.warning(f"Could not convert timestamp {timestamp_unix} for tx {last_sig} (wallet {wallet}) to datetime: {e}. Skipping.")
                extraction_stats["skipped"]["Invalid timestamp"] += 1
                continue
            # Build instruction_sources from parsedInstructions or instructions
            instruction_sources = tx.get("parsedInstructions") or tx.get("instructions") or []

            # NEW: Add all parsedInstructions from meta.innerInstructions (CPI swaps)
            for inner_item in tx.get("meta", {}).get("innerInstructions", []):
                # Defensive: Only extend if inner_item is a dict and has 'parsedInstructions' as a list
                if isinstance(inner_item, dict):
                    parsed_inner = inner_item.get("parsedInstructions", [])
                    if isinstance(parsed_inner, list):
                        instruction_sources.extend(parsed_inner)
                    else:
                        logger.warning(f"[extract_swaps] innerInstructions[parsedInstructions] is not a list in tx {last_sig} (wallet {wallet}). Skipping this inner item.")
                        extraction_stats["skipped"]["Non-dict instruction"] += 1
                else:
                    logger.warning(f"[extract_swaps] innerInstructions item is not a dict in tx {last_sig} (wallet {wallet}). Skipping this inner item.")
                    extraction_stats["skipped"]["Non-dict instruction"] += 1

            # Defensive: Only keep dicts in instruction_sources
            filtered_instruction_sources = []
            for ix in instruction_sources:
                if isinstance(ix, dict):
                    filtered_instruction_sources.append(ix)
                else:
                    logger.warning(f"[extract_swaps] Instruction in tx {last_sig} (wallet {wallet}) is not a dict (type={type(ix)}). Value: {repr(ix)[:200]}. Skipping this instruction.")
                    extraction_stats["skipped"]["Non-dict instruction"] += 1

            swap_instruction_details = _find_swap(filtered_instruction_sources)

            # ------------------------------------------------------------------
            # PATCH: Recognize new top-level events.swap (Helius v0/v1 API)
            # ------------------------------------------------------------------
            swap_event = tx.get("events", {}).get("swap")
            if swap_event and not swap_instruction_details:
                logger.info(f"[extract_swaps] Found events.swap in tx {last_sig} for wallet {wallet}.")
                t_in  = _safe_first(swap_event.get("tokenInputs"))
                t_out = _safe_first(swap_event.get("tokenOutputs"))
                swap_instruction_details = {
                    "type": "helius_event_swap",
                    "sourceMint": (t_in or {}).get("mint")
                                  or (swap_event.get("nativeInput")  or {}).get("account"),
                    "destMint":   (t_out or {}).get("mint")
                                  or (swap_event.get("nativeOutput") or {}).get("account"),
                    "sourceAmount": (t_in  or {}).get("rawTokenAmount", {}).get("tokenAmount")
                                    or (swap_event.get("nativeInput")  or {}).get("amount"),
                    "destAmount":   (t_out or {}).get("rawTokenAmount", {}).get("tokenAmount")
                                    or (swap_event.get("nativeOutput") or {}).get("amount"),
                }
                logger.debug(f"[extract_swaps] Parsed events.swap details: {swap_instruction_details}")
            if not swap_instruction_details:
                extraction_stats["skipped"]["No swap instructions"] += 1
                continue
            try:
                mint_in  = _mint_from(swap_instruction_details, "source")
                mint_out = _mint_from(swap_instruction_details, "dest")
                qty_in   = _amount_from(swap_instruction_details, "source")
                qty_out  = _amount_from(swap_instruction_details, "dest")
            except IndexError:
                # tokenInputs or tokenOutputs array was empty – treat as non‑swap
                logger.warning(f"[extract_swaps] Malformed swap event (IndexError) in tx {last_sig} for wallet {wallet}. Skipping.")
                extraction_stats["skipped"]["Malformed swap event"] += 1
                continue
            if not all([mint_in, mint_out]): 
                logger.warning(f"Missing mint_in or mint_out in swap for tx {last_sig} (wallet {wallet}). Details: In={mint_in}, Out={mint_out}. Skipping.")
                extraction_stats["skipped"]["Missing mints"] += 1
                continue
            row_data = (
                block_datetime,
                wallet, 
                mint_in,
                mint_out,
                qty_in,
                qty_out,
                last_sig 
            )
            rows.append(row_data)
            extraction_stats["swaps_found"] += 1
            # Show swap details
            swap_details = {
                "block_time": block_datetime,
                "wallet": wallet,
                "mint_in": mint_in,
                "mint_out": mint_out,
                "qty_in": qty_in,
                "qty_out": qty_out,
                "tx_sig": last_sig
            }
            rich_log.print_swap_details(swap_details)
    finally:
        # Complete progress if we have it
        if progress and task_id:
            if 'tx_index' in locals():
                progress.update(task_id, completed=tx_index+1, description="Swap extraction complete!")
            else:
                progress.update(task_id, completed=len(txs), description="Swap extraction complete!")
    
    # Stop the timer
    extraction_time = rich_log.stop_timer(f"extract_swaps_{wallet}")
    
    # Print extraction summary
    extraction_summary = Panel(
        f"[bold cyan]Wallet:[/bold cyan] [yellow]{wallet}[/yellow]\n"
        f"[bold cyan]Transactions processed:[/bold cyan] [yellow]{extraction_stats['transactions_processed']}[/yellow]\n"
        f"[bold cyan]Swaps extracted:[/bold cyan] [yellow]{extraction_stats['swaps_found']}[/yellow]\n"
        f"[bold cyan]Time taken:[/bold cyan] [yellow]{extraction_time:.2f}s[/yellow]",
        title="[bold green]Swap Extraction Complete[/bold green]" if rows else "[bold yellow]No Swaps Found[/bold yellow]",
        border_style="green" if rows else "yellow",
        expand=False
    )
    rich_log.console.print(extraction_summary)
    
    # Print skipped details if any
    if any(extraction_stats["skipped"].values()):
        skipped_table = Table(title="Skipped Transactions", border_style="yellow")
        skipped_table.add_column("Reason", style="cyan")
        skipped_table.add_column("Count", style="yellow")
        
        for reason, count in extraction_stats["skipped"].items():
            if count > 0:
                skipped_table.add_row(reason, str(count))
                logger.info(f"[extract_swaps] Skipped {count} transactions/instructions due to: {reason}")
                # Log the reason and count for each skip
        
        rich_log.console.print(skipped_table)

    if rows:
        logger.info(f"Extracted {len(rows)} swaps for wallet {wallet}. Last signature processed: {last_sig}")
    return rows, last_sig

async def _price(session: aiohttp.ClientSession, mint: str, ts: datetime.datetime):
    """Fetches the price of a token at a specific timestamp from Jupiter API.
    NOTE: Removed throttled_get. Jupiter may have its own rate limits to consider.
    """
    unix_timestamp = int(ts.timestamp())
    # Ensure _JUPITER base URL ends with / or the path part starts with / correctly
    # urljoin is generally safer for this.
    # For now, direct concatenation:
    url = f"{_JUPITER}?ids={mint}&time={unix_timestamp}"
    logger.debug(f"_price: Requesting Jupiter price for mint {mint} at ts {unix_timestamp} (URL: {url})")
    
    # Add a small generic delay for external API calls if desired, or manage Jupiter rate limits separately.
    # await asyncio.sleep(0.1) # Example small delay if not using a more sophisticated Jupiter strategy

    try:
        # Directly use session.get, remove throttled_get
        async with session.get(url, timeout=15) as r: # Timeout for the specific request
            logger.info(f"_price: Jupiter response status for {url}: {r.status}")
            if r.status == 200:
                data = await r.json()
                price_value = data.get("data", {}).get(mint, {}).get("price")
                if price_value is not None:
                    logger.debug(f"_price: Successfully fetched price for {mint}: {price_value}")
                    return float(price_value)
                else:
                    logger.warning(f"_price: Price data not found for mint {mint} at {ts} in Jupiter response: {data}. URL: {url}")
                    return 0.0
            else:
                # Log non-200 responses from Jupiter
                error_text_jupiter = await r.text()
                logger.error(f"_price: Jupiter API error for mint {mint}. Status: {r.status}, Message: {error_text_jupiter}. URL: {url}")
                return 0.0 # Return 0.0 on API error
                
    except aiohttp.ClientError as e: # Covers ClientResponseError, ClientConnectorError, etc.
        logger.error(f"_price: Jupiter API client error for mint {mint} (URL: {url}): {e}", exc_info=True)
        return 0.0 
    except asyncio.TimeoutError:
        logger.error(f"_price: Timeout error fetching Jupiter price for mint {mint} (URL: {url})", exc_info=True)
        return 0.0
    except (json.JSONDecodeError, TypeError, ValueError) as e: 
        # Attempt to get response text if json decoding fails
        response_text_on_error = "N/A"
        if 'r' in locals() and hasattr(r, 'text'):
            try:
                response_text_on_error = await r.text()
            except:
                pass # Ignore if cannot get text
        logger.error(f"_price: Error processing Jupiter price response for mint {mint} (URL: {url}): {e}. Response: {response_text_on_error}", exc_info=True)
        return 0.0
    except Exception as e: # Catch any other unexpected errors
        logger.error(f"_price: Unexpected error fetching Jupiter price for mint {mint} (URL: {url}): {e}", exc_info=True)
        return 0.0

async def get_price(session: aiohttp.ClientSession, trade_row, window_hours: int = 24):
    """Return (id, price_now, price_future) for COPY back into SQL.
    
    Fetches current and future prices for a given trade.
    
    Args:
        session (aiohttp.ClientSession): The aiohttp session.
        trade_row (dict or asyncpg.Record): A dictionary or record containing trade details
                                            (must have 'id', 'mint_out', 'block_time').
        window_hours (int): The number of hours into the future to fetch the second price.
        
    Returns:
        tuple: (trade_id, price_now, price_future)
    """
    try:
        tr_id = trade_row["id"]
        mint = trade_row["mint_out"]
        ts_block_time = trade_row["block_time"] 
    except KeyError as e:
        logger.error(f"get_price: trade_row is missing a required key: {e}. trade_row contents: {trade_row}")
        raise 

    logger.info(f"Getting prices for trade_id: {tr_id}, mint: {mint}, block_time: {ts_block_time}")

    if ts_block_time.tzinfo is None:
        logger.warning(f"block_time for trade {tr_id} is naive. Assuming UTC.")
        ts_block_time = ts_block_time.replace(tzinfo=datetime.timezone.utc)

    p_now = await _price(session, mint, ts_block_time)

    ts_future = ts_block_time + datetime.timedelta(hours=window_hours)
    p_future = await _price(session, mint, ts_future)

    logger.info(f"Prices for trade {tr_id} ({mint}): Price Now=${p_now:.6f if p_now else 'N/A'}, Price Future (+{window_hours}h)=${p_future:.6f if p_future else 'N/A'}")
    return tr_id, p_now, p_future

async def helius_get_holders(session: aiohttp.ClientSession, mint: str, *,
                             status_update=lambda *_: None, top_n: int = 100,  # PATCH: Default top_n=20 to avoid deprioritized errors
                             db_conn=None):
    """
    Return a tuple: (list of wallet addresses that hold the given SPL-Token mint, error_message or None).
    On error, returns ([], error_message).
    PATCH: Default top_n=20 to avoid 'request deprioritized' errors for large mints (e.g., USDC).
    """
    # If we have a database connection, try to fetch the token name
    if db_conn:
        try:
            await rich_log.fetch_token_names(db_conn, [mint])
        except Exception as e:
            rich_log.error(f"Error fetching token name for {mint}: {e}")
            # Continue anyway, we'll use the abbreviated mint
    
    # Print rich token header with token info
    rich_log.print_token_header(mint)
    
    # Start the overall timer for this operation
    timer_overall = rich_log.start_timer(f"token_holders_{mint}")

    # Helper to add errors to stats if available
    def _add_error_to_stats(msg_prefix, detail_msg=""):
        if 'stats' in globals() and hasattr(globals()['stats'], 'add_error'):
            full_msg = f"{mint}: {msg_prefix}" 
            if detail_msg:
                full_msg += f" - {str(detail_msg)[:100]}" # Truncate long details
            globals()['stats'].add_error(full_msg)

    # Create skipped accounts tracking
    skipped_accounts = {
        "Program addresses": 0,
        "Zero balances": 0, 
        "Invalid data format": 0,
        "Missing owner": 0
    }

    if not RPC_URL or not API_KEY:
        err_msg = "HELIUS_RPC_URL or HELIUS_API_KEY not set"
        logger.error(f"helius_get_holders: {err_msg} for mint {mint}.")
        status_update(f"[red]Holder fetch config error for {mint}[/red]", "red")
        _add_error_to_stats("Holders config error", err_msg)
        rich_log.print_error("Token Holder Fetch", f"Configuration error: {err_msg}")
        return [], err_msg

    # rpc_url = f"{RPC_URL}?api-key={API_KEY}"
    rpc_url = RPC_URL if '?api-key=' in RPC_URL else f"{RPC_URL}?api-key={API_KEY}" # Safeguard against double-appending
    request_id_largest = str(random.randint(1, 1_000_000))
    request_id_info = str(random.randint(1, 1_000_000))

    # --- 1️⃣  getTokenLargestAccounts  -------------------------------------
    logger.info(f"helius_get_holders (step 1): Fetching top {top_n} largest token accounts for mint {mint} using {rpc_url}")
    status_update(f"[magenta]Fetching largest token accounts for {mint} (step 1/2)...[/magenta]", "magenta")
    
    payload_largest = {
        "jsonrpc": "2.0",
        "id": request_id_largest,
        "method": "getTokenLargestAccounts",
        "params": [mint, {"commitment": "confirmed"}],
    }

    token_accts = []
    error_message = None
    # PATCH: Add retry loop for step 1 (getTokenLargestAccounts)
    step1_retries = 3
    for attempt in range(1, step1_retries + 1):
        try:
            # Start timer for step 1 (per attempt)
            timer_step1 = rich_log.start_timer(f"token_holders_step1_{mint}_attempt{attempt}")
            rich_log.print_api_call_start("getTokenLargestAccounts", {
                "mint": mint,
                "top_n": top_n,
                "commitment": "confirmed",
                "attempt": f"{attempt}/{step1_retries}"
            })
            async with holder_limiter:
                logger.debug(f"helius_get_holders (step 1): Attempt {attempt} POST to {rpc_url} with payload: {json.dumps(payload_largest)}")
                async with session.post(rpc_url, json=payload_largest, timeout=90) as r_largest:
                    logger.info(f"helius_get_holders (step 1): Mint {mint}, Attempt {attempt}, Response status: {r_largest.status}")
                    if r_largest.status != 200:
                        error_text_largest = await r_largest.text()
                        logger.error(f"helius_get_holders (step 1): Mint {mint}, Attempt {attempt}, RPC error. Status: {r_largest.status}, Message: {error_text_largest}. URL: {rpc_url}")
                        status_update(f"[red]RPC error (step 1) {r_largest.status} for {mint} (attempt {attempt})[/red]", "red")
                        _add_error_to_stats(f"RPC error S1: {r_largest.status}", error_text_largest)
                        rich_log.print_api_call_result(
                            "getTokenLargestAccounts", 
                            rich_log.stop_timer(f"token_holders_step1_{mint}_attempt{attempt}"), 
                            False, 
                            error=f"HTTP {r_largest.status}: {error_text_largest[:200]}..."
                        )
                        error_message = f"RPC error (step 1): {error_text_largest}"
                        # Only retry on deprioritized, otherwise break
                        break
                    data_largest = await r_largest.json()
                    # DEBUG: Print and log the full response from getTokenLargestAccounts
                    print("\n[DEBUG] getTokenLargestAccounts raw response:")
                    print(json.dumps(data_largest, indent=2))
                    logger.info(f"[DEBUG] getTokenLargestAccounts raw response: {json.dumps(data_largest)[:1000]}")
                    rich_log.log_response_data("getTokenLargestAccounts", data_largest, await r_largest.text())
                    step1_time = rich_log.stop_timer(f"token_holders_step1_{mint}_attempt{attempt}")
                    rich_log.print_api_call_result(
                        "getTokenLargestAccounts", 
                        step1_time, 
                        True, 
                        result={
                            "Accounts found": len(data_largest.get("result", {}).get("value", [])),
                            "Response time": f"{step1_time:.2f}s",
                            "attempt": f"{attempt}/{step1_retries}"
                        }
                    )
            # PATCH: Retry with back-off if 'Request deprioritized' error is returned in JSON
            if "error" in data_largest:
                rpc_err_msg = data_largest['error'].get('message', 'Unknown RPC error')
                if "Request deprioritized" in rpc_err_msg:
                    logger.warning(f"helius_get_holders (step 1): Mint {mint}, got 'Request deprioritized' on attempt {attempt}. Backing off and retrying...")
                    status_update(f"[yellow]Request deprioritized for {mint} (attempt {attempt}). Backing off and retrying...[/yellow]", "yellow")
                    await asyncio.sleep(random.uniform(8, 12))  # back-off before retry
                    continue  # retry the for-loop
                logger.warning(f"helius_get_holders (step 1): Mint {mint}, RPC call returned an error in JSON: {data_largest['error']}. Payload: {payload_largest}")
                status_update(f"[red]RPC error (step 1, in JSON) for {mint} (attempt {attempt})[/red]", "red")
                _add_error_to_stats("RPC error S1 (JSON)", rpc_err_msg)
                rich_log.print_error("Token Holder Fetch", "RPC Error in JSON response", rpc_err_msg)
                error_message = f"RPC error (step 1, in JSON): {rpc_err_msg}"
                break
            if "result" not in data_largest or "value" not in data_largest["result"]:
                warn_msg = "'result.value' not found in response (S1)"
                logger.warning(f"helius_get_holders (step 1): Mint {mint}, {warn_msg} (attempt {attempt}). Data: {data_largest}")
                status_update(f"[yellow]No 'result.value' (step 1) for {mint} (attempt {attempt})[/yellow]", "yellow")
                _add_error_to_stats(warn_msg)
                rich_log.print_error("Token Holder Fetch", "Invalid response format", "Missing 'result.value' in response")
                error_message = warn_msg
                break
            accounts_data = data_largest["result"]["value"]
            if not accounts_data:
                info_msg = "No token accounts returned by RPC (S1)"
                logger.info(f"helius_get_holders (step 1): {info_msg} for mint {mint} (attempt {attempt}).")
                status_update(f"[yellow]No token accounts returned by RPC for {mint} (step 1, attempt {attempt})[/yellow]", "yellow")
                _add_error_to_stats(info_msg) # Show in errors as it's a key reason for no holders
                rich_log.print_error("Token Holder Fetch", "No token accounts", f"No token accounts found for {mint}")
                error_message = info_msg
                break
            # Get the top_n accounts - we'll filter for non-zero balances in the next step
            token_accts = [acc["address"] for acc in accounts_data[:top_n] if acc and "address" in acc]
            logger.info(
                f"helius_get_holders (step 1): Collected {len(token_accts)} token "
                f"accounts for mint {mint} (from {len(accounts_data)} returned, requested top_n={top_n}). (attempt {attempt})"
            )
            # Success, break out of retry loop
            break
        except asyncio.TimeoutError:
            err_msg = f"Timeout (S1, attempt {attempt})"
            logger.error(f"helius_get_holders (step 1): Timeout for mint {mint} (attempt {attempt}). URL: {rpc_url}", exc_info=True)
            status_update(f"[red]Timeout (step 1) for {mint} (attempt {attempt})[/red]", "red")
            _add_error_to_stats(err_msg)
            rich_log.print_error("Token Holder Fetch (Step 1)", "Timeout", f"Request timed out after 90s (attempt {attempt})")
            rich_log.stop_timer(f"token_holders_step1_{mint}_attempt{attempt}")
            error_message = err_msg
            # Only retry on deprioritized, otherwise break
            break
        except Exception as e:
            err_msg = f"Unexpected error (S1, attempt {attempt}): {e}"
            logger.error(f"helius_get_holders (step 1): Unexpected error for mint {mint} (attempt {attempt}). URL: {rpc_url}. Error: {e}", exc_info=True)
            status_update(f"[red]Unexpected error (step 1) for {mint} (attempt {attempt}): {e}[/red]", "red")
            _add_error_to_stats("Unexpected error S1", str(e))
            rich_log.print_error("Token Holder Fetch (Step 1)", f"Error: {type(e).__name__}", str(e))
            rich_log.stop_timer(f"token_holders_step1_{mint}_attempt{attempt}")
            error_message = err_msg
            break

    if not token_accts:
        info_msg = "No relevant token accounts after S1 processing"
        logger.info(f"helius_get_holders: {info_msg} for mint {mint} after filtering.")
        status_update(f"[yellow]No relevant token accounts for {mint} (step 1 done)[/yellow]", "yellow")
        _add_error_to_stats(info_msg) # Important for diagnostics
        rich_log.print_error("Token Holder Fetch", "No token accounts found", "No accounts to process after filtering")
        error_message = info_msg
        return [], error_message

    # --- 2️⃣  getMultipleAccounts  -----------------------------------------
    logger.info(f"helius_get_holders (step 2): Fetching owner info for {len(token_accts)} token accounts of mint {mint}.")
    status_update(f"[magenta]Fetching owner info for {mint} (step 2/2)...[/magenta]", "magenta")

    # Create progress display
    progress = rich_log.create_progress(f"Processing token accounts for {rich_log.token_name(mint)}")
    task_id = progress.add_task("Retrieving account details...", total=len(token_accts) if token_accts else 0)
    
    # --- PATCH: Batch getMultipleAccounts in chunks of 20 ---
    batch_size = 200  # 100 is safe for both free & paid Helius tiers
    account_details = []  # Collect all account details from all batches
    owners = []
    try:
        # Start timer for step 2
        timer_step2 = rich_log.start_timer(f"token_holders_step2_{mint}")
        
        # Print API call details
        rich_log.print_api_call_start("getMultipleAccounts", {
            "accounts": f"{len(token_accts)} token accounts",
            "encoding": "jsonParsed",
            "commitment": "confirmed",
            "batch_size": batch_size
        })
        
        # DO NOT use 'with progress:' here to avoid Rich LiveError (nested Live contexts not allowed)
        # Instead, just update progress manually or use logging/dashboard
        for i in range(0, len(token_accts), batch_size):
            batch = token_accts[i:i+batch_size]
            payload_info = {
                "jsonrpc": "2.0",
                "id": f"{request_id_info}_{i//batch_size+1}",
                "method": "getMultipleAccounts",
                "params": [batch, {"encoding": "jsonParsed", "commitment": "confirmed"}],
            }
            logger.info(f"helius_get_holders (step 2): Batch {i//batch_size+1} - Requesting {len(batch)} accounts for mint {mint}")
            # Instead of progress.update, log progress or update dashboard if needed
            logger.info(f"Batch {i//batch_size+1}/{(len(token_accts) + batch_size - 1) // batch_size} for {mint}: {len(batch)} accounts")
            async with holder_limiter:
                async with session.post(rpc_url, json=payload_info, timeout=60) as r_info:
                    logger.info(f"helius_get_holders (step 2): Mint {mint}, Batch {i//batch_size+1}, Response status: {r_info.status}")
                    if r_info.status != 200:
                        error_text_info = await r_info.text()
                        logger.error(f"helius_get_holders (step 2): Mint {mint}, Batch {i//batch_size+1}, RPC error. Status: {r_info.status}, Message: {error_text_info}. URL: {rpc_url}")
                        status_update(f"[red]RPC error (step 2, batch {i//batch_size+1}) {r_info.status} for {mint}[/red]", "red")
                        _add_error_to_stats(f"RPC error S2: {r_info.status}", error_text_info)
                        # Rich log the API error
                        rich_log.print_api_call_result(
                            "getMultipleAccounts", 
                            rich_log.stop_timer(f"token_holders_step2_{mint}"), 
                            False, 
                            error=f"HTTP {r_info.status}: {error_text_info[:200]}... (batch {i//batch_size+1})"
                        )
                        error_message = f"RPC error (step 2, batch {i//batch_size+1}): {error_text_info}"
                        return [], error_message
                    info_data = await r_info.json()
                    # Log response for this batch
                    rich_log.log_response_data("getMultipleAccounts", info_data, await r_info.text())
                    # Check for error in JSON
                    if "error" in info_data:
                        rpc_err_msg_s2 = info_data['error'].get('message', 'Unknown RPC error S2')
                        logger.warning(f"helius_get_holders (step 2): Mint {mint}, Batch {i//batch_size+1}, RPC call (getMultipleAccounts) returned an error in JSON: {info_data['error']}. Payload: {payload_info}")
                        status_update(f"[red]RPC error (step 2, batch {i//batch_size+1}, in JSON) for {mint}[/red]", "red")
                        _add_error_to_stats("RPC error S2 (JSON)", rpc_err_msg_s2)
                        rich_log.print_error("Token Holder Fetch (Step 2)", "RPC Error in response", rpc_err_msg_s2)
                        error_message = f"RPC error (step 2, batch {i//batch_size+1}, in JSON): {rpc_err_msg_s2}"
                        return [], error_message
                    if "result" not in info_data or "value" not in info_data["result"]:
                        warn_msg_s2 = f"'result.value' not found in response (S2, batch {i//batch_size+1})"
                        logger.warning(f"helius_get_holders (step 2): Mint {mint}, Batch {i//batch_size+1}, {warn_msg_s2}. Data: {info_data}")
                        status_update(f"[yellow]No 'result.value' (step 2, batch {i//batch_size+1}) for {mint}[/yellow]", "yellow")
                        _add_error_to_stats(warn_msg_s2)
                        rich_log.print_error("Token Holder Fetch (Step 2)", "Invalid response format", "Missing 'result.value' field")
                        error_message = warn_msg_s2
                        return [], error_message
                    chunk = info_data["result"]["value"]
                    account_details.extend(chunk)
                    logger.info(f"helius_get_holders (step 2): Mint {mint}, Batch {i//batch_size+1}, Retrieved {len(chunk)} account details.")
                    # Instead of progress.update, log batch completion
                    logger.info(f"Batch {i//batch_size+1} complete! {len(account_details)}/{len(token_accts)} accounts processed.")
        # Record time for step 2 API call
        step2_api_time = rich_log.stop_timer(f"token_holders_step2_{mint}")
        # Rich log API success
        rich_log.print_api_call_result(
            "getMultipleAccounts", 
            step2_api_time, 
            True, 
            result={
                "Accounts retrieved": len(account_details),
                "Batches": (len(token_accts) + batch_size - 1) // batch_size,
                "Response time": f"{step2_api_time:.2f}s",
            }
        )

        if not account_details:
            info_msg_no_final_owners = "No account details found after processing"
            logger.info(f"helius_get_holders: {info_msg_no_final_owners} for token {mint} from {len(account_details)} details processed.")
            status_update(f"[yellow]No account details for {mint}[/yellow]", "yellow")
            _add_error_to_stats(info_msg_no_final_owners, f"{len(account_details)} acct_details processed")
            rich_log.print_error("Token Holder Fetch", "No account details found", 
                               f"Processed {len(account_details)} accounts but found no account details")
            error_message = info_msg_no_final_owners
            return [], error_message

        # Start processing timer
        processing_timer = rich_log.start_timer(f"token_holders_processing_{mint}")
        progress.update(task_id, completed=0, total=len(account_details))
        
        for i, acct_detail in enumerate(account_details):
            progress.update(task_id, completed=i)
            
            # Check for None and expected structure before accessing deeply nested keys
            if not acct_detail:
                logger.debug(f"helius_get_holders (step 2): Encountered None account_detail item for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue

            account_data = acct_detail.get("data")
            if not account_data or not isinstance(account_data, dict):
                logger.debug(f"helius_get_holders (step 2): Missing/invalid 'data' in account_detail for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue

            parsed_info_outer = account_data.get("parsed")
            if not parsed_info_outer or not isinstance(parsed_info_outer, dict):
                logger.debug(f"helius_get_holders (step 2): Missing/invalid 'parsed' in account_data for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue
            
            info = parsed_info_outer.get("info")
            if not info or not isinstance(info, dict):
                logger.debug(f"helius_get_holders (step 2): Missing/invalid 'info' in parsed_info for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue

            owner = info.get("owner")
            if not owner:
                logger.debug(f"helius_get_holders (step 2): Missing owner in info for mint {mint}. Skipping.")
                skipped_accounts["Missing owner"] += 1
                continue
            
            # Filter for accounts with non-zero balance
            token_amount_info = info.get("tokenAmount")
            if not token_amount_info or not isinstance(token_amount_info, dict):
                logger.debug(f"helius_get_holders (step 2): Missing/invalid tokenAmount for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue
                
            # Get the UI amount and check if it's > 0
            ui_amount = token_amount_info.get("uiAmount")
            if ui_amount is None:
                logger.debug(f"helius_get_holders (step 2): Missing uiAmount for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue
                
            try:
                amount = float(ui_amount)
            except (ValueError, TypeError):
                logger.debug(f"helius_get_holders (step 2): Invalid uiAmount '{ui_amount}' for mint {mint}. Skipping.")
                skipped_accounts["Invalid data format"] += 1
                continue
                
            # Only include accounts with positive balance
            if amount <= 0:
                logger.debug(f"helius_get_holders (step 2): Skipping zero/negative balance account for mint {mint}, owner {owner}: {amount}")
                skipped_accounts["Zero balances"] += 1
                continue
                
            # Filter out program addresses (typically non-ed25519 curve)
            # Quick heuristic: standard ed25519 keys are 44 chars in base58
            if owner and len(owner) == 44:
                owners.append(owner)
                logger.debug(f"helius_get_holders (step 2): Added owner {owner} for mint {mint}, balance: {amount}")
            else:
                logger.debug(f"helius_get_holders (step 2): Skipping non-standard address {owner} for mint {mint}")
                skipped_accounts["Program addresses"] += 1
                
        # Complete the progress
        progress.update(task_id, completed=len(account_details), description="Account processing complete!")
        
        # Record processing time
        processing_time = rich_log.stop_timer(f"token_holders_processing_{mint}")
        
        # Deduplicate owners
        original_count = len(owners)
        if owners:
            owners = list(dict.fromkeys(owners)) # Deduplicate, preserves order
            deduped_count = len(owners)
            logger.info(f"helius_get_holders (step 2): Deduplicated owners for mint {mint}. Original: {original_count}, Deduped: {deduped_count}.")
            
            # Calculate how many duplicates were removed
            duplicates_removed = original_count - deduped_count
            if duplicates_removed > 0:
                skipped_accounts["Duplicate wallets"] = duplicates_removed

        if not owners:
            info_msg_no_final_owners = "No owners found with positive balances after filtering"
            logger.info(f"helius_get_holders: {info_msg_no_final_owners} for token {mint} from {len(account_details)} details processed.")
            status_update(f"[yellow]No owners with positive balances for {mint}[/yellow]", "yellow")
            _add_error_to_stats(info_msg_no_final_owners, f"{len(account_details)} acct_details processed")
            rich_log.print_error("Token Holder Fetch", "No eligible holders found", 
                               f"Processed {len(account_details)} accounts but found no eligible holders after filtering")
            error_message = info_msg_no_final_owners
            return [], error_message

        # Stop the overall timer
        overall_time = rich_log.stop_timer(f"token_holders_{mint}")
        
        # Calculate the processed vs. skipped summary
        total_processed = len(account_details) if account_details else 0
        
        # Print final stats
        rich_log.print_holder_stats(
            mint=mint,
            elapsed_time=overall_time,
            total_accounts=total_processed,
            holder_count=len(owners),
            skipped=skipped_accounts,
            added_to_queue=len(owners)  # Assuming all found owners will be added to queue
        )

        logger.info(f"helius_get_holders: Successfully processed token {mint}. Found {len(owners)} distinct wallet owners with positive balances from {len(token_accts)} token accounts (top_n={top_n}).")
        status_update(f"[green]Found {len(owners)} holders for {mint}[/green]", "green")
        return owners, None

    except asyncio.TimeoutError:
        err_msg_s2_timeout = "Timeout (S2)"
        logger.error(f"helius_get_holders (step 2): Timeout for mint {mint} during getMultipleAccounts. URL: {rpc_url}", exc_info=True)
        status_update(f"[red]Timeout (step 2) for {mint}[/red]", "red")
        _add_error_to_stats(err_msg_s2_timeout)
        rich_log.print_error("Token Holder Fetch (Step 2)", "Timeout", "Request timed out after 60s")
        rich_log.stop_timer(f"token_holders_{mint}")
        error_message = err_msg_s2_timeout
        return [], error_message
    except Exception as e:
        err_msg_s2_exc = f"Unexpected error (S2): {e}"
        logger.error(f"helius_get_holders (step 2): Unexpected error for mint {mint} during getMultipleAccounts. URL: {rpc_url}. Error: {e}", exc_info=True)
        status_update(f"[red]Unexpected error (step 2) for {mint}: {e}[/red]", "red")
        _add_error_to_stats("Unexpected error S2", str(e))
        rich_log.print_error("Token Holder Fetch (Step 2)", f"Error: {type(e).__name__}", str(e))
        rich_log.stop_timer(f"token_holders_{mint}")
        error_message = err_msg_s2_exc
        return [], error_message

# --- Example Usage (for testing, can be removed or kept in __main__) ---
async def _run_examples():
    logger.info("Running helper function examples...")
    # Example for helius_get_txs and extract_swaps
    # Requires a valid Helius API key and a known wallet with recent swap activity.
    # HELIUS_API_KEY_EXAMPLE = os.getenv("HELIUS_API_KEY") # Get from env for testing
    # WALLET_EXAMPLE = '6kbwsSY4hL6WVadLRLnWV2irkMN2AvFZVAS8McKJmAtJ' # Example wallet
    # if HELIUS_API_KEY_EXAMPLE:
    #     async with aiohttp.ClientSession() as session:
    #         logger.info(f"Example: Testing helius_get_txs with wallet {WALLET_EXAMPLE}")
    #         try:
    #             txs_example = await helius_get_txs(session, WALLET_EXAMPLE, HELIUS_API_KEY_EXAMPLE)
    #             if txs_example:
    #                 logger.info(f"Example: Fetched {len(txs_example)} transactions. First tx example: {txs_example[0] if txs_example else 'N/A'}")
    #                 swaps_example, last_sig_example = extract_swaps(txs_example, WALLET_EXAMPLE)
    #                 logger.info(f"Example: Extracted {len(swaps_example)} swaps. Last sig: {last_sig_example}. Example swap: {swaps_example[0] if swaps_example else 'N/A'}")
    #             else:
    #                 logger.info("Example: No transactions returned by helius_get_txs.")
    #         except Exception as e:
    #             logger.error(f"Error in helius/extract example: {e}", exc_info=True)
    # else:
    #     logger.warning("Skipping helius_get_txs example as HELIUS_API_KEY is not set in environment.")

    # Example for get_price
    async with aiohttp.ClientSession() as price_session:
        logger.info("Example: Testing get_price")
        # Mock trade_row as it would come from asyncpg.Record
        mock_trade_row = {
            "id": 123,
            "mint_out": "So11111111111111111111111111111111111111112", # SOL mint
            "block_time": datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=1) # 1 day ago
        }
        try:
            tr_id_res, p_n, p_f = await get_price(price_session, mock_trade_row, window_hours=24)
            logger.info(f"Example get_price result: ID={tr_id_res}, PriceNow=${p_n}, PriceFuture=${p_f}")
        except Exception as e:
            logger.error(f"Error in get_price example: {e}", exc_info=True)
    logger.info("Helper function examples finished.")

if __name__ == "__main__":
    # This allows running the examples if the script is executed directly.
    # Note: Ensure HELIUS_API_KEY is in your environment if testing helius_get_txs.
    # logging.info("Running utils/helpers.py standalone to test examples.")
    # asyncio.run(_run_examples())
    logger.info("utils/helpers.py executed. Examples are available in _run_examples() but commented out by default.")

# Remove the final logging lines that were specific to the previous state of the file
# logging.info("utils/helpers.py module fully processed and new content applied.") 