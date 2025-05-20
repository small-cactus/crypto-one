import asyncpg, asyncio, os, aiohttp, datetime
from crypto_pipeline.utils.helpers import get_price
import logging # Added for extensive logging
import yaml # Added to load config

# Configure basic logging (added)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# This script is responsible for fetching prices and labeling trades with ROI.

# Load config
try:
    with open("crypto_pipeline/config.yaml", 'r') as f:
        cfg = yaml.safe_load(f)
    logging.info("Configuration loaded successfully.")
except Exception as e:
    logging.error(f"Error loading config: {e}")
    cfg = {}  # Default empty config

# Database URL from environment variable
DB = os.getenv("DB_URL")
# Get ROI thresholds from environment or config
roi_pos = float(os.getenv("ROI_POSITIVE", cfg.get('roi_positive', 0.03)))
roi_neg = float(os.getenv("ROI_NEGATIVE", cfg.get('roi_negative', -0.03)))
CONFIG_ROI_WINDOW_HOURS = cfg.get('roi_window_hours', 24)

logging.info(f"Using ROI thresholds: positive={roi_pos}, negative={roi_neg}")

# Check if DB_URL is set
if not DB:
    logging.critical("DB_URL environment variable not set. Price worker cannot connect to the database. Exiting.")
    # In a real service, this might prevent startup.
    # For this script, we'll let it fail later if it tries to connect.
    # exit(1) # Or raise an error

async def label_trades():
    """Fetches trades without price information, gets their current and future prices using get_price,
    calculates ROI, assigns a label, and updates the database.
    """
    logging.info("Starting label_trades function...")

    if not DB:
        logging.error("DB_URL not set. Cannot proceed with label_trades.")
        return

    # Create a database pool
    logging.info(f"Creating database pool for price worker (DB: {DB})")
    try:
        # Added timeouts for pool creation and commands
        pool = await asyncpg.create_pool(DB, min_size=1, max_size=10, command_timeout=60, )
        logging.info("Database pool created for price worker.")
    except Exception as e:
        logging.error(f"Failed to create database pool for price worker: {e}", exc_info=True)
        return

    trades_to_label = []
    try:
        async with pool.acquire() as conn:
            # Fetch trades that need price_out_usd to be updated (currently null)
            # Edited SELECT line to include id as used in the new get_price helper
            # The query now selects id, mint_out, block_time.
            # Limit to a manageable batch size (e.g., 100 or 1000)
            query = "SELECT id, mint_out, block_time FROM raw_swaps WHERE price_out_usd IS NULL LIMIT 1000" # CHANGED
            logging.info(f"Executing query to fetch trades to label: {query}")
            trades_to_label = await conn.fetch(query)
            logging.info(f"Fetched {len(trades_to_label)} trades to label.")
    except Exception as e:
        logging.error(f"Database error fetching trades to label: {e}", exc_info=True)
        await pool.close() # Close pool on error during fetch
        return

    if not trades_to_label:
        logging.info("No trades found requiring price labeling at this time.")
        await pool.close()
        return

    tasks = []
    # Create an aiohttp session for making HTTP requests to price oracle (Jupiter via get_price)
    async with aiohttp.ClientSession() as session:
        logging.info(f"Creating {len(trades_to_label)} price fetching tasks...")
        for trade_row_from_db in trades_to_label:
            # get_price expects session, trade_row (dict-like), and optionally window_hours
            # trade_row_from_db is an asyncpg.Record, which is dict-like.
            # Pass window_hours from config if get_price is updated to use it.
            # The new get_price in info.info takes window_hours.
            tasks.append(get_price(session, trade_row_from_db, window_hours=CONFIG_ROI_WINDOW_HOURS))
        
        logging.info(f"Gathering results from {len(tasks)} price fetching tasks...")
        # Execute all price fetching tasks concurrently
        # return_exceptions=True allows us to handle errors for individual tasks gracefully
        price_results = await asyncio.gather(*tasks, return_exceptions=True)
        logging.info(f"Gathered {len(price_results)} results from price fetching tasks.")

    # Update database with fetched prices, ROI, and labels
    update_count = 0
    error_count = 0
    try:
        async with pool.acquire() as conn:
            logging.info(f"Starting to update {len(price_results)} trades in the database with price info...")
            for i, result_item in enumerate(price_results):
                original_trade_record = trades_to_label[i] # For logging context if needed
                
                if isinstance(result_item, Exception):
                    error_count += 1
                    logging.error(f"Error fetching price for trade_id {original_trade_record['id']} (mint: {original_trade_record['mint_out']}): {result_item}. Skipping update for this trade.", exc_info=isinstance(result_item, Exception)) # Log stack trace if it's an actual exception object
                    continue # Skip to the next result if an error occurred

                # Unpack results: tr_id, current price (p_now), future price (p_future)
                # This is the structure returned by the new get_price helper.
                tr_id, p_now, p_future = result_item
                
                if p_now is None or p_future is None:
                    logging.warning(f"Trade ID {tr_id}: Missing current price (${p_now}) or future price (${p_future}). Cannot calculate ROI or label. Skipping update.")
                    # Optionally, update with p_now if available, but ROI/label depend on both
                    # For now, we skip if either is missing, as ROI calculation would be incomplete.
                    # await conn.execute("UPDATE raw_swaps SET price_out_usd=$1 WHERE id=$2", p_now, tr_id) # Example if only updating p_now
                    continue

                # Calculate ROI (Return on Investment)
                roi = None
                if p_now > 0: # Avoid division by zero if p_now is 0 or negative (though prices usually positive)
                    roi = (p_future - p_now) / p_now
                    logging.info(f"Trade ID {tr_id}: Current Price=${p_now:.6f}, Future Price=${p_future:.6f}, Calculated ROI={roi:.4f}")
                else:
                    logging.warning(f"Trade ID {tr_id}: Current price (p_now) is {p_now}. Cannot calculate ROI. Skipping ROI and label.")
                    # Only update price_out_usd, leave ROI and label as NULL
                    try:
                        await conn.execute("UPDATE raw_swaps SET price_out_usd=$1 WHERE id=$2", p_now, tr_id)
                        logging.info(f"Updated only price_out_usd for trade ID {tr_id} as ROI could not be calculated.")
                        update_count +=1
                    except Exception as db_exc:
                        logging.error(f"Database error updating price_out_usd for trade ID {tr_id}: {db_exc}", exc_info=True)
                        error_count +=1
                    continue # Move to next trade

                # Determine label based on ROI
                label = None
                if roi is not None: # Should be true if p_now > 0
                    if roi >= roi_pos:
                        label = 1 # Positive trade
                        logging.info(f"Trade ID {tr_id}: ROI >= {roi_pos}, Label=1 (Positive)")
                    elif roi <= roi_neg:
                        label = 0 # Negative trade
                        logging.info(f"Trade ID {tr_id}: ROI <= {roi_neg}, Label=0 (Negative)")
                    else:
                        # Trades between negative and positive thresholds are considered neutral (no label / NULL)
                        logging.info(f"Trade ID {tr_id}: ROI between {roi_neg} and {roi_pos}, Label=None (Neutral)")
                else:
                    # This case should ideally be caught by p_now > 0 check earlier
                    logging.warning(f"Trade ID {tr_id}: ROI is None (unexpected if p_now > 0). Label=None.")

                # Update the raw_swaps table
                try:
                    logging.debug(f"Updating trade ID {tr_id} with price_out_usd=${p_now}, roi_24h={roi}, label={label}")
                    # The column `roi_24h` is based on original schema. `label` for 1/0.
                    # `processed` flag is handled by feature builder.
                    await conn.execute(
                        "UPDATE raw_swaps SET price_out_usd=$1, roi_24h=$2, label=$3 WHERE id=$4",
                        p_now, roi, label, tr_id
                    )
                    update_count += 1
                    logging.debug(f"Successfully updated trade ID {tr_id}.")
                except Exception as db_exc:
                    logging.error(f"Database error updating trade ID {tr_id} with full info: {db_exc}", exc_info=True)
                    error_count += 1
            
            logging.info(f"Finished processing price results. Successful updates: {update_count}. Errors: {error_count}.")
    except Exception as e:
        logging.error(f"An error occurred during the database update phase of label_trades: {e}", exc_info=True)
    finally:
        # Ensure the pool is closed when done or if an error occurs before this point
        if 'pool' in locals() and pool:
            logging.info("Closing database pool for price worker.")
            await pool.close()
    
    logging.info("label_trades function finished.")

# Entry point for the script
if __name__ == "__main__":
    logging.info("Starting price_worker.py script...")
    if not DB:
        logging.critical("CRITICAL: DB_URL environment variable is not set. Exiting price_worker.")
    else:
        asyncio.run(label_trades())
    logging.info("price_worker.py script finished or exited.")

# Developer Note from info.info:
# get_price queries Jupiter twice: spot price at block_time and spot price at block_time + 24h.
# This is now handled by the new get_price in utils.helpers.py 