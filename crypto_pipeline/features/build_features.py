import duckdb
import pandas as pd
import numpy as np
import yaml
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Log script entry
logging.info("Starting features/build_features.py script")

# --- Configuration Loading ---
CONFIG_FILE_PATH = "crypto_pipeline/config.yaml"
logging.info(f"Loading configuration from {CONFIG_FILE_PATH}")
try:
    with open(CONFIG_FILE_PATH, 'r') as f:
        cfg = yaml.safe_load(f)
    logging.info("Configuration loaded successfully.")
    # Log key configuration values if needed, e.g., cfg['db_url']
except FileNotFoundError:
    logging.error(f"Configuration file {CONFIG_FILE_PATH} not found. Exiting.")
    exit(1)
except yaml.YAMLError as e:
    logging.error(f"Error parsing YAML configuration file {CONFIG_FILE_PATH}: {e}. Exiting.")
    exit(1)

# --- Database Connection ---
# Database path for DuckDB (can be in-memory or a file)
DUCKDB_DATABASE_PATH = "solana.duckdb" # Or use ":memory:" for an in-memory database
logging.info(f"Connecting to DuckDB at {DUCKDB_DATABASE_PATH}")
try:
    con = duckdb.connect(database=DUCKDB_DATABASE_PATH, read_only=False)
    logging.info("Successfully connected to DuckDB.")
except Exception as e:
    logging.error(f"Failed to connect to DuckDB: {e}. Exiting.")
    exit(1)

# Attach PostgreSQL database if specified in config
PG_ALIAS = 'pg'
if cfg.get('db_url'):
    con.execute("INSTALL postgres; LOAD postgres;")
    con.execute(f"ATTACH '{cfg['db_url']}' AS {PG_ALIAS} (TYPE POSTGRES)")
    logging.info(f"Successfully attached PostgreSQL database as '{PG_ALIAS}'.")
else:
    logging.warning("No 'db_url' found in crypto_pipeline/config.yaml or it's empty. Skipping PostgreSQL attach. Queries relying on PostgreSQL will fail.")

# --- Feature Engineering Query ---
# Constructing the SQL query to select data from the raw_swaps table (via PostgreSQL attach)
# and build initial features.
# The query selects relevant columns and creates a 'log_qty' feature.
# It filters for rows that haven't been processed yet (processed=false).
logging.info("Constructing feature engineering query.")
query = f"""
SELECT
  wallet_pk,
  block_time,
  mint_out,
  roi_24h,
  label,
  -- numerical features
  log10(qty_out + 1) AS log_qty, -- Log transform of quantity out (add 1 to avoid log(0))
  price_out_usd AS price
  -- More features can be added here as needed
  -- e.g., time-based features, token-specific features, wallet interaction features
FROM {PG_ALIAS}.raw_swaps -- Referencing the PostgreSQL table through its alias
WHERE processed = false -- Only select rows that have not been processed
"""
logging.info(f"Executing feature engineering query: \n{query}")

try:
    df = con.execute(query).df()
    logging.info(f"Successfully executed query. DataFrame shape: {df.shape}")
    if df.empty:
        logging.warning("Query returned an empty DataFrame. No new data to process or issue with the query/data source.")
except Exception as e:
    logging.error(f"Error executing feature engineering query: {e}. Exiting.")
    # Potentially close connection before exiting
    con.close()
    exit(1)

# --- Feature Engineering: Rolling Z-score Example ---
# This section calculates a rolling z-score for the 'log_qty' feature.
# A rolling z-score normalizes a data point relative to its rolling mean and standard deviation.
# This can help in identifying outliers or standardizing the feature for model consumption.
if not df.empty and 'log_qty' in df.columns:
    ROLLING_WINDOW_SIZE = 10000 # Window size for rolling calculations
    MIN_PERIODS_FOR_ROLLING = 1 # Minimum number of observations in window required to have a value
    logging.info(f"Calculating rolling z-score for 'log_qty' with window size {ROLLING_WINDOW_SIZE}.")

    # Calculate rolling mean and standard deviation
    rolling_mean = df['log_qty'].rolling(window=ROLLING_WINDOW_SIZE, min_periods=MIN_PERIODS_FOR_ROLLING).mean()
    rolling_std = df['log_qty'].rolling(window=ROLLING_WINDOW_SIZE, min_periods=MIN_PERIODS_FOR_ROLLING).std()

    # Calculate z-score: (value - mean) / std
    # Replace NaN or infinite values that might arise (e.g., std is 0) with 0 or handle appropriately
    df['log_qty_z'] = (df['log_qty'] - rolling_mean) / rolling_std
    df['log_qty_z'].replace([np.inf, -np.inf], np.nan, inplace=True) # Replace infinities with NaN
    df['log_qty_z'].fillna(0, inplace=True) # Fill NaN z-scores (e.g., due to 0 std or insufficient data) with 0

    logging.info("Successfully calculated and added 'log_qty_z' feature.")
    logging.info(f"DataFrame shape after adding z-score: {df.shape}")
    # logging.info(f"'log_qty_z' column description:\n{df['log_qty_z'].describe()}")
else:
    if df.empty:
        logging.warning("Skipping rolling z-score calculation as DataFrame is empty.")
    else:
        logging.warning("Skipping rolling z-score calculation as 'log_qty' column is not present in the DataFrame.")

# --- Saving Features to Parquet ---
# The processed DataFrame containing features is saved to a Parquet file.
# Parquet is an efficient columnar storage format.
OUTPUT_PARQUET_PATH = "features/latest.parquet"
if not df.empty:
    logging.info(f"Saving DataFrame to Parquet file: {OUTPUT_PARQUET_PATH}")
    try:
        # Ensure the directory exists (though 'features/' should already be there based on structure)
        # import os
        # os.makedirs(os.path.dirname(OUTPUT_PARQUET_PATH), exist_ok=True)
        df.to_parquet(OUTPUT_PARQUET_PATH, index=False) # index=False to not write pandas index
        logging.info(f"Successfully saved features to {OUTPUT_PARQUET_PATH}.")
    except Exception as e:
        logging.error(f"Error saving DataFrame to Parquet: {e}")
else:
    logging.warning(f"DataFrame is empty. Skipping save to {OUTPUT_PARQUET_PATH}.")

# --- Updating Processed Flag in Database ---
# After successfully processing and saving the features, update the 'processed' flag
# in the source PostgreSQL table for the rows that were handled.
# This prevents reprocessing the same data in future runs.
if not df.empty: # Only update if there was data processed
    logging.info(f"Updating 'processed' flag in {PG_ALIAS}.raw_swaps for processed rows.")
    try:
        # This assumes that the original query correctly fetched all `processed=false` rows
        # that are now in the DataFrame df.
        # A more robust way might be to use the IDs from df if they were selected.
        update_query = f"UPDATE {PG_ALIAS}.raw_swaps SET processed = true WHERE processed = false"
        con.execute(update_query)
        logging.info(f"Successfully updated 'processed' flag in {PG_ALIAS}.raw_swaps.")
    except Exception as e:
        logging.error(f"Error updating 'processed' flag in database: {e}")
else:
    logging.info("No data was processed, so skipping update of 'processed' flag in database.")

# --- Closing Connection and Script End ---
logging.info("Closing DuckDB connection.")
con.close()
logging.info("features/build_features.py script finished.") 