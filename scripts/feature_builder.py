#!/usr/bin/env python3
"""
Feature Builder Script for Crypto Swap Trade Outcome Classification

This script extracts data from the PostgreSQL database and engineers features
for the ML pipeline. It reads from raw_swaps, matched_trades, price_history,
and token_context tables to create a comprehensive feature set.

The output is a CSV file with engineered features and labels ready for training.
"""

import os
import sys
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Data processing imports
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
import joblib

# Database imports
import psycopg2
from psycopg2.extras import RealDictCursor
from sqlalchemy import create_engine

# Configuration imports
from dotenv import load_dotenv
import yaml

# Progress bar
from tqdm import tqdm

# Type hints
from typing import Dict, List, Optional, Tuple, Any

# Configure logging with color support
try:
    import colorlog
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'red,bg_white',
        }
    ))
    logger = colorlog.getLogger(__name__)
    logger.addHandler(handler)
except ImportError:
    # Fallback to standard logging if colorlog not available
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Main class for building features from the crypto trading database.
    
    This class handles:
    1. Database connections and queries
    2. Feature engineering from multiple tables
    3. Data preprocessing and scaling
    4. Output to CSV for model training
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the feature builder with configuration.
        
        Args:
            config_path: Path to the YAML configuration file
        """
        logger.info("Initializing Feature Builder...")
        
        # Load environment variables
        load_dotenv()
        logger.info("Loaded environment variables from .env file")
        
        # Load configuration
        self.config = self._load_config(config_path)
        logger.info(f"Loaded configuration from {config_path}")
        
        # Set logging level from config
        log_level = getattr(logging, self.config['logging']['level'])
        logger.setLevel(log_level)
        
        # Initialize database connection
        self.conn = None
        self.engine = None
        self._init_database()
        
        # Initialize scaler based on config
        self.scaler = None
        self._init_scaler()
        
        # Feature lists
        self.numeric_features = []
        self.categorical_features = []
        
        logger.info("Feature Builder initialization complete")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to config file
            
        Returns:
            Dictionary with configuration settings
        """
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.debug(f"Successfully loaded config from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config file: {e}")
            raise
    
    def _init_database(self):
        """Initialize database connections using environment variables."""
        try:
            # Database configuration - support both DB_URL and individual variables
            db_url = os.getenv('DB_URL')
            
            if db_url:
                # Use DB_URL if provided
                logger.info("Using DB_URL for database connection")
                
                # Parse the URL to extract components for logging
                import re
                match = re.match(r'postgresql://([^:]+):([^@]+)@([^:]+):(\d+)/(.+)', db_url)
                if match:
                    db_user, _, db_host, db_port, db_name = match.groups()
                    logger.info(f"Connecting to PostgreSQL database {db_name} at {db_host}:{db_port}")
                
                # Connect using the URL directly
                self.conn = psycopg2.connect(db_url, cursor_factory=psycopg2.extras.RealDictCursor)
                
                # Create SQLAlchemy engine using the same URL
                self.engine = create_engine(db_url)
            else:
                # Fall back to individual variables
                db_host = os.getenv('DB_HOST', 'localhost')
                db_port = os.getenv('DB_PORT', '5432')  
                db_name = os.getenv('DB_NAME', 'crypto_trades')
                db_user = os.getenv('DB_USER', 'postgres')
                db_pass = os.getenv('DB_PASSWORD', '')
                
                # Log connection details (without password)
                logger.info(f"Connecting to PostgreSQL database {db_name} at {db_host}:{db_port}")
                
                # Create connection string
                conn_string = f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
                
                self.conn = psycopg2.connect(
                    host=db_host,
                    port=db_port,
                    database=db_name,
                    user=db_user,
                    password=db_pass,
                    cursor_factory=psycopg2.extras.RealDictCursor
                )
                
                # Create SQLAlchemy engine for pandas operations
                self.engine = create_engine(conn_string)
            
            logger.info("Successfully connected to database")
            
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise
    
    def _init_scaler(self):
        """Initialize the feature scaler based on configuration."""
        scaler_type = self.config['features']['scaling']['scaler_type']
        
        if scaler_type == 'robust':
            self.scaler = RobustScaler()
            logger.info("Using RobustScaler for feature scaling")
        elif scaler_type == 'standard':
            self.scaler = StandardScaler()
            logger.info("Using StandardScaler for feature scaling")
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
            logger.info("Using MinMaxScaler for feature scaling")
        else:
            logger.warning(f"Unknown scaler type: {scaler_type}, defaulting to RobustScaler")
            self.scaler = RobustScaler()
    
    def __del__(self):
        """Clean up database connections on deletion."""
        if self.conn:
            self.conn.close()
            logger.debug("Closed database connection")
        if self.engine:
            self.engine.dispose()
            logger.debug("Disposed SQLAlchemy engine")
    
    # ... Additional methods will be added in the next edit ...
    
    def run(self):
        """
        Main execution method that orchestrates the feature building process.
        """
        logger.info("="*60)
        logger.info("Starting Feature Building Pipeline")
        logger.info("="*60)
        
        try:
            # Step 1: Load matched trades
            logger.info("\nStep 1: Loading matched trades from database...")
            matched_trades = self.load_matched_trades()
            logger.info(f"Loaded {len(matched_trades)} matched trades")
            
            # Step 1.5: Generate augmented trades if configured
            if self.config['database']['query_params'].get('include_augmented', False):
                logger.info("\nStep 1.5: Generating augmented trades...")
                augmented_trades = self.generate_augmented_trades()
                
                if len(augmented_trades) > 0:
                    # Add is_augmented flag to real trades
                    matched_trades['is_augmented'] = False
                    
                    # Combine real and augmented trades
                    original_count = len(matched_trades)
                    matched_trades = pd.concat([matched_trades, augmented_trades], ignore_index=True)
                    
                    logger.info(f"Combined dataset: {len(matched_trades)} total trades "
                               f"({original_count} real + {len(augmented_trades)} augmented)")
                    
                    # Log combined class distribution
                    combined_counts = matched_trades['label_3cls'].value_counts()
                    logger.info("Combined class distribution:")
                    class_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
                    for label, count in combined_counts.items():
                        percentage = (count / len(matched_trades)) * 100
                        logger.info(f"  {class_names.get(label, label)}: {count} ({percentage:.1f}%)")
                else:
                    logger.warning("No augmented trades generated, continuing with real trades only")
            
            # Step 2: Load price history
            logger.info("\nStep 2: Loading price history data...")
            price_history = self.load_price_history()
            logger.info(f"Loaded price history for {price_history['token_address'].nunique()} tokens")
            
            # Step 3: Load token context
            logger.info("\nStep 3: Loading token context data...")
            token_context = self.load_token_context()
            logger.info(f"Loaded context for {len(token_context)} tokens")
            
            # Step 4: Load wallet history
            logger.info("\nStep 4: Computing wallet history features...")
            wallet_features = self.compute_wallet_features(matched_trades)
            logger.info(f"Computed features for {len(wallet_features)} wallets")
            
            # Step 5: Engineer features
            logger.info("\nStep 5: Engineering features...")
            features_df = self.engineer_features(
                matched_trades, price_history, token_context, wallet_features
            )
            logger.info(f"Created {len(features_df.columns)} features for {len(features_df)} trades")
            
            # Step 6: Apply scaling and save
            logger.info("\nStep 6: Scaling features and saving...")
            self.scale_and_save(features_df)
            
            logger.info("\n" + "="*60)
            logger.info("Feature Building Pipeline Complete!")
            logger.info("="*60)
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            raise

    def load_matched_trades(self) -> pd.DataFrame:
        """
        Load matched trades from the database.
        
        Returns:
            DataFrame with matched trades including labels
        """
        # Get table name and query parameters from config
        table_name = self.config['database']['tables']['matched_trades']
        query_params = self.config['database']['query_params']
        
        # Use data_collection schema as seen in getData.py
        schema_table = f"data_collection.{table_name}"
        
        # Build query with correct column names from data_collection schema
        query = f"""
        SELECT 
            id,
            buy_swap_id,
            sell_swap_id,
            wallet_pk as wallet_address,
            token_mint,
            buy_time as entry_timestamp,
            sell_time as exit_timestamp,
            buy_price_sol as entry_price,
            sell_price_sol as exit_price,
            roi_pct as roi_percentage,
            label_3cls,
            hold_duration_hours,
            created_at
        FROM {schema_table} 
        WHERE 1=1
        """
        params = []
        
        # Add date filters if specified
        if query_params.get('start_date'):
            query += " AND buy_time >= %s"
            params.append(query_params['start_date'])
            logger.debug(f"Filtering trades from {query_params['start_date']}")
        
        if query_params.get('end_date'):
            query += " AND buy_time <= %s"
            params.append(query_params['end_date'])
            logger.debug(f"Filtering trades until {query_params['end_date']}")
        
        # Note: data_collection schema doesn't have is_simulated field
        # Skip the simulated filter for now
        
        # Add limit if specified
        if query_params.get('limit'):
            query += f" LIMIT {query_params['limit']}"
            logger.debug(f"Limiting to {query_params['limit']} trades")
        
        # Order by timestamp for chronological split
        query += " ORDER BY buy_time"
        
        logger.debug(f"Executing query: {query}")
        
        # Execute query and load into DataFrame
        try:
            df = pd.read_sql(query, self.engine, params=params if params else None)
            
            # ROI is already in percentage form (roi_pct)
            if 'roi_percentage' in df.columns:
                # Convert to percentage if needed (roi_pct might be 0.1 for 10%)
                df['roi_percentage'] = df['roi_percentage'] * 100
                logger.debug("Converted ROI to percentage form")
            
            # Labels are already present in the data_collection schema
            if 'label_3cls' not in df.columns:
                # Generate labels based on ROI thresholds if missing
                roi_thresholds = self.config['features']['roi_thresholds']
                df['label_3cls'] = self._generate_labels(df['roi_percentage'], roi_thresholds)
            else:
                # Ensure labels are in correct format (0, 1, 2)
                # data_collection uses -1, 0, 1 so we need to map them
                label_mapping = {-1: 0, 0: 1, 1: 2}  # negative, neutral, positive
                df['label_3cls'] = df['label_3cls'].map(label_mapping).fillna(1)  # Default to neutral
                logger.debug("Mapped labels from (-1,0,1) to (0,1,2)")
            
            # Log class distribution
            class_counts = df['label_3cls'].value_counts()
            logger.info("Class distribution:")
            class_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
            for label, count in class_counts.items():
                percentage = (count / len(df)) * 100
                logger.info(f"  {class_names.get(label, label)}: {count} ({percentage:.1f}%)")
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to load matched trades: {e}")
            raise
    
    def _generate_labels(self, roi_series: pd.Series, thresholds: Dict) -> pd.Series:
        """
        Generate 3-class labels based on ROI thresholds.
        
        Args:
            roi_series: Series of ROI percentages
            thresholds: Dictionary with positive and negative thresholds
            
        Returns:
            Series with labels (0=negative, 1=neutral, 2=positive)
        """
        labels = pd.Series(1, index=roi_series.index)  # Default to neutral
        
        # Apply thresholds
        labels[roi_series < thresholds['negative_threshold']] = 0  # Negative
        labels[roi_series > thresholds['positive_threshold']] = 2   # Positive
        
        logger.debug(f"Generated labels with thresholds: negative < {thresholds['negative_threshold']}%, "
                    f"positive > {thresholds['positive_threshold']}%")
        
        return labels
    
    def load_price_history(self) -> pd.DataFrame:
        """
        Load price history data for all relevant tokens.
        
        Returns:
            DataFrame with historical price data
        """
        table_name = self.config['database']['tables']['price_history']
        
        # Use data_collection schema
        schema_table = f"data_collection.{table_name}"
        
        # Query to get price history with correct column names
        query = f"""
        SELECT 
            mint as token_address,
            recorded_at as timestamp,
            price_sol as price,
            NULL as volume_24h,
            NULL as price_change_24h,
            NULL as market_cap
        FROM {schema_table}
        ORDER BY mint, recorded_at
        """
        
        logger.debug("Loading price history data...")
        
        try:
            df = pd.read_sql(query, self.engine)
            
            # Convert timestamp to datetime if needed
            if df['timestamp'].dtype == 'object':
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Log some statistics
            logger.debug(f"Loaded {len(df)} price records")
            if len(df) > 0:
                logger.debug(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to load price history: {e}")
            raise
    
    def load_token_context(self) -> pd.DataFrame:
        """
        Load token context/metadata.
        
        Returns:
            DataFrame with token metadata
        """
        table_name = self.config['database']['tables']['token_context']
        
        # Use data_collection schema
        schema_table = f"data_collection.{table_name}"
        
        # Query with correct column names from data_collection schema
        query = f"""
        SELECT 
            mint as token_address,
            mint as symbol,  -- Use mint as placeholder for symbol
            mint as name,    -- Use mint as placeholder for name
            9 as decimals,   -- Default Solana token decimals
            NULL as total_supply,
            'SPL' as token_type,
            first_seen_slot,
            fetched_at as creation_date,
            liquidity_24h,
            volume_24h,
            fdv,
            TRUE as is_verified
        FROM {schema_table}
        """
        
        logger.debug("Loading token context data...")
        
        try:
            df = pd.read_sql(query, self.engine)
            
            # Convert creation_date to datetime if present
            if 'creation_date' in df.columns:
                df['creation_date'] = pd.to_datetime(df['creation_date'], errors='coerce')
            
            logger.debug(f"Loaded context for {len(df)} tokens")
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to load token context: {e}")
            raise
    
    def compute_wallet_features(self, matched_trades: pd.DataFrame) -> pd.DataFrame:
        """
        Compute historical features for each wallet.
        
        Args:
            matched_trades: DataFrame of matched trades
            
        Returns:
            DataFrame with wallet-level features
        """
        wallet_config = self.config['features']['wallet_features']
        history_days = wallet_config['history_days']
        min_trades = wallet_config['min_trades']
        
        logger.debug(f"Computing wallet features with {history_days} days history")
        
        # Group trades by wallet
        wallet_stats = []
        
        # Get unique wallets
        wallets = matched_trades['wallet_address'].unique()
        
        logger.debug(f"Processing {len(wallets)} unique wallets...")
        
        for wallet in tqdm(wallets, desc="Computing wallet features"):
            # Get all trades for this wallet
            wallet_trades = matched_trades[matched_trades['wallet_address'] == wallet].copy()
            
            # Sort by timestamp
            wallet_trades = wallet_trades.sort_values('entry_timestamp')
            
            # Compute features for each trade
            for idx, trade in wallet_trades.iterrows():
                # Get historical trades (before current trade)
                cutoff_date = trade['entry_timestamp'] - timedelta(days=history_days)
                historical = wallet_trades[
                    (wallet_trades['entry_timestamp'] < trade['entry_timestamp']) &
                    (wallet_trades['entry_timestamp'] >= cutoff_date)
                ]
                
                # Compute wallet statistics
                stats = {
                    'trade_id': trade.get('id', idx),
                    'wallet_address': wallet,
                    'wallet_trade_count': len(historical),
                    'wallet_win_rate': 0.0,
                    'wallet_avg_roi': 0.0,
                    'wallet_total_volume': 0.0,
                    'wallet_days_active': 0
                }
                
                if len(historical) >= min_trades:
                    # Calculate win rate (positive trades)
                    stats['wallet_win_rate'] = (historical['label_3cls'] == 2).mean()
                    
                    # Calculate average ROI
                    stats['wallet_avg_roi'] = historical['roi_percentage'].mean()
                    
                    # Calculate total volume - using price data if trade_amount not available
                    if 'trade_amount' in historical.columns:
                        stats['wallet_total_volume'] = historical['trade_amount'].sum()
                    elif 'entry_price' in historical.columns:
                        # Estimate volume from price data
                        stats['wallet_total_volume'] = historical['entry_price'].sum()
                    
                    # Calculate days active
                    if len(historical) > 0:
                        days_range = (historical['entry_timestamp'].max() - 
                                    historical['entry_timestamp'].min()).days
                        stats['wallet_days_active'] = days_range
                
                wallet_stats.append(stats)
        
        # Convert to DataFrame
        wallet_features_df = pd.DataFrame(wallet_stats)
        
        # Log summary statistics
        logger.debug(f"Computed features for {len(wallet_features_df)} trades")
        logger.debug(f"Average trades per wallet: {wallet_features_df['wallet_trade_count'].mean():.1f}")
        logger.debug(f"Wallets with sufficient history: "
                    f"{(wallet_features_df['wallet_trade_count'] >= min_trades).sum()}")
        
        return wallet_features_df

    def engineer_features(self, matched_trades: pd.DataFrame, price_history: pd.DataFrame,
                         token_context: pd.DataFrame, wallet_features: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features by combining all data sources.
        
        UPDATED: Now focuses on ENTRY-TIME features only, so the model learns
        to predict outcomes based on the state at the time of buying.
        
        Args:
            matched_trades: DataFrame with matched trades
            price_history: DataFrame with price history
            token_context: DataFrame with token metadata
            wallet_features: DataFrame with wallet statistics
            
        Returns:
            DataFrame with engineered features (entry-time only)
        """
        logger.info("Engineering features from all data sources...")
        logger.info("NOTE: Using ENTRY-TIME features only for buy signal prediction")
        
        # Start with matched trades as base
        features_df = matched_trades.copy()
        
        # Ensure we have token_address column for consistency
        if 'token_mint' in features_df.columns and 'token_address' not in features_df.columns:
            features_df['token_address'] = features_df['token_mint']
            logger.debug("Mapped token_mint to token_address")
        
        # Get price windows from config
        price_windows = self.config['features']['price_windows']
        
        # Process each trade to add ENTRY-TIME price features
        price_features_list = []
        
        for idx, trade in tqdm(features_df.iterrows(), total=len(features_df), 
                               desc="Computing entry-time price features"):
            try:
                # Get token and ENTRY timestamp (buy time)
                token = trade.get('token_address', trade.get('token_mint'))
                entry_time = trade['entry_timestamp']  # Use entry time, not exit time
                
                if pd.isna(token) or pd.isna(entry_time):
                    logger.warning(f"Missing token or entry timestamp for trade {idx}")
                    price_features = {f'price_change_{w}h': np.nan for w in price_windows}
                    price_features.update({f'volume_change_{w}h': np.nan for w in price_windows})
                    price_features.update({f'volatility_{w}h': np.nan for w in price_windows})
                    price_features['current_price'] = np.nan
                    price_features['current_volume_24h'] = np.nan
                    price_features['current_market_cap'] = np.nan
                    price_features['trade_id'] = trade.get('id', idx)
                    price_features_list.append(price_features)
                    continue
                
                # Get price history for this token UP TO ENTRY TIME
                token_prices = price_history[
                    (price_history['token_address'] == token) & 
                    (price_history['timestamp'] <= entry_time)  # Only use data available at entry
                ].copy()
                
                if len(token_prices) == 0:
                    logger.warning(f"No price history found for token {token} before entry")
                    price_features = {f'price_change_{w}h': np.nan for w in price_windows}
                    price_features.update({f'volume_change_{w}h': np.nan for w in price_windows})
                    price_features.update({f'volatility_{w}h': np.nan for w in price_windows})
                    price_features['current_price'] = trade.get('entry_price', np.nan)
                    price_features['current_volume_24h'] = np.nan
                    price_features['current_market_cap'] = np.nan
                else:
                    price_features = {}
                    
                    # Calculate features for each time window BEFORE ENTRY
                    for window_hours in price_windows:
                        window_start = entry_time - timedelta(hours=window_hours)
                        
                        # Get prices in window before entry
                        window_prices = token_prices[
                            (token_prices['timestamp'] >= window_start) & 
                            (token_prices['timestamp'] <= entry_time)
                        ]
                        
                        if len(window_prices) >= 2:
                            # Price change percentage
                            start_price = window_prices.iloc[0]['price']
                            end_price = window_prices.iloc[-1]['price']
                            if start_price > 0:
                                price_change = ((end_price - start_price) / start_price) * 100
                                price_features[f'price_change_{window_hours}h'] = price_change
                            else:
                                price_features[f'price_change_{window_hours}h'] = np.nan
                            
                            # Volume change
                            if 'volume_24h' in window_prices.columns:
                                start_vol = window_prices.iloc[0]['volume_24h']
                                end_vol = window_prices.iloc[-1]['volume_24h']
                                if start_vol and start_vol > 0:
                                    vol_change = ((end_vol - start_vol) / start_vol) * 100
                                    price_features[f'volume_change_{window_hours}h'] = vol_change
                                else:
                                    price_features[f'volume_change_{window_hours}h'] = 0
                            else:
                                price_features[f'volume_change_{window_hours}h'] = np.nan
                            
                            # Price volatility (standard deviation)
                            price_features[f'volatility_{window_hours}h'] = window_prices['price'].std()
                        else:
                            # Not enough data for this window
                            price_features[f'price_change_{window_hours}h'] = np.nan
                            price_features[f'volume_change_{window_hours}h'] = np.nan
                            price_features[f'volatility_{window_hours}h'] = np.nan
                        
                        # Add price and volume AT ENTRY TIME
                        latest_prices = token_prices[token_prices['timestamp'] <= entry_time]
                        if len(latest_prices) > 0:
                            latest_price = latest_prices.iloc[-1]
                            price_features['current_price'] = latest_price['price']
                            price_features['current_volume_24h'] = latest_price.get('volume_24h', np.nan)
                            price_features['current_market_cap'] = latest_price.get('market_cap', np.nan)
                        else:
                            # Use entry price from trade
                            price_features['current_price'] = trade.get('entry_price', np.nan)
                            price_features['current_volume_24h'] = np.nan
                            price_features['current_market_cap'] = np.nan
                    
                    price_features['trade_id'] = trade.get('id', idx)
                    price_features_list.append(price_features)
                
            except Exception as e:
                logger.error(f"Error processing trade {idx}: {e}")
                # Add default features for this trade
                price_features = {f'price_change_{w}h': np.nan for w in price_windows}
                price_features.update({f'volume_change_{w}h': np.nan for w in price_windows})
                price_features.update({f'volatility_{w}h': np.nan for w in price_windows})
                price_features['current_price'] = trade.get('entry_price', np.nan)
                price_features['current_volume_24h'] = np.nan
                price_features['current_market_cap'] = np.nan
                price_features['trade_id'] = trade.get('id', idx)
                price_features_list.append(price_features)
        
        # Convert price features to DataFrame and merge
        price_features_df = pd.DataFrame(price_features_list)
        
        # Ensure trade_id column exists in features_df
        if 'id' in features_df.columns and 'trade_id' not in features_df.columns:
            features_df['trade_id'] = features_df['id']
        elif 'trade_id' not in features_df.columns:
            features_df['trade_id'] = range(len(features_df))
            
        # Merge price features
        features_df = features_df.merge(price_features_df, on='trade_id', how='left')
        
        # Add token context features
        logger.debug("Adding token context features...")
        if 'token_address' in features_df.columns and len(token_context) > 0:
            features_df = features_df.merge(
                token_context,
                left_on='token_address',
                right_on='token_address',
                how='left',
                suffixes=('', '_token')
            )
        
        # Add wallet features (historical up to entry time)
        logger.debug("Adding wallet features...")
        if 'trade_id' in wallet_features.columns:
            features_df = features_df.merge(
                wallet_features,
                on='trade_id',
                how='left',
                suffixes=('', '_wallet')
            )
        
        # Engineer additional features
        logger.debug("Computing additional engineered features...")
        
        # Token age at ENTRY time (not exit time)
        if 'creation_date' in features_df.columns and 'entry_timestamp' in features_df.columns:
            features_df['token_age_days'] = (
                features_df['entry_timestamp'] - features_df['creation_date']
            ).dt.days
        
        # Trade size relative to volume
        if 'current_volume_24h' in features_df.columns:
            # Use a default ratio since we don't have trade_amount at entry
            features_df['trade_size_ratio'] = 0.01  # Default 1% of volume
        
        # Price momentum indicators
        if 'price_change_1h' in features_df.columns and 'price_change_6h' in features_df.columns:
            # Short-term momentum vs longer-term
            features_df['momentum_1h_vs_6h'] = (
                features_df['price_change_1h'] - features_df['price_change_6h']
            )
        
        if 'price_change_6h' in features_df.columns and 'price_change_24h' in features_df.columns:
            features_df['momentum_6h_vs_24h'] = (
                features_df['price_change_6h'] - features_df['price_change_24h']
            )
        
        # Volatility ratios
        if 'volatility_1h' in features_df.columns and 'volatility_24h' in features_df.columns:
            features_df['volatility_ratio_1h_24h'] = (
                features_df['volatility_1h'] / (features_df['volatility_24h'] + 1e-8)
            )
        
        # Is simulated flag (binary feature) - always False for data_collection schema
        features_df['is_simulated'] = 0
        
        # Is augmented flag (binary feature) - from augmented trades generation
        if 'is_augmented' not in features_df.columns:
            features_df['is_augmented'] = 0
        else:
            features_df['is_augmented'] = features_df['is_augmented'].astype(int)
        
        # Add liquidity and volume features from token context if available
        if 'liquidity_24h' in features_df.columns:
            # Log transform large values
            features_df['liquidity_24h_log'] = np.log1p(features_df['liquidity_24h'].fillna(0))
        
        if 'volume_24h' in features_df.columns:
            features_df['volume_24h_log'] = np.log1p(features_df['volume_24h'].fillna(0))
        
        if 'fdv' in features_df.columns:
            features_df['fdv_log'] = np.log1p(features_df['fdv'].fillna(0))
        
        # Add price delta and hold duration for logging (will be excluded from features)
        features_df['price_delta_pct'] = (
            (features_df['exit_price'] - features_df['entry_price']) / features_df['entry_price'] * 100
        )
        
        # Select features for model (exclude identifiers, exit-related, and target-related)
        feature_columns = [col for col in features_df.columns if not any(
            exclude in col.lower() for exclude in [
                'id', 'address', 'timestamp', 'hash', 'signature',
                'exit_price', 'exit_timestamp', 'label', 'created_at',
                'fetched_at', 'buy_time', 'sell_time', 'token_mint',
                'wallet_address', 'entry_timestamp', 'entry_price',  # Exclude entry price/time too
                'roi_percentage', 'price_delta_pct', 'hold_duration_hours'  # Exclude outcome-related
            ]
        )]
        
        # Keep label column for training
        if 'label_3cls' in features_df.columns:
            feature_columns.append('label_3cls')
        
        # Keep trade_id for reference
        if 'trade_id' in features_df.columns:
            feature_columns.append('trade_id')
        
        # Log what we're predicting
        logger.info("\nTraining target statistics:")
        if 'price_delta_pct' in features_df.columns:
            logger.info(f"  Average price change: {features_df['price_delta_pct'].mean():.2f}%")
            logger.info(f"  Price change range: [{features_df['price_delta_pct'].min():.2f}%, "
                       f"{features_df['price_delta_pct'].max():.2f}%]")
        if 'hold_duration_hours' in features_df.columns:
            logger.info(f"  Average hold duration: {features_df['hold_duration_hours'].mean():.1f} hours")
        
        # Filter to selected columns
        features_df = features_df[feature_columns]
        
        # Convert boolean columns to int
        bool_columns = features_df.select_dtypes(include=['bool']).columns
        for col in bool_columns:
            features_df[col] = features_df[col].astype(int)
        logger.debug(f"Converted {len(bool_columns)} boolean columns to int")
        
        # Identify numeric and categorical features
        self.numeric_features = features_df.select_dtypes(
            include=['int64', 'float64']
        ).columns.tolist()
        
        # Remove label and id from numeric features
        self.numeric_features = [f for f in self.numeric_features 
                                if f not in ['label_3cls', 'trade_id', 'id']]
        
        self.categorical_features = features_df.select_dtypes(
            include=['object', 'category']
        ).columns.tolist()
        
        # Also remove any ID-like columns from categorical features
        self.categorical_features = [f for f in self.categorical_features 
                                    if not any(id_str in f.lower() for id_str in ['id', 'address', 'mint'])]
        
        logger.info(f"Created {len(self.numeric_features)} numeric features")
        logger.info(f"Created {len(self.categorical_features)} categorical features")
        logger.info("All features are ENTRY-TIME only - suitable for buy signal prediction")
        
        # One-hot encode categorical features
        if self.categorical_features:
            logger.debug("One-hot encoding categorical features...")
            features_df = pd.get_dummies(
                features_df, 
                columns=self.categorical_features,
                drop_first=True
            )
        
        return features_df
    
    def scale_and_save(self, features_df: pd.DataFrame):
        """
        Apply scaling to features and save the dataset.
        
        Args:
            features_df: DataFrame with all features
        """
        # Separate features and labels
        label_col = 'label_3cls'
        id_col = 'trade_id'
        
        # Get feature columns (exclude label and id)
        feature_cols = [col for col in features_df.columns 
                       if col not in [label_col, id_col, 'id', 'buy_swap_id', 'sell_swap_id']]
        
        # Apply outlier capping before any other transformations
        outlier_caps = self.config['features']['scaling'].get('outlier_caps', {})
        if outlier_caps:
            logger.info("Applying outlier capping to extreme values...")
            for feature, (min_val, max_val) in outlier_caps.items():
                if feature in features_df.columns:
                    original_min = features_df[feature].min()
                    original_max = features_df[feature].max()
                    
                    # Cap the values
                    features_df[feature] = features_df[feature].clip(lower=min_val, upper=max_val)
                    
                    # Log if any values were capped
                    num_capped_low = (features_df[feature] == min_val).sum()
                    num_capped_high = (features_df[feature] == max_val).sum()
                    
                    if num_capped_low > 0 or num_capped_high > 0:
                        logger.debug(f"Capped {feature}: {num_capped_low} values at min={min_val}, "
                                   f"{num_capped_high} values at max={max_val}")
                        logger.debug(f"  Original range: [{original_min:.2f}, {original_max:.2f}]")
        
        # Apply log transform to specified features
        log_features = self.config['features']['scaling'].get('log_transform_features', [])
        for feature in log_features:
            if feature in features_df.columns:
                logger.debug(f"Applying log transform to {feature}")
                # Handle negative values with sign preservation
                features_df[feature] = np.sign(features_df[feature]) * \
                                      np.log1p(np.abs(features_df[feature]))
        
        # Fill missing values
        logger.debug("Handling missing values...")
        numeric_cols = features_df[feature_cols].select_dtypes(
            include=['int64', 'float64']
        ).columns
        
        # Fill numeric missing values with median
        for col in numeric_cols:
            if features_df[col].isna().any():
                median_val = features_df[col].median()
                features_df[col].fillna(median_val, inplace=True)
                logger.debug(f"Filled {col} missing values with median: {median_val}")
        
        # Apply scaling to numeric features
        logger.info("Applying feature scaling...")
        
        # Fit scaler on training data only (for chronological split)
        if self.config['features']['output']['split_method'] == 'chronological':
            # Use first 80% for fitting scaler
            train_size = int(len(features_df) * 0.8)
            train_data = features_df.iloc[:train_size]
            
            # Fit scaler on training portion
            self.scaler.fit(train_data[numeric_cols])
            logger.debug(f"Fitted scaler on first {train_size} samples")
        else:
            # Fit on all data for random split
            self.scaler.fit(features_df[numeric_cols])
            logger.debug("Fitted scaler on all data")
        
        # Transform all numeric features
        features_df[numeric_cols] = self.scaler.transform(features_df[numeric_cols])
        
        # Save scaler for inference
        scaler_path = self.config['features']['output']['scaler_file']
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"Saved scaler to {scaler_path}")
        
        # Save feature list for inference
        feature_list_path = scaler_path.replace('scaler.pkl', 'feature_list.pkl')
        joblib.dump(feature_cols, feature_list_path)
        logger.info(f"Saved feature list to {feature_list_path}")
        
        # Save the dataset
        output_path = self.config['features']['output']['features_file']
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Reorder columns: features, then label
        if label_col in features_df.columns:
            cols = feature_cols + [label_col]
            if id_col in features_df.columns:
                cols = [id_col] + cols
            features_df = features_df[cols]
        
        # Save to CSV
        features_df.to_csv(output_path, index=False)
        logger.info(f"Saved feature dataset to {output_path}")
        
        # Log dataset statistics
        logger.info("\nDataset Statistics:")
        logger.info(f"  Total samples: {len(features_df)}")
        logger.info(f"  Total features: {len(feature_cols)}")
        
        if label_col in features_df.columns:
            # Log class distribution
            class_dist = features_df[label_col].value_counts().sort_index()
            logger.info("\n  Class distribution:")
            for cls, count in class_dist.items():
                pct = (count / len(features_df)) * 100
                logger.info(f"    Class {cls}: {count} samples ({pct:.1f}%)")
        
        # Log feature statistics
        logger.info("\n  Feature ranges after scaling:")
        for col in numeric_cols[:5]:  # Show first 5 as examples
            logger.info(f"    {col}: [{features_df[col].min():.3f}, {features_df[col].max():.3f}]")

    def generate_augmented_trades(self) -> pd.DataFrame:
        """
        Generate augmented trades by matching unmatched buys/sells across wallets.
        
        Uses cross-wallet matching logic from progress_monitor.py:
        - Match trades within 5-minute windows
        - Different wallets only
        - Creates synthetic matched trades for training
        
        Returns:
            DataFrame with augmented matched trades
        """
        logger.info("Generating augmented trades from unmatched swaps...")
        
        try:
            # Query for unmatched buys
            unmatched_buys_query = """
            SELECT 
                id, 
                wallet_pk, 
                mint_out as token_mint,
                price_in_sol,
                block_time,
                tx_sig
            FROM data_collection.raw_swaps
            WHERE swap_type = 'buy' AND label_3cls IS NULL
            ORDER BY block_time
            """
            
            # Query for unmatched sells
            unmatched_sells_query = """
            SELECT 
                id,
                wallet_pk,
                mint_out as token_mint, 
                price_in_sol,
                block_time,
                tx_sig
            FROM data_collection.raw_swaps
            WHERE swap_type = 'sell' AND label_3cls IS NULL
            ORDER BY block_time
            """
            
            # Load unmatched trades
            unmatched_buys = pd.read_sql(unmatched_buys_query, self.engine)
            unmatched_sells = pd.read_sql(unmatched_sells_query, self.engine)
            
            logger.info(f"Found {len(unmatched_buys)} unmatched buys and {len(unmatched_sells)} unmatched sells")
            
            augmented_trades = []
            
            # Match buys to sells (5-minute window, different wallets)
            for _, buy in tqdm(unmatched_buys.iterrows(), total=len(unmatched_buys), 
                              desc="Matching buys to sells"):
                # Find sells for same token, different wallet, within 5 minutes after buy
                potential_sells = unmatched_sells[
                    (unmatched_sells['token_mint'] == buy['token_mint']) &
                    (unmatched_sells['wallet_pk'] != buy['wallet_pk']) &
                    (unmatched_sells['block_time'] > buy['block_time']) &
                    (unmatched_sells['block_time'] <= buy['block_time'] + timedelta(minutes=5))
                ]
                
                if len(potential_sells) > 0:
                    # Take the earliest sell
                    sell = potential_sells.iloc[0]
                    
                    # Calculate ROI and hold duration
                    roi_pct = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol']
                    
                    # Cap extreme ROI values at 300% (3.0) and -300% (-3.0)
                    if roi_pct > 3.0:
                        roi_pct = 3.0
                        logger.debug(f"Capped extreme positive ROI for augmented trade {buy['id']}_x_{sell['id']}")
                    elif roi_pct < -3.0:
                        roi_pct = -3.0
                        logger.debug(f"Capped extreme negative ROI for augmented trade {buy['id']}_x_{sell['id']}")
                    
                    hold_duration_hours = (sell['block_time'] - buy['block_time']).total_seconds() / 3600
                    
                    # Generate label based on ROI
                    if roi_pct < -0.01:
                        label = 0  # Negative
                    elif roi_pct > 0.01:
                        label = 2  # Positive
                    else:
                        label = 1  # Neutral
                    
                    augmented_trade = {
                        'id': f"aug_buy_{buy['id']}_sell_{sell['id']}",
                        'buy_swap_id': buy['id'],
                        'sell_swap_id': sell['id'],
                        'wallet_address': f"{buy['wallet_pk']}_x_{sell['wallet_pk'][:8]}",  # Combined wallet identifier
                        'token_mint': buy['token_mint'],
                        'entry_timestamp': buy['block_time'],
                        'exit_timestamp': sell['block_time'],
                        'entry_price': buy['price_in_sol'],
                        'exit_price': sell['price_in_sol'],
                        'roi_percentage': roi_pct * 100,  # Convert to percentage
                        'label_3cls': label,
                        'hold_duration_hours': hold_duration_hours,
                        'is_augmented': True  # Flag for augmented trades
                    }
                    
                    augmented_trades.append(augmented_trade)
            
            # Match sells to buys (5-minute window before, different wallets)
            for _, sell in tqdm(unmatched_sells.iterrows(), total=len(unmatched_sells),
                               desc="Matching sells to buys"):
                # Find buys for same token, different wallet, within 5 minutes before sell
                potential_buys = unmatched_buys[
                    (unmatched_buys['token_mint'] == sell['token_mint']) &
                    (unmatched_buys['wallet_pk'] != sell['wallet_pk']) &
                    (unmatched_buys['block_time'] < sell['block_time']) &
                    (unmatched_buys['block_time'] >= sell['block_time'] - timedelta(minutes=5))
                ]
                
                if len(potential_buys) > 0:
                    # Take the latest buy
                    buy = potential_buys.iloc[-1]
                    
                    # Check if we already created this pair
                    pair_id = f"aug_buy_{buy['id']}_sell_{sell['id']}"
                    if any(t['id'] == pair_id for t in augmented_trades):
                        continue
                    
                    # Calculate ROI and hold duration
                    roi_pct = (sell['price_in_sol'] - buy['price_in_sol']) / buy['price_in_sol']
                    
                    # Cap extreme ROI values at 300% (3.0) and -300% (-3.0)
                    if roi_pct > 3.0:
                        roi_pct = 3.0
                        logger.debug(f"Capped extreme positive ROI for augmented trade {buy['id']}_x_{sell['id']}")
                    elif roi_pct < -3.0:
                        roi_pct = -3.0
                        logger.debug(f"Capped extreme negative ROI for augmented trade {buy['id']}_x_{sell['id']}")
                    
                    hold_duration_hours = (sell['block_time'] - buy['block_time']).total_seconds() / 3600
                    
                    # Generate label based on ROI
                    if roi_pct < -0.01:
                        label = 0  # Negative
                    elif roi_pct > 0.01:
                        label = 2  # Positive
                    else:
                        label = 1  # Neutral
                    
                    augmented_trade = {
                        'id': pair_id,
                        'buy_swap_id': buy['id'],
                        'sell_swap_id': sell['id'],
                        'wallet_address': f"{buy['wallet_pk']}_x_{sell['wallet_pk'][:8]}",  # Combined wallet identifier
                        'token_mint': buy['token_mint'],
                        'entry_timestamp': buy['block_time'],
                        'exit_timestamp': sell['block_time'],
                        'entry_price': buy['price_in_sol'],
                        'exit_price': sell['price_in_sol'],
                        'roi_percentage': roi_pct * 100,  # Convert to percentage
                        'label_3cls': label,
                        'hold_duration_hours': hold_duration_hours,
                        'is_augmented': True  # Flag for augmented trades
                    }
                    
                    augmented_trades.append(augmented_trade)
            
            # Convert to DataFrame
            augmented_df = pd.DataFrame(augmented_trades)
            
            if len(augmented_df) > 0:
                # Log statistics
                logger.info(f"Generated {len(augmented_df)} augmented trades")
                
                # Log class distribution
                class_counts = augmented_df['label_3cls'].value_counts()
                logger.info("Augmented trades class distribution:")
                class_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
                for label, count in class_counts.items():
                    percentage = (count / len(augmented_df)) * 100
                    logger.info(f"  {class_names.get(label, label)}: {count} ({percentage:.1f}%)")
                
                # Log win rate
                win_rate = (augmented_df['label_3cls'] == 2).mean() * 100
                logger.info(f"Augmented trades win rate: {win_rate:.1f}%")
                
                # Log average ROI
                avg_roi = augmented_df['roi_percentage'].mean()
                logger.info(f"Augmented trades average ROI: {avg_roi:.2f}%")
            else:
                logger.warning("No augmented trades could be generated")
                
            return augmented_df
            
        except Exception as e:
            logger.error(f"Failed to generate augmented trades: {e}")
            # Return empty DataFrame on error
            return pd.DataFrame()


def main():
    """Main entry point for the feature builder script."""
    # Parse command line arguments if needed
    import argparse
    parser = argparse.ArgumentParser(description="Build features for crypto trade classification")
    parser.add_argument('--config', default='config.yaml', help='Path to configuration file')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    args = parser.parse_args()
    
    # Set verbose logging if requested
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Create and run feature builder
    try:
        builder = FeatureBuilder(config_path=args.config)
        builder.run()
    except Exception as e:
        logger.error(f"Feature builder failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main() 