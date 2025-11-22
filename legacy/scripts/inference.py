#!/usr/bin/env python3
"""
Inference Script for Crypto Swap Trade Outcome Classification

This script loads the trained model and makes predictions on new trades.
It can either:
1. Load new data from the database
2. Load data from a CSV file

The output includes predicted classes and probability scores.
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
import joblib

# PyTorch imports
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Database imports
import psycopg2
from sqlalchemy import create_engine

# Configuration imports
from dotenv import load_dotenv
import yaml

# Import model architecture from training script
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_model import CryptoTradeClassifier, TradingDataset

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
    # Fallback to standard logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)


class ModelInference:
    """
    Main class for running inference on new crypto trades.
    
    Handles:
    - Loading the trained model
    - Fetching new data (from DB or file)
    - Preprocessing features
    - Making predictions
    - Saving results
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the inference pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        logger.info("Initializing Model Inference...")
        
        # Load environment variables
        load_dotenv()
        logger.info("Loaded environment variables")
        
        # Load configuration
        self.config = self._load_config(config_path)
        logger.info(f"Loaded configuration from {config_path}")
        
        # Set logging level
        log_level = getattr(logging, self.config['logging']['level'])
        logger.setLevel(log_level)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model and scaler
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
        # Database connection
        self.engine = None
        
        logger.info("Model Inference initialization complete")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
    
    def load_model(self):
        """Load the trained model and preprocessing objects."""
        # Load model checkpoint
        model_path = self.config['inference']['model_path']
        logger.info(f"Loading model from {model_path}")
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            # Get model configuration from checkpoint
            model_config = checkpoint['config']['training']['model']
            
            # Determine input dimension from saved feature list
            feature_list_path = self.config['features']['output']['scaler_file'].replace(
                'scaler.pkl', 'feature_list.pkl'
            )
            self.feature_columns = joblib.load(feature_list_path)
            input_dim = len(self.feature_columns)
            
            logger.info(f"Model expects {input_dim} features")
            
            # Create model instance
            self.model = CryptoTradeClassifier(
                input_dim=input_dim,
                hidden_layers=model_config['hidden_layers'],
                dropout_rate=model_config['dropout_rate'],
                activation=model_config['activation'],
                use_residual=model_config.get('use_residual', False)
            ).to(self.device)
            
            # Load model weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            logger.info("Model loaded successfully")
            
            # Load scaler
            scaler_path = self.config['features']['output']['scaler_file']
            self.scaler = joblib.load(scaler_path)
            logger.info(f"Loaded feature scaler from {scaler_path}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def fetch_new_trades_from_db(self) -> pd.DataFrame:
        """
        Fetch recent trades from the database for prediction.
        
        Returns:
            DataFrame with raw trade data
        """
        # Support both DB_URL and individual variables
        db_url = os.getenv('DB_URL')
        
        if db_url:
            logger.info("Using DB_URL for database connection")
            conn_string = db_url
            
            # Parse for logging
            import re
            match = re.match(r'postgresql://([^:]+):([^@]+)@([^:]+):(\d+)/(.+)', db_url)
            if match:
                db_user, _, db_host, db_port, db_name = match.groups()
                logger.info(f"Connecting to database {db_name} at {db_host}:{db_port}")
        else:
            # Fall back to individual variables
            db_host = os.getenv('DB_HOST', 'localhost')
            db_port = os.getenv('DB_PORT', '5432')
            db_name = os.getenv('DB_NAME', 'crypto_trades')
            db_user = os.getenv('DB_USER', 'postgres')
            db_pass = os.getenv('DB_PASSWORD', '')
            
            logger.info(f"Connecting to database {db_name} at {db_host}:{db_port}")
            
            conn_string = f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
        
        self.engine = create_engine(conn_string)
        
        # Get recent trades based on configuration
        recent_hours = self.config['inference']['data_source']['recent_hours']
        cutoff_time = datetime.now() - timedelta(hours=recent_hours)
        
        logger.info(f"Fetching trades from the last {recent_hours} hours")
        
        # Query for recent matched trades without labels
        query = f"""
        SELECT 
            id,
            buy_swap_id,
            sell_swap_id,
            wallet_pk as wallet_address,
            token_mint as token_address,
            buy_time as entry_timestamp,
            sell_time as exit_timestamp,
            buy_price_sol as entry_price,
            sell_price_sol as exit_price,
            roi_pct as roi_percentage,
            label_3cls,
            hold_duration_hours,
            created_at
        FROM data_collection.{self.config['database']['tables']['matched_trades']}
        WHERE buy_time >= %s
        AND label_3cls IS NULL
        ORDER BY buy_time DESC
        """
        
        try:
            df = pd.read_sql(query, self.engine, params=(cutoff_time,))
            logger.info(f"Fetched {len(df)} new trades for prediction")
            return df
        except Exception as e:
            logger.error(f"Failed to fetch trades from database: {e}")
            raise
    
    def engineer_features_for_token(self, token_mint: str, current_features: Dict) -> pd.DataFrame:
        """
        Engineer features for a single token based on its current state.
        This is used for real-time buy signal prediction.
        
        Args:
            token_mint: Token mint address
            current_features: Dictionary containing current token state:
                - price_history: Dict with price_change_Xh, volume_change_Xh, volatility_Xh
                - current_price: Current token price
                - current_volume_24h: 24h volume
                - current_market_cap: Market cap
                - wallet_stats: Wallet statistics (optional)
                - token_metadata: Token age, etc.
                
        Returns:
            DataFrame with one row of engineered features ready for prediction
        """
        logger.info(f"Engineering features for token {token_mint[:8]}...")
        
        # Create a DataFrame with one row
        features_df = pd.DataFrame([{
            'token_address': token_mint
        }])
        
        # Add price history features
        if 'price_history' in current_features:
            for feature_name, value in current_features['price_history'].items():
                features_df[feature_name] = value
                logger.debug(f"Added {feature_name}: {value}")
        else:
            # Add defaults if not provided
            for window in [1, 6, 24]:
                features_df[f'price_change_{window}h'] = 0.0
                features_df[f'volume_change_{window}h'] = 0.0
                features_df[f'volatility_{window}h'] = 0.0
        
        # Add current market data
        features_df['current_price'] = current_features.get('current_price', 0.0)
        features_df['current_volume_24h'] = current_features.get('current_volume_24h', 0.0)
        features_df['current_market_cap'] = current_features.get('current_market_cap', 0.0)
        
        # Add wallet features if provided
        if 'wallet_stats' in current_features:
            wallet_stats = current_features['wallet_stats']
            features_df['wallet_trade_count'] = wallet_stats.get('wallet_trade_count', 0)
            features_df['wallet_win_rate'] = wallet_stats.get('wallet_win_rate', 0.5)
            features_df['wallet_avg_roi'] = wallet_stats.get('wallet_avg_roi', 0.0)
            features_df['wallet_total_volume'] = wallet_stats.get('wallet_total_volume', 0.0)
            features_df['wallet_days_active'] = wallet_stats.get('wallet_days_active', 1)
        else:
            # Use defaults for missing wallet features
            features_df['wallet_trade_count'] = 0
            features_df['wallet_win_rate'] = 0.5
            features_df['wallet_avg_roi'] = 0.0
            features_df['wallet_total_volume'] = 0.0
            features_df['wallet_days_active'] = 1
        
        # Add token metadata
        if 'token_metadata' in current_features:
            metadata = current_features['token_metadata']
            features_df['token_age_days'] = metadata.get('token_age_days', 30)
            
            # Add liquidity/volume features if available
            if 'liquidity_24h' in metadata:
                features_df['liquidity_24h'] = metadata['liquidity_24h']
                features_df['liquidity_24h_log'] = np.log1p(metadata['liquidity_24h'])
            if 'volume_24h' in metadata:
                features_df['volume_24h'] = metadata['volume_24h']
                features_df['volume_24h_log'] = np.log1p(metadata['volume_24h'])
            if 'fdv' in metadata:
                features_df['fdv'] = metadata['fdv']
                features_df['fdv_log'] = np.log1p(metadata['fdv'])
        else:
            features_df['token_age_days'] = 30
        
        # Add computed features
        features_df['trade_size_ratio'] = 0.01  # Default 1% of volume
        
        # Add momentum indicators
        if all(f'price_change_{w}h' in features_df.columns for w in [1, 6, 24]):
            features_df['momentum_1h_vs_6h'] = (
                features_df['price_change_1h'] - features_df['price_change_6h']
            )
            features_df['momentum_6h_vs_24h'] = (
                features_df['price_change_6h'] - features_df['price_change_24h']
            )
        
        # Add volatility ratio
        if 'volatility_1h' in features_df.columns and 'volatility_24h' in features_df.columns:
            features_df['volatility_ratio_1h_24h'] = (
                features_df['volatility_1h'] / (features_df['volatility_24h'] + 1e-8)
            )
        
        # Add flags
        features_df['is_simulated'] = 0
        features_df['is_augmented'] = 0
        
        logger.debug(f"DataFrame shape before filtering: {features_df.shape}")
        logger.debug(f"DataFrame columns: {list(features_df.columns)}")
        
        # Ensure we have all expected features
        for col in self.feature_columns:
            if col not in features_df.columns:
                # Add missing features with default values
                logger.debug(f"Adding missing feature {col} with default value")
                features_df[col] = 0.0
        
        # Select only the features the model expects
        features_df = features_df[self.feature_columns]
        
        # Handle missing values
        features_df = features_df.fillna(0.0)
        
        logger.debug(f"Final DataFrame shape: {features_df.shape}")
        logger.info(f"Engineered {len(self.feature_columns)} features for token prediction")
        
        return features_df
    
    def predict_token_outcome(self, token_mint: str, current_features: Dict) -> Tuple[int, np.ndarray, float]:
        """
        Predict the likely outcome if buying this token now.
        
        Args:
            token_mint: Token mint address
            current_features: Current token features (see engineer_features_for_token)
            
        Returns:
            Tuple of (predicted_class, probabilities, confidence)
            - predicted_class: 0=negative, 1=neutral, 2=positive
            - probabilities: Array of [neg_prob, neutral_prob, pos_prob]
            - confidence: Maximum probability (confidence in prediction)
        """
        logger.info(f"Predicting outcome for token {token_mint[:8]}...")
        
        # Engineer features for this token
        features_df = self.engineer_features_for_token(token_mint, current_features)
        
        # Get features as a 1D array
        features_array = features_df.values[0] if features_df.values.ndim > 1 else features_df.values
        logger.debug(f"Features array shape: {features_array.shape}")
        
        # Log raw feature values before scaling
        logger.info("Raw feature values before scaling:")
        for i, (col, val) in enumerate(zip(self.feature_columns[:10], features_array[:10])):  # Show first 10
            logger.info(f"  {col}: {val}")
        
        # Clip extreme values to prevent outliers from breaking predictions
        # IMPORTANT: Use the EXACT same outlier caps that were used during training
        FEATURE_LIMITS = {
            'price_change_1h': (-50, 50),       # From training config
            'price_change_6h': (-75, 75),       # From training config  
            'price_change_24h': (-90, 90),      # From training config
            'volatility_1h': (0, 100),          # From training config
            'volatility_6h': (0, 100),          # From training config
            'volatility_24h': (0, 100),         # From training config
            'current_price': (0.0001, 10000),   # From training config
        }
        
        # Apply clipping
        features_array_clipped = features_array.copy()
        for i, col in enumerate(self.feature_columns):
            if col in FEATURE_LIMITS:
                min_val, max_val = FEATURE_LIMITS[col]
                original_val = features_array[i]
                clipped_val = np.clip(original_val, min_val, max_val)
                features_array_clipped[i] = clipped_val
                
                if original_val != clipped_val:
                    logger.warning(f"Clipped {col}: {original_val:.2f} -> {clipped_val:.2f}")
        
        # Apply log transforms to match training pipeline
        # From training config: log_transform_features = ["roi_percentage", "volume_24h", "price_change_24h"]
        for i, col in enumerate(self.feature_columns):
            if col == 'price_change_24h':
                # Apply sign-preserving log transform as done in training
                original_val = features_array_clipped[i]
                log_val = np.sign(original_val) * np.log1p(np.abs(original_val))
                features_array_clipped[i] = log_val
                logger.debug(f"Log transformed {col}: {original_val:.2f} -> {log_val:.2f}")
        
        # Apply scaling
        # The scaler expects 2D input, so we need to reshape
        features_array_2d = features_array_clipped.reshape(1, -1)
        features_scaled = self.scaler.transform(features_array_2d)
        logger.debug(f"Scaled features shape: {features_scaled.shape}")
        
        # Log scaled feature values
        logger.info("Scaled feature values (first 10):")
        for i, (col, val) in enumerate(zip(self.feature_columns[:10], features_scaled[0][:10])):
            logger.info(f"  {col}: {val}")
        
        # Convert to tensor - ensure it's 2D with shape (1, num_features)
        features_tensor = torch.FloatTensor(features_scaled)
        logger.debug(f"Features tensor shape: {features_tensor.shape}")
        
        # Ensure tensor is on the correct device
        features_tensor = features_tensor.to(self.device)
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            # Forward pass - tensor already has batch dimension
            outputs = self.model(features_tensor)
            
            # Get probabilities
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
            # Get predicted class
            predicted_class = np.argmax(probabilities)
            
            # Get confidence (max probability)
            confidence = np.max(probabilities)
        
        logger.info(f"Prediction: class={predicted_class}, confidence={confidence:.2%}")
        logger.info(f"Probabilities: neg={probabilities[0]:.2%}, "
                   f"neutral={probabilities[1]:.2%}, pos={probabilities[2]:.2%}")
        
        return predicted_class, probabilities, confidence
    
    def engineer_features(self, trades_df: pd.DataFrame, additional_features: Optional[Dict] = None) -> pd.DataFrame:
        """
        Engineer features for the new trades.
        
        This is a simplified version of the feature engineering
        that matches what was done during training.
        
        Args:
            trades_df: DataFrame with raw trade data
            additional_features: Dictionary with real-time features from APIs
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering features for new trades...")
        
        # Start with basic features from trades
        features_df = trades_df.copy()
        
        # Calculate ROI if not present
        if 'roi_percentage' not in features_df.columns:
            if 'entry_price' in features_df.columns and 'exit_price' in features_df.columns:
                features_df['roi_percentage'] = (
                    (features_df['exit_price'] - features_df['entry_price']) / 
                    features_df['entry_price']
                ) * 100
        
        # Apply log transform to ROI
        if 'roi_percentage' in features_df.columns:
            features_df['roi_log'] = np.sign(features_df['roi_percentage']) * \
                                    np.log1p(np.abs(features_df['roi_percentage']))
        
        # Add real-time features if provided
        if additional_features:
            logger.info("Using real-time features from API data")
            
            # Add price history features
            if 'price_history' in additional_features:
                price_history = additional_features['price_history']
                for feature_name, value in price_history.items():
                    features_df[feature_name] = value
                    logger.debug(f"Added {feature_name}: {value}")
            
            # Add current market data
            if 'current_price' in additional_features:
                features_df['current_price'] = additional_features['current_price']
            if 'current_volume_24h' in additional_features:
                features_df['current_volume_24h'] = additional_features['current_volume_24h']
            if 'current_market_cap' in additional_features:
                features_df['current_market_cap'] = additional_features['current_market_cap']
        else:
            # Use placeholder features if no real data provided
            logger.warning("No real-time features provided, using placeholder values")
        
        # Add price-based features (placeholders)
        for window in [1, 6, 24]:
            features_df[f'price_change_{window}h'] = 0.0
            features_df[f'volume_change_{window}h'] = 0.0
            features_df[f'volatility_{window}h'] = 0.0
        
        features_df['current_price'] = features_df.get('entry_price', 0.0)
        features_df['current_volume_24h'] = 0.0
        features_df['current_market_cap'] = 0.0
        
        # Add wallet features - check if they exist in the DataFrame first
        wallet_feature_names = [
            'wallet_trade_count', 'wallet_win_rate', 'wallet_avg_roi',
            'wallet_total_volume', 'wallet_days_active'
        ]
        
        for feature in wallet_feature_names:
            if feature not in features_df.columns:
                # Only add placeholder if not already in DataFrame
                logger.debug(f"Adding placeholder for missing feature: {feature}")
                if feature == 'wallet_win_rate':
                    features_df[feature] = 0.5  # Neutral win rate
                elif feature == 'wallet_days_active':
                    features_df[feature] = 1  # At least 1 day
                elif feature == 'wallet_total_volume':
                    features_df[feature] = 1000.0  # Default volume
                else:
                    features_df[feature] = 0  # Default to 0
        
        # Add token features
        if 'token_age_days' not in features_df.columns:
            features_df['token_age_days'] = 30  # Default age
            
        if 'trade_size_ratio' not in features_df.columns:
            features_df['trade_size_ratio'] = 0.01  # Default ratio
            
        if 'is_simulated' not in features_df.columns:
            features_df['is_simulated'] = 0  # Real data
        
        # Handle hold duration
        if 'hold_duration_hours' in features_df.columns:
            # Bin hold duration
            features_df['hold_duration_category'] = pd.cut(
                features_df['hold_duration_hours'],
                bins=[0, 1, 6, 24, 168, float('inf')],
                labels=['very_short', 'short', 'medium', 'long', 'very_long']
            )
            
            # One-hot encode
            duration_dummies = pd.get_dummies(
                features_df['hold_duration_category'], 
                prefix='hold_duration_category'
            )
            features_df = pd.concat([features_df, duration_dummies], axis=1)
        
        # Log feature statistics for debugging
        logger.info(f"Feature engineering complete. Total features: {len(features_df.columns)}")
        
        # Log sample of features with real values
        if len(features_df) > 0:
            sample_features = [
                'price_change_1h', 'price_change_6h', 'price_change_24h',
                'volume_change_24h', 'volatility_24h', 'current_price',
                'wallet_win_rate', 'wallet_trade_count', 'token_age_days'
            ]
            
            logger.info("Sample feature values (first row):")
            for feature in sample_features:
                if feature in features_df.columns:
                    value = features_df[feature].iloc[0]
                    logger.info(f"  {feature}: {value}")
        
        # Select only the features that the model expects
        missing_features = []
        for col in self.feature_columns:
            if col not in features_df.columns:
                # Add missing features with default values
                features_df[col] = 0.0
                missing_features.append(col)
        
        if missing_features:
            logger.warning(f"Added {len(missing_features)} missing features with default values")
            logger.debug(f"Missing features: {missing_features[:10]}...")  # Show first 10
        
        # Filter to expected features
        features_df = features_df[self.feature_columns]
        
        # Handle missing values
        features_df = features_df.fillna(0.0)
        
        logger.info(f"Engineered {len(self.feature_columns)} features for {len(features_df)} trades")
        
        return features_df
    
    def predict(self, features_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on the preprocessed features.
        
        Args:
            features_df: DataFrame with engineered features
            
        Returns:
            Tuple of (predicted_classes, probabilities)
        """
        logger.info("Making predictions...")
        
        # The features_df should already have all 26 features including one-hot encoded categories
        # The scaler was only fitted on the 22 numeric features, not the one-hot encoded ones
        
        # Identify numeric vs one-hot encoded features
        numeric_features = []
        categorical_features = []
        
        for col in features_df.columns:
            if col.startswith('hold_duration_category_'):
                categorical_features.append(col)
            else:
                numeric_features.append(col)
        
        # Apply scaling only to numeric features
        features_numeric = features_df[numeric_features].values
        features_categorical = features_df[categorical_features].values.astype(np.float32) if categorical_features else np.array([])
        
        # Scale numeric features
        features_numeric_scaled = self.scaler.transform(features_numeric)
        
        # Combine scaled numeric features with categorical features
        if len(categorical_features) > 0:
            # Ensure both arrays have the same dtype
            features_array = np.hstack([
                features_numeric_scaled.astype(np.float32), 
                features_categorical
            ])
        else:
            features_array = features_numeric_scaled.astype(np.float32)
        
        # Create dataset and loader
        dataset = TradingDataset(
            features_array, 
            np.zeros(len(features_array), dtype=np.int64)  # Dummy labels as integers
        )
        
        batch_size = self.config['inference']['batch_size']
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # Make predictions
        all_predictions = []
        all_probabilities = []
        
        self.model.eval()
        with torch.no_grad():
            for batch_features, _ in data_loader:
                batch_features = batch_features.to(self.device)
                
                # Forward pass
                outputs = self.model(batch_features)
                
                # Get probabilities
                probabilities = torch.softmax(outputs, dim=1)
                
                # Get predicted classes
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        predictions = np.array(all_predictions)
        probabilities = np.array(all_probabilities)
        
        # Log prediction distribution
        unique, counts = np.unique(predictions, return_counts=True)
        logger.info("Prediction distribution:")
        class_names = ['Negative', 'Neutral', 'Positive']
        for cls, count in zip(unique, counts):
            pct = (count / len(predictions)) * 100
            logger.info(f"  {class_names[cls]}: {count} ({pct:.1f}%)")
        
        return predictions, probabilities
    
    def save_predictions(self, trades_df: pd.DataFrame, predictions: np.ndarray, 
                        probabilities: np.ndarray):
        """
        Save predictions to file.
        
        Args:
            trades_df: Original trades DataFrame
            predictions: Predicted class labels
            probabilities: Class probabilities
        """
        # Create output directory
        output_dir = self.config['inference']['output']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        # Create results DataFrame
        results_df = pd.DataFrame()
        
        # Add trade identifiers
        if 'id' in trades_df.columns:
            results_df['trade_id'] = trades_df['id']
        else:
            results_df['trade_id'] = trades_df.index
        
        if 'wallet_address' in trades_df.columns:
            results_df['wallet_address'] = trades_df['wallet_address']
        
        if 'token_address' in trades_df.columns:
            results_df['token_address'] = trades_df['token_address']
        
        if 'entry_timestamp' in trades_df.columns:
            results_df['entry_timestamp'] = trades_df['entry_timestamp']
        
        # Add predictions
        class_names = ['negative', 'neutral', 'positive']
        results_df['predicted_label'] = predictions
        results_df['predicted_class'] = [class_names[p] for p in predictions]
        
        # Add probabilities if configured
        if self.config['inference']['output']['include_probabilities']:
            results_df['prob_negative'] = probabilities[:, 0]
            results_df['prob_neutral'] = probabilities[:, 1]
            results_df['prob_positive'] = probabilities[:, 2]
            
            # Add confidence (max probability)
            results_df['confidence'] = probabilities.max(axis=1)
        
        # Apply confidence threshold if configured
        confidence_threshold = self.config['inference']['output'].get('confidence_threshold')
        if confidence_threshold:
            low_confidence = results_df['confidence'] < confidence_threshold
            results_df.loc[low_confidence, 'predicted_class'] = 'uncertain'
            logger.info(f"Marked {low_confidence.sum()} predictions as uncertain "
                       f"(confidence < {confidence_threshold})")
        
        # Save to file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_format = self.config['inference']['output']['format']
        
        if output_format == 'csv':
            output_path = os.path.join(output_dir, f'predictions_{timestamp}.csv')
            results_df.to_csv(output_path, index=False)
        else:
            output_path = os.path.join(output_dir, f'predictions_{timestamp}.json')
            results_df.to_json(output_path, orient='records', indent=2)
        
        logger.info(f"Saved predictions to {output_path}")
        
        # Print summary statistics
        logger.info("\nPrediction Summary:")
        logger.info(f"  Total predictions: {len(results_df)}")
        
        if 'confidence' in results_df.columns:
            logger.info(f"  Average confidence: {results_df['confidence'].mean():.3f}")
            logger.info(f"  Min confidence: {results_df['confidence'].min():.3f}")
            logger.info(f"  Max confidence: {results_df['confidence'].max():.3f}")
    
    def run(self):
        """
        Main execution method for inference pipeline.
        """
        logger.info("="*60)
        logger.info("Starting Model Inference Pipeline")
        logger.info("="*60)
        
        try:
            # Step 1: Load model
            logger.info("\nStep 1: Loading trained model...")
            self.load_model()
            
            # Step 2: Get new data
            logger.info("\nStep 2: Fetching new data...")
            
            data_source = self.config['inference']['data_source']['type']
            if data_source == 'database':
                trades_df = self.fetch_new_trades_from_db()
            else:
                # Load from file
                file_path = self.config['inference']['data_source']['file_path']
                logger.info(f"Loading data from {file_path}")
                trades_df = pd.read_csv(file_path)
            
            if len(trades_df) == 0:
                logger.warning("No new trades found for prediction")
                return
            
            # Step 3: Engineer features
            logger.info("\nStep 3: Engineering features...")
            features_df = self.engineer_features(trades_df)
            
            # Step 4: Make predictions
            logger.info("\nStep 4: Making predictions...")
            predictions, probabilities = self.predict(features_df)
            
            # Step 5: Save results
            logger.info("\nStep 5: Saving predictions...")
            self.save_predictions(trades_df, predictions, probabilities)
            
            logger.info("\n" + "="*60)
            logger.info("Model Inference Pipeline Complete!")
            logger.info("="*60)
            
        except Exception as e:
            logger.error(f"Inference pipeline failed: {e}")
            raise
        finally:
            # Clean up database connection
            if self.engine:
                self.engine.dispose()


def main():
    """Main entry point for the inference script."""
    import argparse
    parser = argparse.ArgumentParser(description="Run inference on crypto trades")
    parser.add_argument('--config', default='config.yaml', help='Path to configuration file')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    args = parser.parse_args()
    
    # Set verbose logging if requested
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Create and run inference
    try:
        inference = ModelInference(config_path=args.config)
        inference.run()
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main() 