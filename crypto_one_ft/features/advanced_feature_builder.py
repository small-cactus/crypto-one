"""
Advanced feature engineering for high accuracy model
Includes:
- Technical indicators
- Market microstructure features
- Temporal features
- Cross-feature interactions
"""
import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def calculate_technical_indicators(df):
    """Calculate advanced technical indicators"""
    
    # Price momentum indicators
    df['price_momentum_5m'] = df['price_change_5m'] / df['price_5m_ago'].replace(0, 1)
    df['price_momentum_15m'] = df['price_change_15m'] / df['price_15m_ago'].replace(0, 1)
    df['price_momentum_30m'] = df['price_change_30m'] / df['price_30m_ago'].replace(0, 1)
    
    # Volatility measures
    df['price_volatility_5m'] = df[['price_change_1m', 'price_change_2m', 'price_change_3m', 
                                     'price_change_4m', 'price_change_5m']].std(axis=1)
    df['price_volatility_15m'] = df[['price_change_5m', 'price_change_10m', 
                                      'price_change_15m']].std(axis=1)
    
    # Rate of change acceleration
    df['price_acceleration_5m'] = df['price_change_5m'] - df['price_change_10m']
    df['price_acceleration_15m'] = df['price_change_15m'] - df['price_change_30m']
    
    # Relative strength index approximation
    gains = df[['price_change_1m', 'price_change_2m', 'price_change_3m', 
                'price_change_4m', 'price_change_5m']].clip(lower=0)
    losses = -df[['price_change_1m', 'price_change_2m', 'price_change_3m', 
                  'price_change_4m', 'price_change_5m']].clip(upper=0)
    
    avg_gain = gains.mean(axis=1)
    avg_loss = losses.mean(axis=1)
    rs = avg_gain / (avg_loss + 1e-10)
    df['rsi_5m'] = 100 - (100 / (1 + rs))
    
    # Bollinger band features
    df['bb_position'] = (df['current_price'] - df['price_5m_ago']) / (df['price_volatility_5m'] + 1e-10)
    
    return df


def calculate_volume_features(df):
    """Calculate advanced volume-based features"""
    
    # Volume momentum
    df['volume_momentum_5m'] = df['volume_change_5m'] / (df['volume_5m_ago'] + 1e-10)
    df['volume_momentum_15m'] = df['volume_change_15m'] / (df['volume_15m_ago'] + 1e-10)
    
    # Volume-price divergence
    df['volume_price_divergence_5m'] = (
        df['volume_change_5m'].clip(-1, 1) - df['price_change_5m'].clip(-1, 1)
    )
    
    # Volume volatility
    df['volume_volatility_5m'] = df[['volume_change_1m', 'volume_change_2m', 
                                      'volume_change_3m', 'volume_change_4m', 
                                      'volume_change_5m']].std(axis=1)
    
    # Volume weighted average price approximation
    df['vwap_deviation'] = (df['current_price'] - df['price_5m_ago']) / (df['current_price'] + 1e-10)
    
    return df


def calculate_market_microstructure(df):
    """Calculate market microstructure features"""
    
    # Liquidity score
    df['liquidity_score'] = np.log1p(df['current_volume']) * np.log1p(df['holder_count'])
    
    # Market depth approximation
    df['market_depth'] = df['current_volume'] / (df['volume_volatility_5m'] + 1)
    
    # Holder concentration
    df['holder_concentration'] = 1 / (np.log1p(df['holder_count']) + 1)
    
    # Transaction intensity
    df['tx_intensity_5m'] = df['tx_count_5m'] / 5  # Transactions per minute
    df['tx_intensity_15m'] = df['tx_count_15m'] / 15
    
    # Average transaction size
    df['avg_tx_size_5m'] = (df['volume_5m_ago'] + 1) / (df['tx_count_5m'] + 1)
    df['avg_tx_size_15m'] = (df['volume_15m_ago'] + 1) / (df['tx_count_15m'] + 1)
    
    # Buy pressure (approximation based on price movement and volume)
    df['buy_pressure_5m'] = df['price_change_5m'] * df['volume_change_5m']
    df['buy_pressure_15m'] = df['price_change_15m'] * df['volume_change_15m']
    
    return df


def calculate_temporal_features(df):
    """Calculate time-based features"""
    
    # Hour of day (assuming we have timestamp)
    if 'timestamp' in df.columns:
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Time since significant events
    df['time_since_pump'] = 0  # Placeholder - would need event detection
    df['time_since_dump'] = 0  # Placeholder
    
    return df


def calculate_cross_features(df):
    """Calculate interaction features between different metrics"""
    
    # Price-volume interactions
    df['price_volume_correlation'] = df['price_change_5m'] * df['volume_change_5m']
    df['price_volume_ratio'] = df['price_change_5m'] / (df['volume_change_5m'].abs() + 1e-10)
    
    # Momentum combinations
    df['momentum_strength'] = df['price_momentum_5m'] * df['volume_momentum_5m']
    df['momentum_divergence'] = df['price_momentum_5m'] - df['volume_momentum_5m']
    
    # Volatility ratios
    df['volatility_ratio'] = df['price_volatility_5m'] / (df['price_volatility_15m'] + 1e-10)
    
    # Market efficiency
    df['market_efficiency'] = df['tx_intensity_5m'] / (df['price_volatility_5m'] + 1)
    
    # Composite scores
    df['bullish_score'] = (
        df['price_momentum_5m'].clip(0, 1) * 0.3 +
        df['volume_momentum_5m'].clip(0, 1) * 0.2 +
        df['buy_pressure_5m'].clip(0, 1) * 0.3 +
        (df['rsi_5m'] / 100) * 0.2
    )
    
    df['bearish_score'] = (
        (-df['price_momentum_5m']).clip(0, 1) * 0.3 +
        (-df['volume_momentum_5m']).clip(0, 1) * 0.2 +
        (-df['buy_pressure_5m']).clip(0, 1) * 0.3 +
        ((100 - df['rsi_5m']) / 100) * 0.2
    )
    
    return df


def create_lag_features(df, columns, lags=[1, 2, 3]):
    """Create lagged features for time series patterns"""
    
    for col in columns:
        if col in df.columns:
            for lag in lags:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    return df


def create_rolling_features(df, columns, windows=[3, 5, 10]):
    """Create rolling statistics features"""
    
    for col in columns:
        if col in df.columns:
            for window in windows:
                df[f'{col}_roll_mean_{window}'] = df[col].rolling(window).mean()
                df[f'{col}_roll_std_{window}'] = df[col].rolling(window).std()
                df[f'{col}_roll_max_{window}'] = df[col].rolling(window).max()
                df[f'{col}_roll_min_{window}'] = df[col].rolling(window).min()
    
    return df


def engineer_advanced_features(df):
    """Main feature engineering pipeline"""
    
    print("Engineering advanced features...")
    
    # Calculate all feature groups
    df = calculate_technical_indicators(df)
    df = calculate_volume_features(df)
    df = calculate_market_microstructure(df)
    df = calculate_temporal_features(df)
    df = calculate_cross_features(df)
    
    # Create lag features for key metrics
    key_columns = ['price_momentum_5m', 'volume_momentum_5m', 'rsi_5m', 
                   'buy_pressure_5m', 'liquidity_score']
    df = create_lag_features(df, key_columns)
    
    # Create rolling features
    rolling_columns = ['price_change_5m', 'volume_change_5m', 'tx_intensity_5m']
    df = create_rolling_features(df, rolling_columns, windows=[3, 5])
    
    # Handle infinities and NaNs
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values with appropriate strategies
    for col in df.columns:
        if df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
            if 'lag' in col or 'roll' in col:
                # Forward fill for lag/rolling features
                df[col] = df[col].fillna(method='ffill').fillna(0)
            else:
                # Median fill for other features
                df[col] = df[col].fillna(df[col].median())
    
    return df


def select_best_features(X, y, n_features=100):
    """Select the most informative features"""
    
    print(f"Selecting top {n_features} features...")
    
    # Use SelectKBest with f_classif
    selector = SelectKBest(f_classif, k=min(n_features, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    
    # Get selected feature names
    feature_mask = selector.get_support()
    selected_features = X.columns[feature_mask].tolist()
    
    print(f"Selected {len(selected_features)} features")
    
    return X_selected, selected_features, selector


def create_pca_features(X, n_components=20):
    """Create PCA features for dimensionality reduction"""
    
    print(f"Creating {n_components} PCA components...")
    
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    
    # Create PCA feature names
    pca_features = [f'pca_{i}' for i in range(n_components)]
    
    print(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    
    return X_pca, pca_features, pca


def build_advanced_features():
    """Main function to build advanced features"""
    
    print("="*80)
    print("ADVANCED FEATURE ENGINEERING")
    print("="*80)
    
    # Load existing features
    if not os.path.exists("features/df.pkl"):
        print("Base features not found. Run feature_builder.py first.")
        return
    
    df = pd.read_pickle("features/df.pkl")
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Engineer advanced features
    df_advanced = engineer_advanced_features(df.copy())
    
    # Get feature columns (exclude target and metadata)
    exclude_cols = ['roi_class', 'roi_percentage', 'mint_address', 'timestamp', 
                    'hour', 'day_of_week']
    feature_cols = [col for col in df_advanced.columns if col not in exclude_cols]
    
    print(f"Total features after engineering: {len(feature_cols)}")
    
    # Prepare features and target
    X = df_advanced[feature_cols]
    y = df_advanced['roi_class']
    
    # Scale features with RobustScaler (better for outliers)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
    
    # Select best features
    X_selected, selected_features, selector = select_best_features(
        X_scaled_df, y, n_features=150
    )
    
    # Create PCA features
    X_pca, pca_features, pca = create_pca_features(X_scaled, n_components=30)
    
    # Combine selected features and PCA features
    X_final = np.hstack([X_selected, X_pca])
    final_features = selected_features + pca_features
    
    print(f"\nFinal feature set: {len(final_features)} features")
    print(f"  - Selected features: {len(selected_features)}")
    print(f"  - PCA features: {len(pca_features)}")
    
    # Create final dataframe
    df_final = pd.DataFrame(X_final, columns=final_features)
    df_final['roi_class'] = y.values
    df_final['roi_percentage'] = df_advanced['roi_percentage'].values
    
    # Save everything
    print("\nSaving advanced features...")
    
    # Create directory if not exists
    os.makedirs("features/advanced", exist_ok=True)
    
    # Save dataframe
    df_final.to_pickle("features/advanced/df_advanced.pkl")
    
    # Save scalers and transformers
    joblib.dump(scaler, "features/advanced/scaler.pkl")
    joblib.dump(selector, "features/advanced/selector.pkl")
    joblib.dump(pca, "features/advanced/pca.pkl")
    
    # Save feature names
    feature_info = {
        'all_features': feature_cols,
        'selected_features': selected_features,
        'pca_features': pca_features,
        'final_features': final_features
    }
    joblib.dump(feature_info, "features/advanced/feature_info.pkl")
    
    # Print feature importance (top 20)
    feature_scores = selector.scores_[:len(selected_features)]
    feature_importance = sorted(
        zip(selected_features, feature_scores), 
        key=lambda x: x[1], 
        reverse=True
    )
    
    print("\nTop 20 most important features:")
    for i, (feat, score) in enumerate(feature_importance[:20]):
        print(f"{i+1:2d}. {feat:40s} Score: {score:10.2f}")
    
    print("\nAdvanced feature engineering complete!")
    print(f"Saved to: features/advanced/")
    
    return df_final


if __name__ == "__main__":
    build_advanced_features() 