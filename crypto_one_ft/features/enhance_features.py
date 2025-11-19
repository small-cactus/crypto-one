"""
Feature enhancement for existing features
Works with the current feature structure to create additional derived features
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import joblib
import warnings
warnings.filterwarnings('ignore')


def enhance_features(df):
    """Enhance existing features with derived metrics"""
    
    print("Enhancing features...")
    
    # Price-based features
    if 'price' in df.columns:
        df['price_log'] = np.log1p(df['price'])
        df['price_sqrt'] = np.sqrt(df['price'])
    
    # Volume features
    if 'volume_m5' in df.columns:
        df['volume_m5_log'] = np.log1p(df['volume_m5'])
        df['volume_intensity'] = df['volume_m5'] / (df['age_min'] + 1)
    
    # RSI features
    if 'rsi14' in df.columns:
        df['rsi_oversold'] = (df['rsi14'] < 30).astype(float)
        df['rsi_overbought'] = (df['rsi14'] > 70).astype(float)
        df['rsi_neutral'] = ((df['rsi14'] >= 30) & (df['rsi14'] <= 70)).astype(float)
    
    # MACD features
    if all(col in df.columns for col in ['macd_fast', 'macd_slow', 'macd_hist']):
        df['macd_signal'] = df['macd_fast'] - df['macd_slow']
        df['macd_divergence'] = df['macd_hist'] / (np.abs(df['macd_slow']) + 1e-8)
        df['macd_momentum'] = df['macd_hist'] * np.sign(df['macd_fast'])
    
    # Trend features
    if all(col in df.columns for col in ['trend5m', 'trend15m']):
        df['trend_consistency'] = (np.sign(df['trend5m']) == np.sign(df['trend15m'])).astype(float)
        df['trend_strength'] = np.abs(df['trend5m']) + np.abs(df['trend15m'])
        df['trend_divergence'] = df['trend5m'] - df['trend15m']
    
    # Market microstructure
    if all(col in df.columns for col in ['buyers_total', 'sellers_total']):
        df['buyer_seller_ratio'] = df['buyers_total'] / (df['sellers_total'] + 1)
        df['market_pressure'] = (df['buyers_total'] - df['sellers_total']) / (df['buyers_total'] + df['sellers_total'] + 1)
        df['participant_total'] = df['buyers_total'] + df['sellers_total']
    
    # Liquidity features
    if 'liquidity' in df.columns:
        df['liquidity_log'] = np.log1p(df['liquidity'])
        df['liquidity_per_participant'] = df['liquidity'] / (df.get('participant_total', 1) + 1)
    
    # Buy pressure features
    if all(col in df.columns for col in ['buys_per_min', 'buyer_sell_gap']):
        df['buy_intensity'] = df['buys_per_min'] * df['buyer_sell_gap']
        df['normalized_buy_pressure'] = df['buys_per_min'] / (df['age_min'] + 1)
    
    # Age-based features
    if 'age_min' in df.columns:
        df['age_hours'] = df['age_min'] / 60
        df['age_category'] = pd.cut(df['age_min'], 
                                    bins=[0, 60, 360, 1440, np.inf],
                                    labels=[0, 1, 2, 3]).astype(float)
    
    # Composite scores
    # Momentum score
    momentum_features = []
    if 'trend5m' in df.columns:
        momentum_features.append(df['trend5m'])
    if 'trend15m' in df.columns:
        momentum_features.append(df['trend15m'])
    if 'macd_momentum' in df.columns:
        momentum_features.append(df['macd_momentum'])
    
    if momentum_features:
        df['momentum_score'] = np.mean(momentum_features, axis=0)
    
    # Market health score
    health_features = []
    if 'liquidity_log' in df.columns:
        health_features.append(df['liquidity_log'] / df['liquidity_log'].max())
    if 'participant_total' in df.columns:
        health_features.append(df['participant_total'] / df['participant_total'].max())
    if 'volume_m5_log' in df.columns:
        health_features.append(df['volume_m5_log'] / df['volume_m5_log'].max())
    
    if health_features:
        df['market_health_score'] = np.mean(health_features, axis=0)
    
    # Technical indicator composite
    tech_features = []
    if 'rsi14' in df.columns:
        tech_features.append((df['rsi14'] - 50) / 50)  # Normalize to [-1, 1]
    if 'macd_signal' in df.columns:
        tech_features.append(np.tanh(df['macd_signal']))  # Bound to [-1, 1]
    
    if tech_features:
        df['technical_score'] = np.mean(tech_features, axis=0)
    
    # Interaction features
    if 'price' in df.columns and 'volume_m5' in df.columns:
        df['price_volume_interaction'] = np.log1p(df['price'] * df['volume_m5'])
    
    if 'trend5m' in df.columns and 'volume_m5' in df.columns:
        df['trend_volume_interaction'] = df['trend5m'] * np.log1p(df['volume_m5'])
    
    if 'rsi14' in df.columns and 'macd_hist' in df.columns:
        df['rsi_macd_interaction'] = df['rsi14'] * df['macd_hist'] / 100
    
    # Handle infinities and NaNs
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values
    for col in df.columns:
        if df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
            df[col] = df[col].fillna(df[col].median())
    
    return df


def build_enhanced_features():
    """Main function to build enhanced features"""
    
    print("="*80)
    print("FEATURE ENHANCEMENT")
    print("="*80)
    
    # Load existing features
    if not os.path.exists("features/df.pkl"):
        print("Base features not found. Run feature_builder.py first.")
        return
    
    df = pd.read_pickle("features/df.pkl")
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Enhance features
    df_enhanced = enhance_features(df.copy())
    
    # Get new feature columns (exclude original columns and metadata)
    original_cols = df.columns.tolist()
    new_cols = [col for col in df_enhanced.columns if col not in original_cols]
    
    print(f"Created {len(new_cols)} new features")
    
    # Combine original NUM_COLS with new features
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.train import NUM_COLS
    
    # Get all numeric feature columns
    exclude_cols = ['id', 'wallet', 'token_mint', 'buy_sig', 'sell_sig', 
                    'buy_time', 'sell_time', 'roi_pct', 'roi_class', 'token_hash']
    
    all_feature_cols = NUM_COLS + new_cols
    all_feature_cols = [col for col in all_feature_cols if col in df_enhanced.columns]
    
    print(f"Total features for training: {len(all_feature_cols)}")
    
    # Prepare features and target
    X = df_enhanced[all_feature_cols]
    y = df_enhanced['roi_class']
    
    # Scale features with RobustScaler
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Create final dataframe
    df_final = pd.DataFrame(X_scaled, columns=all_feature_cols)
    df_final['roi_class'] = y.values
    df_final['roi_percentage'] = df_enhanced['roi_pct'].values
    
    # Save everything
    print("\nSaving enhanced features...")
    
    # Create directory if not exists
    os.makedirs("features/enhanced", exist_ok=True)
    
    # Save dataframe
    df_final.to_pickle("features/enhanced/df_enhanced.pkl")
    
    # Save scaler
    joblib.dump(scaler, "features/enhanced/scaler.pkl")
    
    # Save feature names
    feature_info = {
        'original_features': NUM_COLS,
        'new_features': new_cols,
        'all_features': all_feature_cols
    }
    joblib.dump(feature_info, "features/enhanced/feature_info.pkl")
    
    # Print top new features
    print("\nNew features created:")
    for i, feat in enumerate(new_cols[:20]):
        print(f"{i+1:2d}. {feat}")
    
    if len(new_cols) > 20:
        print(f"... and {len(new_cols) - 20} more")
    
    print("\nFeature enhancement complete!")
    print(f"Saved to: features/enhanced/")
    
    return df_final


if __name__ == "__main__":
    build_enhanced_features() 