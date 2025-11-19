#!/usr/bin/env python3
"""
Realistic Performance Analysis of the Crypto Model
Using actual data files to determine true performance characteristics
"""

import pandas as pd
import numpy as np
import torch
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_and_analyze_data():
    """Load the actual data files and analyze them"""
    print("=" * 60)
    print("LOADING ACTUAL DATA FILES")
    print("=" * 60)
    
    # Load metadata with actual returns
    print("Loading model_metadata.parquet...")
    metadata = pd.read_parquet('model_metadata.parquet')
    print(f"Loaded {len(metadata)} sequences")
    
    # Show available columns
    print("\nAvailable columns:")
    return_cols = [col for col in metadata.columns if 'return' in col]
    print(f"Return columns: {return_cols}")
    print(f"Other columns: {[col for col in metadata.columns if 'return' not in col]}")
    
    return metadata

def analyze_return_distributions(metadata):
    """Analyze the actual return distributions"""
    print("\n" + "=" * 60)
    print("ACTUAL RETURN DISTRIBUTIONS")
    print("=" * 60)
    
    return_cols = [col for col in metadata.columns if 'return' in col]
    
    for col in return_cols:
        if col in metadata.columns:
            values = metadata[col].dropna()
            print(f"\n{col.upper()}:")
            print(f"  Count: {len(values):,}")
            print(f"  Mean: {values.mean():.4f}%")
            print(f"  Median: {values.median():.4f}%") 
            print(f"  Std: {values.std():.4f}%")
            print(f"  Min: {values.min():.4f}%")
            print(f"  Max: {values.max():.4f}%")
            
            # Check for extreme outliers
            extreme_positive = (values > 50).sum()
            extreme_negative = (values < -50).sum()
            print(f"  Extreme positives (>50%): {extreme_positive} ({extreme_positive/len(values)*100:.2f}%)")
            print(f"  Extreme negatives (<-50%): {extreme_negative} ({extreme_negative/len(values)*100:.2f}%)")
            
            # Percentiles
            percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
            pct_values = np.percentile(values, percentiles)
            print(f"  Percentiles: {dict(zip(percentiles, pct_values))}")

def test_model_predictions():
    """Load model and test predictions"""
    print("\n" + "=" * 60)
    print("LOADING MODEL AND TESTING PREDICTIONS")
    print("=" * 60)
    
    try:
        # Load model architecture
        from transformer_model import create_model
        
        # Create model with correct parameters
        model = create_model(input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, num_groups=64)
        model = model.double()
        
        # Load trained weights
        model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
        model.eval()
        print("Model loaded successfully")
        
        # Load features and attention
        print("Loading features...")
        X = np.load('model_features.npy').astype(np.float64)
        A = np.load('model_attention.npy').astype(np.float64)
        print(f"Features shape: {X.shape}")
        print(f"Attention shape: {A.shape}")
        
        # Test predictions on first 100 samples
        print("\nTesting predictions on first 100 samples...")
        predictions = []
        
        with torch.no_grad():
            for i in range(min(100, len(X))):
                seq = torch.tensor(X[i:i+1])
                att = torch.tensor(A[i:i+1])
                output = model(seq, attention_weights=att)
                pred = output['predictions']
                
                # Extract predictions
                entry_confidence = float(pred['roi_entry_confidence'].item())
                expected_roi = float(pred['roi_expected_return'].item())
                
                predictions.append({
                    'sample_idx': i,
                    'entry_confidence': entry_confidence,
                    'expected_roi': expected_roi,
                    'confidence_sigmoid': 1 / (1 + np.exp(-entry_confidence))  # Convert logit
                })
        
        pred_df = pd.DataFrame(predictions)
        
        print(f"\nPrediction Statistics (100 samples):")
        print(f"Entry Confidence (logits): {pred_df['entry_confidence'].min():.4f} to {pred_df['entry_confidence'].max():.4f}")
        print(f"Entry Confidence (sigmoid): {pred_df['confidence_sigmoid'].min():.4f} to {pred_df['confidence_sigmoid'].max():.4f}")
        print(f"Expected ROI: {pred_df['expected_roi'].min():.4f} to {pred_df['expected_roi'].max():.4f}")
        
        return pred_df
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def calculate_realistic_performance(metadata, predictions=None):
    """Calculate realistic performance metrics"""
    print("\n" + "=" * 60)
    print("REALISTIC PERFORMANCE ANALYSIS")
    print("=" * 60)
    
    # Remove extreme outliers for realistic analysis
    return_cols = [col for col in metadata.columns if 'return' in col]
    
    for col in return_cols:
        if col not in metadata.columns:
            continue
            
        returns = metadata[col].dropna()
        print(f"\n{col.upper()} REALISTIC ANALYSIS:")
        
        # Remove extreme outliers (>100% or <-90% in minutes)
        original_count = len(returns)
        clean_returns = returns[(returns > -90) & (returns < 100)]
        removed_count = original_count - len(clean_returns)
        
        print(f"  Original samples: {original_count:,}")
        print(f"  Removed outliers: {removed_count:,} ({removed_count/original_count*100:.1f}%)")
        print(f"  Clean samples: {len(clean_returns):,}")
        
        if len(clean_returns) == 0:
            continue
            
        # Basic statistics on clean data
        mean_return = clean_returns.mean()
        median_return = clean_returns.median()
        std_return = clean_returns.std()
        
        print(f"  Clean Mean: {mean_return:.4f}%")
        print(f"  Clean Median: {median_return:.4f}%")
        print(f"  Clean Std: {std_return:.4f}%")
        
        # Win rate analysis
        positive_returns = (clean_returns > 0).sum()
        win_rate = positive_returns / len(clean_returns)
        print(f"  Win Rate: {win_rate:.2f}% ({positive_returns:,}/{len(clean_returns):,})")
        
        # Profitability after transaction costs
        transaction_cost = 0.1  # 0.1% per trade
        profitable_after_costs = (clean_returns > transaction_cost).sum()
        profit_rate = profitable_after_costs / len(clean_returns)
        print(f"  Profit Rate (after 0.1% costs): {profit_rate:.2f}% ({profitable_after_costs:,}/{len(clean_returns):,})")
        
        # Risk metrics
        if std_return > 0:
            sharpe_ratio = mean_return / std_return * np.sqrt(60*24*365)  # Annualized assuming 1-min intervals
            # More realistic Sharpe (daily)
            daily_sharpe = mean_return / std_return * np.sqrt(60*24)
            print(f"  Sharpe Ratio (daily): {daily_sharpe:.3f}")
            print(f"  Sharpe Ratio (annual): {sharpe_ratio:.3f}")
        
        # Distribution analysis
        print(f"  Positive returns: {(clean_returns > 0).mean()*100:.1f}%")
        print(f"  Returns > 1%: {(clean_returns > 1).mean()*100:.1f}%")
        print(f"  Returns > 5%: {(clean_returns > 5).mean()*100:.1f}%")
        print(f"  Returns < -5%: {(clean_returns < -5).mean()*100:.1f}%")

def main():
    """Main analysis function"""
    print("REALISTIC CRYPTO MODEL PERFORMANCE ANALYSIS")
    print("Using actual data files from September model")
    
    # Load and analyze data
    metadata = load_and_analyze_data()
    
    # Analyze return distributions
    analyze_return_distributions(metadata)
    
    # Test model predictions
    predictions = test_model_predictions()
    
    # Calculate realistic performance
    calculate_realistic_performance(metadata, predictions)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()