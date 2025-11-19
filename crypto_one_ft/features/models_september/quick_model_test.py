#!/usr/bin/env python3
"""
SUPER FAST model test - just the essentials
Tests only 50 samples for rapid feedback
"""

import numpy as np
import pandas as pd
import torch
import sys
sys.path.append('.')

def quick_test():
    """Super fast test with configurable sampling"""
    
    # CONFIGURABLE POSITIVE/NEGATIVE RATIO
    # 0 = use natural data distribution (no balancing)
    # 0.5 = 50/50 balanced sampling  
    # 0.3 = 30% positive, 70% negative
    # 0.7 = 70% positive, 30% negative
    pos_neg_ratio = 0.5  # Change this to adjust sampling ratio
    
    if pos_neg_ratio == 0:
        print("⚡ QUICK MODEL TEST (NATURAL DATA DISTRIBUTION)")
        sampling_desc = "natural distribution"
    else:
        pos_pct = int(pos_neg_ratio * 100)
        neg_pct = 100 - pos_pct
        print(f"⚡ QUICK MODEL TEST ({pos_pct}% pos + {neg_pct}% neg)")
        sampling_desc = f"{pos_pct}/{neg_pct} ratio"
    
    print("="*40)
    
    # Setup device (GPU if available, otherwise CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    # Load model
    from transformer_model import create_model
    
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4,
        num_groups=64, hazard_horizon=30, roi_horizon=10,
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double().to(device)
    
    try:
        checkpoint = torch.load('best_model.pt', map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("✅ Model loaded")
    except:
        print("⚠️ No trained model - using random weights")
    
    model.eval()
    
    # Load data
    X = np.load('model_features.npy').astype(np.float64)
    A = np.load('model_attention.npy').astype(np.float64)
    metadata = pd.read_parquet('model_metadata.parquet')
    
    # Find positive and negative examples
    positive_mask = metadata['return_1m'] > 0.5  # Profitable trades
    negative_mask = metadata['return_1m'] <= 0.5  # Unprofitable trades
    
    positive_indices = np.where(positive_mask)[0]
    negative_indices = np.where(negative_mask)[0]
    
    print(f"📊 Found {len(positive_indices)} positive and {len(negative_indices)} negative examples")
    
    # Configure sample size and ratio
    total_sample_size = 100
    
    if pos_neg_ratio == 0:
        # Use natural distribution - random sample
        selected_indices = np.random.choice(len(X), total_sample_size, replace=False)
        X_sample = X[selected_indices]
        A_sample = A[selected_indices]
        metadata_sample = metadata.iloc[selected_indices]
        
        actual_pos = (metadata_sample['return_1m'] > 0.5).sum()
        actual_neg = len(metadata_sample) - actual_pos
        print(f"📊 Testing {actual_pos} positive + {actual_neg} negative = {len(selected_indices)} natural samples...")
    else:
        # Use specified ratio
        n_pos = int(total_sample_size * pos_neg_ratio)
        n_neg = total_sample_size - n_pos
        
        # Ensure we don't exceed available samples
        n_pos = min(n_pos, len(positive_indices))
        n_neg = min(n_neg, len(negative_indices))
        
        selected_pos = np.random.choice(positive_indices, n_pos, replace=False)
        selected_neg = np.random.choice(negative_indices, n_neg, replace=False)
        
        # Combine indices
        selected_indices = np.concatenate([selected_pos, selected_neg])
        np.random.shuffle(selected_indices)  # Shuffle for good measure
        
        X_sample = X[selected_indices]
        A_sample = A[selected_indices]
        metadata_sample = metadata.iloc[selected_indices]
        
        print(f"📊 Testing {n_pos} positive + {n_neg} negative = {len(selected_indices)} {sampling_desc} samples...")
    
    # Convert to tensors and move to device
    X_tensor = torch.tensor(X_sample, dtype=torch.float64).to(device)
    A_tensor = torch.tensor(A_sample, dtype=torch.float64).to(device)
    print(f"🔧 Tensors moved to {device}")
    
    predictions = []
    
    with torch.no_grad():
        # Single batch inference
        output = model(X_tensor, attention_weights=A_tensor)
        pred = output['predictions']
        
        # Extract predictions
        entry_logits = pred['roi_entry_confidence'].cpu().numpy()
        entry_confidences = 1.0 / (1.0 + np.exp(-entry_logits))
        expected_rois = pred['roi_expected_return'].cpu().numpy()
        
        for i in range(len(metadata_sample)):
            actual_1m = metadata_sample.iloc[i]['return_1m'] if 'return_1m' in metadata_sample.columns else 0
            should_enter = actual_1m > 0.5
            
            predictions.append({
                'entry_confidence': float(entry_confidences[i]),
                'expected_roi': float(expected_rois[i]),
                'actual_return_1m': actual_1m,
                'should_enter': should_enter,
                'predicted_enter': entry_confidences[i] > 0.5
            })
    
    # Quick analysis
    df = pd.DataFrame(predictions)
    
    # Entry accuracy
    accuracy = (df['predicted_enter'] == df['should_enter']).mean() * 100
    
    # Confidence stats
    confidences = df['entry_confidence'].values
    conf_min, conf_max = confidences.min(), confidences.max()
    conf_std = confidences.std()
    
    # High confidence performance
    high_conf_mask = df['entry_confidence'] > 0.6
    high_conf_trades = df[high_conf_mask]
    
    # Results
    print(f"\n📈 QUICK RESULTS:")
    print(f"  Entry Accuracy: {accuracy:.1f}%")
    print(f"  Confidence Range: {conf_min:.3f} - {conf_max:.3f}")
    print(f"  Confidence Std: {conf_std:.6f}")
    print(f"  High Confidence (>60%): {len(high_conf_trades)} trades")
    
    if len(high_conf_trades) > 0:
        avg_return = high_conf_trades['actual_return_1m'].mean()
        print(f"  High Conf Avg Return: {avg_return:.3f}%")
    
    # ROI diversity check
    roi_std = df['expected_roi'].std()
    roi_unique = len(df['expected_roi'].unique())
    print(f"  ROI Prediction Std: {roi_std:.8f}")
    print(f"  ROI Unique Values: {roi_unique}")
    
    # Quick verdict
    print(f"\n🎯 QUICK VERDICT:")
    if accuracy > 70:
        print("  ✅ Entry accuracy looks good")
    else:
        print("  ❌ Entry accuracy needs improvement")
        
    if conf_std > 0.01:
        print("  ✅ Confidence range is reasonable")
    else:
        print("  ❌ Confidence too narrow (over-conservative)")
        
    if roi_unique > 10:
        print("  ✅ ROI predictions are diverse")
    else:
        print("  ❌ ROI predictions collapsed")
    
    print(f"\n⏱️ Test completed in seconds!")
    
    return accuracy, conf_std, roi_unique

if __name__ == "__main__":
    try:
        accuracy, conf_std, roi_unique = quick_test()
        
        # Simple pass/fail
        if accuracy > 60 and conf_std > 0.005 and roi_unique > 5:
            print("\n🎉 QUICK TEST PASSED")
            sys.exit(0)
        else:
            print("\n❌ QUICK TEST FAILED")
            sys.exit(1)
    except Exception as e:
        print(f"\n💥 Test failed with error: {e}")
        sys.exit(1)