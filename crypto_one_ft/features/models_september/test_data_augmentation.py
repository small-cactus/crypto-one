#!/usr/bin/env python3
"""
Quick test to verify data augmentation implementation before full training
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append('.')

def test_augmentation():
    """Test the data augmentation logic without running full training"""
    print("🧪 Testing Data Augmentation Implementation...")
    
    # Load the data files
    try:
        X = np.load('model_features.npy')
        A = np.load('model_attention.npy') 
        M = pd.read_parquet('model_metadata.parquet')
        print(f"✅ Loaded data: X{X.shape}, A{A.shape}, M{len(M)}")
    except FileNotFoundError as e:
        print(f"❌ Could not load data files: {e}")
        return False
    
    # Import and test the dataset class
    try:
        from train_model import CryptoSequenceDataset
        
        # Create training dataset (this should trigger augmentation)
        print("\n📈 Creating training dataset with augmentation...")
        train_dataset = CryptoSequenceDataset(X, A, M, split='train', create_ranking=True, hazard_horizon=30)
        
        # Check if augmentation worked
        original_size = len(M)
        augmented_size = len(train_dataset)
        
        print(f"\n📊 Augmentation Results:")
        print(f"  Original size: {original_size}")
        print(f"  Augmented size: {augmented_size}")
        print(f"  Added examples: {augmented_size - original_size}")
        
        # Check positive/negative balance
        if hasattr(train_dataset, 'roi_targets') and 'should_enter' in train_dataset.roi_targets:
            should_enter = train_dataset.roi_targets['should_enter']
            positive_count = should_enter.sum()
            positive_rate = positive_count / len(should_enter)
            
            print(f"\n⚖️ Class Balance:")
            print(f"  Positive examples: {positive_count}/{len(should_enter)} ({positive_rate*100:.1f}%)")
            print(f"  Target was 50% - {'✅ SUCCESS' if 45 <= positive_rate*100 <= 55 else '❌ FAILED'}")
            
            if positive_rate > 0.45:
                print("✅ Data augmentation working correctly!")
                return True
            else:
                print("❌ Data augmentation failed to reach target balance")
                return False
        else:
            print("❌ Could not find ROI targets to check balance")
            return False
            
    except Exception as e:
        print(f"❌ Error testing augmentation: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_validation_dataset():
    """Verify validation dataset doesn't get augmented"""
    print("\n🔍 Testing Validation Dataset (should NOT be augmented)...")
    
    try:
        X = np.load('model_features.npy')
        A = np.load('model_attention.npy') 
        M = pd.read_parquet('model_metadata.parquet')
        
        from train_model import CryptoSequenceDataset
        
        # Create validation dataset (should NOT be augmented)
        val_dataset = CryptoSequenceDataset(X, A, M, split='val', create_ranking=True, hazard_horizon=30)
        
        original_size = len(M)
        val_size = len(val_dataset)
        
        if val_size == original_size:
            print("✅ Validation dataset unchanged (correct - no augmentation)")
            return True
        else:
            print(f"❌ Validation dataset changed size: {original_size} -> {val_size}")
            return False
            
    except Exception as e:
        print(f"❌ Error testing validation dataset: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Data Augmentation Test Suite")
    print("=" * 50)
    
    # Test training augmentation
    train_success = test_augmentation()
    
    # Test validation unchanged
    val_success = test_validation_dataset()
    
    # Overall result
    print("\n" + "=" * 50)
    if train_success and val_success:
        print("🎉 ALL TESTS PASSED - Ready for training with balanced dataset!")
        print("\n💡 Next step: Run training with: python3 train_model.py")
    else:
        print("❌ TESTS FAILED - Check implementation before training")
        sys.exit(1)