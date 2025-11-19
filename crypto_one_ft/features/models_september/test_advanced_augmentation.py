#!/usr/bin/env python3
"""
Test the advanced configurable data augmentation system
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append('.')

def test_configuration_loading():
    """Test that configuration files load correctly"""
    print("🔧 Testing Configuration Loading...")
    
    try:
        from augmentation_config import ACTIVE_CONFIG, AugmentationConfig, ConservativeConfig, AggressiveConfig
        
        print(f"✅ Active config: {ACTIVE_CONFIG.__name__}")
        ACTIVE_CONFIG.print_config()
        
        # Test different configs
        configs = [
            ("Default", AugmentationConfig),
            ("Conservative", ConservativeConfig),
            ("Aggressive", AggressiveConfig)
        ]
        
        for name, config in configs:
            print(f"\n📋 {name} Config Test:")
            print(f"  Positive ratio: {config.TARGET_POSITIVE_RATIO}")
            print(f"  Augmentation factor: {config.AUGMENTATION_FACTOR}")
            print(f"  Positive levels: {len(config.POSITIVE_AUGMENT_LEVELS)} variations")
            print(f"  Negative levels: {len(config.NEGATIVE_AUGMENT_LEVELS)} variations")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_advanced_augmentation():
    """Test the advanced augmentation with both positive and negative examples"""
    print("\n🧪 Testing Advanced Data Augmentation...")
    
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
        from augmentation_config import ACTIVE_CONFIG
        
        # Show what we're testing
        print(f"\n📊 Testing with {ACTIVE_CONFIG.__name__}:")
        ACTIVE_CONFIG.print_config()
        
        # Create training dataset (this should trigger advanced augmentation)
        print("\n📈 Creating training dataset with advanced augmentation...")
        train_dataset = CryptoSequenceDataset(X, A, M, split='train', create_ranking=True, hazard_horizon=30)
        
        # Check results
        original_size = len(M)
        augmented_size = len(train_dataset)
        
        print(f"\n📊 Advanced Augmentation Results:")
        print(f"  Original size: {original_size}")
        print(f"  Augmented size: {augmented_size}")
        print(f"  Added examples: {augmented_size - original_size}")
        print(f"  Size multiplier: {augmented_size / original_size:.1f}x")
        
        # Check target achievement
        target_size = int(original_size * ACTIVE_CONFIG.AUGMENTATION_FACTOR)
        size_achievement = abs(augmented_size - target_size) / target_size
        
        print(f"  Target size: {target_size}")
        print(f"  Size accuracy: {(1-size_achievement)*100:.1f}% ({'✅' if size_achievement < 0.05 else '⚠️'})")
        
        # Check class balance
        if hasattr(train_dataset, 'roi_targets') and 'should_enter' in train_dataset.roi_targets:
            should_enter = train_dataset.roi_targets['should_enter']
            positive_count = int(should_enter.sum())
            negative_count = len(should_enter) - positive_count
            positive_rate = positive_count / len(should_enter)
            negative_rate = negative_count / len(should_enter)
            
            print(f"\n⚖️ Final Class Balance:")
            print(f"  Positive examples: {positive_count}/{len(should_enter)} ({positive_rate*100:.1f}%)")
            print(f"  Negative examples: {negative_count}/{len(should_enter)} ({negative_rate*100:.1f}%)")
            
            # Check against targets
            pos_error = abs(positive_rate - ACTIVE_CONFIG.TARGET_POSITIVE_RATIO)
            neg_error = abs(negative_rate - ACTIVE_CONFIG.TARGET_NEGATIVE_RATIO)
            
            print(f"  Target positive: {ACTIVE_CONFIG.TARGET_POSITIVE_RATIO*100:.1f}% (error: {pos_error*100:.1f}pp)")
            print(f"  Target negative: {ACTIVE_CONFIG.TARGET_NEGATIVE_RATIO*100:.1f}% (error: {neg_error*100:.1f}pp)")
            
            # Overall success check
            balance_success = pos_error < 0.05 and neg_error < 0.05
            size_success = size_achievement < 0.05
            
            if balance_success and size_success:
                print("\n🎉 ADVANCED AUGMENTATION SUCCESS!")
                print("✅ Target ratios achieved")
                print("✅ Target dataset size achieved") 
                print("✅ Both positive and negative augmentation working")
                return True
            else:
                print("\n❌ ADVANCED AUGMENTATION FAILED")
                if not balance_success:
                    print("❌ Class balance not achieved")
                if not size_success:
                    print("❌ Dataset size target missed")
                return False
            
        else:
            print("❌ Could not find ROI targets to check balance")
            return False
            
    except Exception as e:
        print(f"❌ Error testing advanced augmentation: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_different_configs():
    """Test multiple configurations to ensure flexibility"""
    print("\n🔄 Testing Different Configuration Settings...")
    
    try:
        from augmentation_config import ConservativeConfig, AggressiveConfig
        from train_model import CryptoSequenceDataset
        import importlib
        import augmentation_config
        
        X = np.load('model_features.npy')
        A = np.load('model_attention.npy') 
        M = pd.read_parquet('model_metadata.parquet')
        
        # Test Conservative Config
        print("\n🐌 Testing Conservative Config...")
        augmentation_config.ACTIVE_CONFIG = ConservativeConfig
        importlib.reload(augmentation_config)
        
        # Create small test dataset
        test_X = X[:1000]  # Use subset for faster testing
        test_A = A[:1000]
        test_M = M.iloc[:1000].copy()
        
        conservative_dataset = CryptoSequenceDataset(test_X, test_A, test_M, split='train')
        cons_multiplier = len(conservative_dataset) / len(test_M)
        
        print(f"Conservative: {len(test_M)} -> {len(conservative_dataset)} ({cons_multiplier:.1f}x)")
        
        # Test Aggressive Config
        print("\n🚀 Testing Aggressive Config...")
        augmentation_config.ACTIVE_CONFIG = AggressiveConfig
        importlib.reload(augmentation_config)
        
        aggressive_dataset = CryptoSequenceDataset(test_X, test_A, test_M, split='train')
        agg_multiplier = len(aggressive_dataset) / len(test_M)
        
        print(f"Aggressive: {len(test_M)} -> {len(aggressive_dataset)} ({agg_multiplier:.1f}x)")
        
        # Verify different results
        if cons_multiplier < agg_multiplier:
            print("✅ Configuration flexibility working - different configs produce different results")
            return True
        else:
            print("❌ Configuration flexibility failed - configs produce same results")
            return False
            
    except Exception as e:
        print(f"❌ Error testing different configs: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_config_showcase():
    """Show all available configurations"""
    print("\n🎨 Available Configuration Showcase:")
    print("=" * 70)
    
    try:
        from augmentation_config import AugmentationConfig, ConservativeConfig, AggressiveConfig, ExperimentalConfig
        
        configs = [
            ("🎯 DEFAULT", AugmentationConfig),
            ("🐌 CONSERVATIVE", ConservativeConfig),
            ("🚀 AGGRESSIVE", AggressiveConfig), 
            ("🧪 EXPERIMENTAL", ExperimentalConfig)
        ]
        
        for name, config in configs:
            print(f"\n{name}:")
            print(f"  Dataset multiplier: {config.AUGMENTATION_FACTOR}x")
            print(f"  Target ratios: {config.TARGET_POSITIVE_RATIO*100:.0f}%/{config.TARGET_NEGATIVE_RATIO*100:.0f}%")
            print(f"  Positive variations: {len(config.POSITIVE_AUGMENT_LEVELS)}")
            print(f"  Negative variations: {len(config.NEGATIVE_AUGMENT_LEVELS)}")
            print(f"  Pos range: {min(config.POSITIVE_AUGMENT_LEVELS)*100:.3f}% to {max(config.POSITIVE_AUGMENT_LEVELS)*100:.2f}%")
            print(f"  Neg range: {max(config.NEGATIVE_AUGMENT_LEVELS)*100:.3f}% to {min(config.NEGATIVE_AUGMENT_LEVELS)*100:.2f}%")
            
        print(f"\n💡 To switch configs, edit augmentation_config.py:")
        print(f"   ACTIVE_CONFIG = ConservativeConfig  # or AggressiveConfig, etc.")
        
    except Exception as e:
        print(f"❌ Error in config showcase: {e}")

if __name__ == "__main__":
    print("🚀 Advanced Data Augmentation Test Suite")
    print("=" * 60)
    
    # Run all tests
    tests = [
        ("Configuration Loading", test_configuration_loading),
        ("Advanced Augmentation", test_advanced_augmentation),
        ("Different Configs", test_different_configs),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        print(f"🧪 {test_name}")
        print('='*60)
        results.append(test_func())
    
    # Configuration showcase
    run_config_showcase()
    
    # Overall result
    print("\n" + "=" * 60)
    print("📊 FINAL RESULTS")
    print("=" * 60)
    
    for i, (test_name, _) in enumerate(tests):
        status = "✅ PASS" if results[i] else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    if all(results):
        print("\n🎉 ALL TESTS PASSED!")
        print("📈 Advanced augmentation system ready for training")
        print("💡 Next: python3 train_model.py")
    else:
        print("\n❌ SOME TESTS FAILED")
        print("🔧 Check implementation before training")
        sys.exit(1)