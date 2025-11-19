#!/usr/bin/env python3
"""
Complete end-to-end test of the 1-second granularity pipeline.
Tests feature builder → transformer model → training pipeline integration.
"""

import numpy as np
import torch
import pandas as pd
from pathlib import Path
import sys
import subprocess
import time

def test_feature_builder_1s():
    """Test the 1-second feature builder."""
    print("=== Testing 1-Second Feature Builder ===")
    
    # Check if feature builder exists
    feature_builder_path = Path("feature_builder_1s.py")
    if not feature_builder_path.exists():
        print("❌ feature_builder_1s.py not found")
        return False
    
    # Check if data source exists
    data_path = Path("../dataset_september/token_metrics.parquet")
    if not data_path.exists():
        print("❌ Source data not found at ../dataset_september/token_metrics.parquet")
        return False
    
    print("✓ Feature builder script found")
    print("✓ Source data found")
    
    # Test import
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("feature_builder_1s", feature_builder_path)
        fb_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fb_module)
        print("✓ Feature builder imports successfully")
    except Exception as e:
        print(f"❌ Feature builder import failed: {e}")
        return False
    
    return True

def test_transformer_1s():
    """Test the updated transformer model."""
    print("\n=== Testing 1-Second Transformer Model ===")
    
    try:
        # Import the updated model
        from transformer_model import BuySignalTransformer
        
        # Test model creation with 1-second parameters
        model = BuySignalTransformer(
            input_dim=5,  # 5 features per second
            hidden_dim=32,
            num_layers=2,
            num_heads=2,
            use_double_precision=True,
            target_horizons=[1, 5, 15, 25]
        )
        
        print(f"✓ Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Test forward pass with 1-second data
        batch_size = 2
        seq_len = 1800  # 30 minutes * 60 seconds
        input_dim = 5
        
        # Create realistic 1-second test data
        test_input = torch.randn(batch_size, seq_len, input_dim, dtype=torch.float64)
        test_attention = torch.rand(batch_size, seq_len, dtype=torch.float64) * 0.5 + 0.5
        
        model.eval()
        with torch.no_grad():
            outputs = model(test_input, attention_weights=test_attention)
        
        print(f"✓ Forward pass successful with input shape {test_input.shape}")
        print(f"✓ Output contains {len(outputs)} prediction types")
        
        # Check output dtypes
        all_float64 = all(
            tensor.dtype == torch.float64 
            for tensor in outputs.values() 
            if isinstance(tensor, torch.Tensor)
        )
        
        if all_float64:
            print("✓ All outputs maintain double precision")
        else:
            print("❌ Some outputs lost double precision")
            return False
            
    except Exception as e:
        print(f"❌ Transformer test failed: {e}")
        return False
    
    return True

def test_training_pipeline_1s():
    """Test the training pipeline components."""
    print("\n=== Testing 1-Second Training Pipeline ===")
    
    # Check if training script exists
    train_path = Path("train_model_1s.py")
    if not train_path.exists():
        print("❌ train_model_1s.py not found")
        return False
    
    try:
        # Test import of training components
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_model_1s", train_path)
        train_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_module)
        
        print("✓ Training script imports successfully")
        
        # Test dataset creation with mock 1-second data
        mock_sequences = np.random.randn(100, 1800, 5).astype(np.float64)
        mock_attention = np.random.rand(100, 1800).astype(np.float64)
        mock_metadata = pd.DataFrame({
            'mint': ['test_mint'] * 100,
            'timestamp': pd.date_range('2025-01-01', periods=100, freq='30min'),
            'hazard_event_index_30m': np.random.choice(range(0, 31), 100),  # 0=censor, 1-30=event times
            'actual_roi_10m': np.random.randn(100) * 10,
            'should_enter': np.random.choice([0, 1], 100),
            'entry_quality': np.random.rand(100),
            'return_1m': np.random.randn(100) * 2,
            'return_5m': np.random.randn(100) * 5,
            'return_10m': np.random.randn(100) * 8,
            'return_15m': np.random.randn(100) * 12,
            'return_25m': np.random.randn(100) * 15
        })
        
        dataset = train_module.CryptoSequenceDataset1s(
            mock_sequences, mock_attention, mock_metadata, 
            split='train', create_ranking=True, hazard_horizon=30
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Test data loading
        sample = dataset[0]
        expected_seq_shape = (1800, 5)  # 30 minutes * 60 seconds, 5 features
        
        if sample['sequence'].shape == expected_seq_shape:
            print(f"✓ Sample has correct shape {expected_seq_shape}")
        else:
            print(f"❌ Sample has wrong shape {sample['sequence'].shape}, expected {expected_seq_shape}")
            return False
            
        if sample['sequence'].dtype == torch.float64:
            print("✓ Sample maintains double precision")
        else:
            print("❌ Sample lost double precision")
            return False
            
    except Exception as e:
        print(f"❌ Training pipeline test failed: {e}")
        return False
    
    return True

def test_memory_efficiency():
    """Test memory efficiency with 1-second sequences."""
    print("\n=== Testing Memory Efficiency ===")
    
    try:
        import psutil
        import torch.cuda
        
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Test with realistic batch size
        from transformer_model import BuySignalTransformer
        
        model = BuySignalTransformer(
            input_dim=5,
            hidden_dim=32,
            num_layers=2,
            num_heads=2,
            use_double_precision=True
        )
        
        # Test batch processing
        batch_size = 4  # Small batch size for 1-second data
        seq_len = 1800
        
        test_batch = torch.randn(batch_size, seq_len, 5, dtype=torch.float64)
        
        model.eval()
        with torch.no_grad():
            outputs = model(test_batch)
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_used = final_memory - initial_memory
        
        print(f"✓ Memory usage: {memory_used:.1f} MB for batch size {batch_size}")
        
        if memory_used < 1000:  # Less than 1GB for reasonable batch
            print("✓ Memory usage is acceptable")
        else:
            print(f"⚠️  High memory usage: {memory_used:.1f} MB")
        
        # Test GPU memory if available
        if torch.cuda.is_available():
            model_gpu = model.cuda()
            test_batch_gpu = test_batch.cuda()
            
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            with torch.no_grad():
                outputs_gpu = model_gpu(test_batch_gpu)
            
            gpu_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
            print(f"✓ GPU memory usage: {gpu_memory:.1f} MB")
            
            torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"❌ Memory efficiency test failed: {e}")
        return False
    
    return True

def test_data_pipeline_integration():
    """Test that generated data has the correct format for training."""
    print("\n=== Testing Data Pipeline Integration ===")
    
    # Check if 1-second data files exist
    seq_path = Path("sequences_1s.npy")
    att_path = Path("attention_weights_1s.npy")
    meta_path = Path("sequence_metadata_1s.parquet")
    
    if seq_path.exists() and att_path.exists() and meta_path.exists():
        print("✓ Found existing 1-second data files")
        
        try:
            X = np.load(seq_path)
            A = np.load(att_path)
            M = pd.read_parquet(meta_path)
            
            print(f"✓ Sequences shape: {X.shape}")
            print(f"✓ Attention shape: {A.shape}")
            print(f"✓ Metadata shape: {M.shape}")
            
            # Validate shapes
            expected_features = 5
            expected_time_per_sequence = 1800  # 30 minutes * 60 seconds
            
            if X.ndim == 3 and X.shape[2] == expected_features:
                print(f"✓ Sequences have correct feature dimension: {X.shape[2]}")
            else:
                print(f"❌ Wrong feature dimension: {X.shape[2]}, expected {expected_features}")
                return False
            
            if X.shape[1] == expected_time_per_sequence:
                print(f"✓ Sequences have correct time dimension: {X.shape[1]}")
            else:
                print(f"⚠️  Time dimension: {X.shape[1]}, expected {expected_time_per_sequence}")
            
            if X.dtype == np.float64:
                print("✓ Sequences maintain double precision")
            else:
                print(f"❌ Sequences have wrong dtype: {X.dtype}")
                return False
                
        except Exception as e:
            print(f"❌ Data validation failed: {e}")
            return False
    else:
        print("⚠️  1-second data files not found - run feature_builder_1s.py first")
        print("   This is expected if you haven't generated the data yet")
    
    return True

def main():
    """Run complete 1-second pipeline test."""
    print("🚀 COMPLETE 1-SECOND GRANULARITY PIPELINE TEST")
    print("=" * 60)
    print("This test validates the entire 1-second trading model pipeline:")
    print("• Feature builder creates 1-second sequences")
    print("• Transformer handles long sequences efficiently")
    print("• Training pipeline works with new data format")
    print("• Memory usage is acceptable")
    print()
    
    tests = [
        ("Feature Builder", test_feature_builder_1s),
        ("Transformer Model", test_transformer_1s),
        ("Training Pipeline", test_training_pipeline_1s),
        ("Memory Efficiency", test_memory_efficiency),
        ("Data Integration", test_data_pipeline_integration)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} test failed\n")
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}\n")
    
    print("=" * 60)
    print(f"📊 FINAL RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED!")
        print("✅ The 1-second granularity pipeline is ready for use")
        print()
        print("🚀 Next steps:")
        print("1. Generate 1-second data: python3 feature_builder_1s.py --src data.parquet")
        print("2. Train the model: python3 train_model_1s.py")
        print("3. The model will learn from 60x more temporal detail!")
    else:
        print("❌ Some tests failed - please check the issues above")
        print("⚠️  The pipeline may not work correctly until all tests pass")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)