#!/usr/bin/env python3
"""
Test script for 1-second transformer training setup.
Validates that the training pipeline works correctly with mock 1-second data.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import os
import sys

# Add current directory to path to import our modules
sys.path.append('/media/server/SSD/crypto-one/crypto_one_ft/features/models_september')

from train_model_1s import CryptoSequenceDataset1s, TrainingManager1s, load_data_1s
from transformer_model import create_model


def create_mock_1s_data(n_sequences=100, seq_length=1800, n_features=5, n_mints=10):
    """
    Create mock 1-second sequence data for testing.
    
    Args:
        n_sequences: Number of sequences to generate
        seq_length: Length of each sequence (1800 = 30 minutes at 1-second resolution)
        n_features: Number of features per timestep (5 for 1-second data)
        n_mints: Number of unique token mints
    """
    print(f"Creating mock 1-second data: {n_sequences} sequences × {seq_length} timesteps × {n_features} features")
    
    # Create realistic 1-second sequences
    np.random.seed(42)
    
    # Generate sequences [N, T, F]
    X = np.zeros((n_sequences, seq_length, n_features), dtype=np.float64)
    
    for i in range(n_sequences):
        # Feature 0: price (with random walk + trend)
        base_price = np.random.uniform(0.001, 10.0)
        price_changes = np.random.normal(0, 0.0001, seq_length)
        price_trend = np.linspace(0, np.random.normal(0, 0.01), seq_length)
        X[i, :, 0] = base_price * np.exp(np.cumsum(price_changes) + price_trend)
        
        # Feature 1: volume_rate (exponential with bursts)
        base_volume = np.random.exponential(100, seq_length)
        # Add some volume bursts
        burst_times = np.random.choice(seq_length, size=seq_length//60, replace=False)
        base_volume[burst_times] *= np.random.uniform(2, 10, len(burst_times))
        X[i, :, 1] = base_volume
        
        # Feature 2: trade_intensity (Poisson-like)
        X[i, :, 2] = np.random.poisson(0.5, seq_length)  # 0.5 trades per second average
        
        # Feature 3: buy_sell_imbalance (bounded -1 to 1)
        imbalance = np.random.normal(0, 0.3, seq_length)
        X[i, :, 3] = np.clip(imbalance, -1.0, 1.0)
        
        # Feature 4: liquidity (forward-filled with occasional updates)
        liquidity_base = np.random.uniform(1000, 50000)
        liquidity_changes = np.random.choice([0, 1], seq_length, p=[0.95, 0.05])  # 5% change rate
        liquidity_values = liquidity_base * (1 + np.cumsum(liquidity_changes * np.random.normal(0, 0.02, seq_length)))
        X[i, :, 4] = np.maximum(liquidity_values, 100)  # Minimum liquidity
    
    # Generate attention weights [N, T]
    A = np.zeros((n_sequences, seq_length), dtype=np.float64)
    for i in range(n_sequences):
        # Exponential decay attention (recent timesteps more important)
        time_indices = np.arange(seq_length)
        attention = np.exp(-0.001 * (seq_length - 1 - time_indices))
        # Add some noise and normalize
        attention += np.random.normal(0, 0.01, seq_length)
        attention = np.maximum(attention, 0.01)  # Minimum attention
        A[i, :] = attention / attention.sum()
    
    # Generate metadata
    mint_names = [f"mint_{i:04d}" for i in range(n_mints)]
    timestamps = pd.date_range('2024-01-01', periods=n_sequences, freq='5min')
    
    metadata = pd.DataFrame({
        'mint': np.random.choice(mint_names, n_sequences),
        'timestamp': timestamps,
        'liquidity': np.random.uniform(1000, 50000, n_sequences),
        # Generate return targets for multiple horizons
        'return_1m': np.random.normal(0, 1, n_sequences),
        'return_5m': np.random.normal(0, 2, n_sequences),
        'return_15m': np.random.normal(0, 3, n_sequences),
        'return_25m': np.random.normal(0, 4, n_sequences),
        # Generate hazard event indices (0 = censor, 1-30 = event at minute t)
        'hazard_event_index_30m': np.random.choice(range(31), n_sequences, p=[0.7] + [0.01] * 30)
    })
    
    print(f"✓ Mock data created: X{X.shape}, A{A.shape}, metadata={len(metadata)}")
    return X, A, metadata


def test_dataset_creation():
    """Test that the dataset can be created and accessed correctly"""
    print("\n" + "="*50)
    print("TESTING DATASET CREATION")
    print("="*50)
    
    X, A, M = create_mock_1s_data(n_sequences=50, seq_length=600, n_features=5)  # 10-minute sequences for testing
    
    # Create dataset
    dataset = CryptoSequenceDataset1s(X, A, M, split='test', create_ranking=True)
    
    # Test getting an item
    item = dataset[0]
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Item keys: {list(item.keys())}")
    print(f"Sequence shape: {item['sequence'].shape}")
    print(f"Attention weights shape: {item['attention_weights'].shape}")
    print(f"Targets keys: {list(item['targets'].keys())}")
    
    # Check ROI targets
    if hasattr(dataset, 'roi_targets'):
        print(f"ROI targets available: {list(dataset.roi_targets.keys())}")
    else:
        print("No ROI targets found")
    
    print("✓ Dataset creation test passed")
    return dataset


def test_model_creation():
    """Test that the 1-second model can be created and runs a forward pass"""
    print("\n" + "="*50)
    print("TESTING MODEL CREATION")
    print("="*50)
    
    # Create small model for testing
    model = create_model(
        input_dim=5,
        hidden_dim=32,        # Smaller for testing
        num_layers=2,         # Fewer layers for testing
        num_heads=2,          # Fewer heads for testing
        num_groups=4,         # Fewer groups for testing
        hazard_horizon=30,
        use_checkpointing=False,  # Disable for testing
        max_sequence_length=600   # 10 minutes for testing
    )
    
    # Test forward pass
    B, T, F = 2, 600, 5
    x = torch.randn(B, T, F, dtype=torch.float64)
    attention_weights = torch.randn(B, T, dtype=torch.float64).softmax(dim=1)
    token_ids = torch.tensor([1, 2], dtype=torch.long)
    
    print(f"Testing forward pass with input: {x.shape}")
    
    with torch.no_grad():
        output = model(x, attention_weights=attention_weights, token_ids=token_ids)
    
    print(f"Output keys: {list(output.keys())}")
    print(f"Predictions keys: {list(output['predictions'].keys())}")
    print(f"Hidden states shape: {output['hidden_states'].shape}")
    
    # Check ROI predictions
    roi_keys = [k for k in output['predictions'].keys() if k.startswith('roi_')]
    print(f"ROI prediction keys: {roi_keys}")
    
    print("✓ Model creation and forward pass test passed")
    return model


def test_training_setup():
    """Test that the training manager can be created and run a few steps"""
    print("\n" + "="*50)
    print("TESTING TRAINING SETUP")
    print("="*50)
    
    # Create mock data
    X, A, M = create_mock_1s_data(n_sequences=20, seq_length=300, n_features=5)  # 5-minute sequences for fast testing
    
    # Create dataset
    dataset = CryptoSequenceDataset1s(X, A, M, split='train', create_ranking=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False)
    
    # Create model
    model = create_model(
        input_dim=5,
        hidden_dim=16,        # Very small for testing
        num_layers=1,         # Single layer
        num_heads=2,          # Few heads
        num_groups=2,         # Few groups
        hazard_horizon=30,
        use_checkpointing=False,  # Disable for testing
        max_sequence_length=300
    )
    
    # Create training manager
    device = torch.device('cpu')  # Use CPU for testing
    trainer = TrainingManager1s(
        model, 
        dataloader, 
        dataloader,  # Use same for train/val in test
        device=device,
        lr=1e-4,
        use_roi_training=True,
        gradient_accumulation_steps=1,
        use_mixed_precision=False
    )
    
    print("Testing single training step...")
    
    # Test single epoch (should not crash)
    try:
        loss, _ = trainer.train_epoch(0)
        print(f"Training step completed, loss: {loss:.4f}")
        
        # Test validation
        val_loss, metrics = trainer.validate()
        print(f"Validation completed, loss: {val_loss:.4f}")
        print(f"Validation metrics: {list(metrics.keys())}")
        
        print("✓ Training setup test passed")
        return True
        
    except Exception as e:
        print(f"✗ Training setup test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_loading():
    """Test the data loading function with mock files"""
    print("\n" + "="*50)
    print("TESTING DATA LOADING")
    print("="*50)
    
    # Create temporary directory and mock files
    with tempfile.TemporaryDirectory() as temp_dir:
        # Change to temp directory
        old_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create mock 1-second data files
            X, A, M = create_mock_1s_data(n_sequences=30, seq_length=1800, n_features=5)
            
            # Save mock files
            np.save('sequences_1s.npy', X)
            np.save('attention_weights_1s.npy', A) 
            M.to_parquet('sequence_metadata_1s.parquet')
            
            print("Mock files created, testing load_data_1s()...")
            
            # Test loading
            X_loaded, A_loaded, M_loaded = load_data_1s()
            
            print(f"Loaded data shapes: X{X_loaded.shape}, A{A_loaded.shape}, M={len(M_loaded)}")
            
            # Validate shapes
            assert X_loaded.shape == X.shape, f"X shape mismatch: {X_loaded.shape} vs {X.shape}"
            assert A_loaded.shape == A.shape, f"A shape mismatch: {A_loaded.shape} vs {A.shape}"
            assert len(M_loaded) == len(M), f"Metadata length mismatch: {len(M_loaded)} vs {len(M)}"
            assert X_loaded.shape[2] == 5, f"Expected 5 features, got {X_loaded.shape[2]}"
            
            print("✓ Data loading test passed")
            return True
            
        except Exception as e:
            print(f"✗ Data loading test failed: {e}")
            import traceback
            traceback.print_exc()
            return False
        finally:
            os.chdir(old_cwd)


def run_all_tests():
    """Run all tests and report results"""
    print("🧪 TESTING 1-SECOND TRANSFORMER TRAINING SETUP")
    print("=" * 70)
    
    tests = [
        ("Dataset Creation", test_dataset_creation),
        ("Model Creation", test_model_creation),
        ("Data Loading", test_data_loading),
        ("Training Setup", test_training_setup),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            success = result is not False  # Some tests return objects, others return bool
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*70)
    print("TEST RESULTS SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{test_name:20s} : {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The 1-second training setup is ready.")
        return True
    else:
        print(f"⚠️  {total-passed} test(s) failed. Please review the errors above.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)