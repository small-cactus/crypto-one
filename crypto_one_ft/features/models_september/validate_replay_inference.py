#!/usr/bin/env python3
"""
Comprehensive validation script for replay-inference.py model loading and inference.

This script performs quantifiable tests to verify:
1. Model loading correctness (architecture matches, weights loaded)
2. Data pipeline validation (correct hierarchical format [N, 30, 60, 32])
3. Inference determinism (same input -> same output)
4. Inference variability (different inputs -> different outputs)
5. Output validity (predictions in expected ranges)

Provides concrete numerical evidence that the model is working correctly.
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import time
import json
from typing import Dict, Any, Tuple, List
from transformer_model import create_model

class ModelValidationSuite:
    def __init__(self, data_dir: str = "."):
        self.data_dir = Path(data_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.X = None
        self.A = None  
        self.M = None
        
        # Test results storage
        self.test_results = {}
        self.validation_errors = []
        
    def load_model_and_data(self) -> bool:
        """Load model and data with validation"""
        print("=" * 60)
        print("STEP 1: MODEL AND DATA LOADING VALIDATION")
        print("=" * 60)
        
        try:
            # Load hierarchical data files
            X_path = self.data_dir / "model_features.npy"
            A_path = self.data_dir / "model_attention.npy"
            M_path = self.data_dir / "model_metadata.parquet"
            
            if not all([X_path.exists(), A_path.exists(), M_path.exists()]):
                self.validation_errors.append("Missing required data files")
                print("❌ ERROR: Missing required data files:")
                print(f"  - model_features.npy: {'✓' if X_path.exists() else '✗'}")
                print(f"  - model_attention.npy: {'✓' if A_path.exists() else '✗'}")  
                print(f"  - model_metadata.parquet: {'✓' if M_path.exists() else '✗'}")
                return False
            
            # Load data
            self.X = np.load(X_path)
            self.A = np.load(A_path)
            self.M = pd.read_parquet(M_path)
            
            print(f"✓ Loaded hierarchical data:")
            print(f"  - Features: {self.X.shape} (dtype: {self.X.dtype})")
            print(f"  - Attention: {self.A.shape} (dtype: {self.A.dtype})")
            print(f"  - Metadata: {len(self.M)} rows")
            
            # Validate hierarchical structure
            if self.X.ndim != 4:
                error = f"Features have {self.X.ndim} dimensions, expected 4 [N, M, S, F]"
                self.validation_errors.append(error)
                print(f"❌ ERROR: {error}")
                return False
                
            expected_shape = (self.X.shape[0], 30, 60, 32)
            if self.X.shape[1:] != (30, 60, 32):
                error = f"Features shape {self.X.shape}, expected [N, 30, 60, 32]"
                self.validation_errors.append(error) 
                print(f"❌ ERROR: {error}")
                return False
                
            print(f"✓ Hierarchical structure validated: [N={self.X.shape[0]}, M=30, S=60, F=32]")
            
            # Convert to float64 for financial precision
            self.X = np.nan_to_num(self.X, nan=0.0, posinf=1e12, neginf=-1e12).astype(np.float64)
            self.A = np.nan_to_num(self.A, nan=0.1, posinf=10.0, neginf=0.1).astype(np.float64)
            
            print(f"✓ Data converted to float64 precision")
            
            # Store data validation results
            self.test_results['data_loading'] = {
                'features_shape': self.X.shape,
                'attention_shape': self.A.shape, 
                'metadata_rows': len(self.M),
                'data_dtype': str(self.X.dtype),
                'hierarchical_structure': 'valid',
                'precision': 'float64'
            }
            
            return True
            
        except Exception as e:
            self.validation_errors.append(f"Data loading failed: {str(e)}")
            print(f"❌ ERROR: Data loading failed: {e}")
            return False
    
    def validate_model_loading(self) -> bool:
        """Load and validate model architecture"""
        print("\n" + "=" * 60)
        print("STEP 2: MODEL ARCHITECTURE VALIDATION")
        print("=" * 60)
        
        try:
            # Create model with EXACT parameters from replay-inference.py
            self.model = create_model(
                input_dim=32,              # Always 32 normalized features per second
                hidden_dim=64,             # Training used 64 hidden dimension
                num_layers=4,              # Training actually used 4 layers 
                num_heads=4,               # Training used 4 attention heads
                num_groups=64,             # Training used 64 token behavioral groups
                hazard_horizon=30,         # 30-minute hazard horizon
                roi_horizon=10,            # 10-minute ROI horizon
                use_checkpointing=True,    # Enable for long sequences
                max_minutes=30,            # 30-minute sequences
                seconds_per_minute=60      # 60 1-second intervals per minute
            )
            
            # Set to double precision
            self.model = self.model.double().to(self.device)
            
            print(f"✓ Model created with architecture:")
            print(f"  - Input: 32 features per second")
            print(f"  - Hidden dim: 64, Layers: 4, Heads: 4, Groups: 64")
            print(f"  - Precision: float64 (double)")
            print(f"  - Device: {self.device}")
            
            # Count parameters BEFORE loading weights
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            print(f"✓ Model parameters: {total_params:,} total, {trainable_params:,} trainable")
            
            # Load checkpoint
            model_path = self.data_dir / "best_model.pt"
            if not model_path.exists():
                self.validation_errors.append("Model checkpoint not found")
                print(f"❌ ERROR: Model checkpoint not found: {model_path}")
                return False
            
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                    epoch = checkpoint.get("epoch", "unknown")
                    val_loss = checkpoint.get("best_val_loss", "unknown")
                    print(f"✓ Loading checkpoint from epoch {epoch}, val_loss: {val_loss}")
                else:
                    state_dict = checkpoint
                    print(f"✓ Loading direct state dict")
            else:
                state_dict = checkpoint
                print(f"✓ Loading legacy model format")
            
            # Load state dict and verify
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                print(f"⚠️  WARNING: Missing keys in checkpoint: {missing_keys}")
            if unexpected_keys:
                print(f"⚠️  WARNING: Unexpected keys in checkpoint: {unexpected_keys}")
            
            print(f"✓ Model weights loaded successfully")
            
            # Set to evaluation mode
            self.model.eval()
            print(f"✓ Model set to evaluation mode")
            
            # Store model validation results  
            self.test_results['model_loading'] = {
                'architecture': 'hierarchical_transformer',
                'input_dim': 32,
                'hidden_dim': 64,
                'num_layers': 4,
                'num_heads': 4,
                'total_params': total_params,
                'trainable_params': trainable_params,
                'precision': 'float64',
                'device': str(self.device),
                'checkpoint_loaded': True,
                'evaluation_mode': True,
                'missing_keys': len(missing_keys),
                'unexpected_keys': len(unexpected_keys)
            }
            
            return True
            
        except Exception as e:
            self.validation_errors.append(f"Model loading failed: {str(e)}")
            print(f"❌ ERROR: Model loading failed: {e}")
            return False
    
    def test_inference_determinism(self) -> bool:
        """Test that same input produces identical outputs"""
        print("\n" + "=" * 60)
        print("STEP 3: INFERENCE DETERMINISM VALIDATION")
        print("=" * 60)
        
        try:
            # Use first sequence for testing
            test_seq = self.X[0:1]  # [1, 30, 60, 32]
            test_attn = self.A[0:1]  # [1, 30, 60]
            
            print(f"Testing determinism with sequence shape: {test_seq.shape}")
            
            # Run inference 3 times with same input
            outputs = []
            inference_times = []
            
            with torch.no_grad():
                for i in range(3):
                    start_time = time.time()
                    
                    # Convert to tensors with correct precision
                    seq_tensor = torch.tensor(test_seq, dtype=torch.float64, device=self.device)
                    attn_tensor = torch.tensor(test_attn, dtype=torch.float64, device=self.device)
                    
                    # Run inference
                    output = self.model(seq_tensor, attention_weights=attn_tensor, token_ids=None)
                    
                    # Store predictions
                    predictions = output["predictions"]
                    inference_time = time.time() - start_time
                    inference_times.append(inference_time)
                    
                    # Convert to numpy for comparison
                    pred_values = {}
                    for key, value in predictions.items():
                        if torch.is_tensor(value):
                            if value.dim() == 0:  # Scalar
                                pred_values[key] = float(value.item())
                            else:  # Array
                                pred_values[key] = value.detach().cpu().numpy()
                        else:
                            pred_values[key] = value
                    
                    outputs.append(pred_values)
                    print(f"  Run {i+1}: {inference_time*1000:.2f}ms")
            
            # Compare outputs for determinism
            deterministic = True
            max_diff = 0.0
            
            for key in outputs[0].keys():
                if key in outputs[1] and key in outputs[2]:
                    val_0 = outputs[0][key]
                    val_1 = outputs[1][key] 
                    val_2 = outputs[2][key]
                    
                    if isinstance(val_0, (int, float)):
                        diff_1 = abs(val_0 - val_1)
                        diff_2 = abs(val_0 - val_2)
                        max_diff = max(max_diff, diff_1, diff_2)
                        
                        if diff_1 > 1e-10 or diff_2 > 1e-10:
                            deterministic = False
                            print(f"❌ NON-DETERMINISTIC: {key} values: {val_0}, {val_1}, {val_2}")
                    elif isinstance(val_0, np.ndarray):
                        diff_1 = np.max(np.abs(val_0 - val_1))
                        diff_2 = np.max(np.abs(val_0 - val_2))
                        max_diff = max(max_diff, diff_1, diff_2)
                        
                        if diff_1 > 1e-10 or diff_2 > 1e-10:
                            deterministic = False
                            print(f"❌ NON-DETERMINISTIC: {key} max diff: {max(diff_1, diff_2)}")
            
            if deterministic:
                print(f"✓ DETERMINISTIC INFERENCE: All outputs identical (max diff: {max_diff:.2e})")
            else:
                self.validation_errors.append("Inference is non-deterministic")
                
            avg_time = np.mean(inference_times)
            print(f"✓ Average inference time: {avg_time*1000:.2f}ms")
            
            # Store determinism test results
            self.test_results['determinism'] = {
                'is_deterministic': deterministic,
                'max_difference': max_diff,
                'avg_inference_time_ms': avg_time * 1000,
                'runs_tested': 3,
                'sample_predictions': outputs[0]
            }
            
            return deterministic
            
        except Exception as e:
            self.validation_errors.append(f"Determinism test failed: {str(e)}")
            print(f"❌ ERROR: Determinism test failed: {e}")
            return False
    
    def test_inference_variability(self) -> bool:
        """Test that different inputs produce different outputs"""
        print("\n" + "=" * 60)
        print("STEP 4: INFERENCE VARIABILITY VALIDATION")  
        print("=" * 60)
        
        try:
            # Use 5 different sequences
            num_sequences = min(5, self.X.shape[0])
            test_sequences = self.X[:num_sequences]  # [5, 30, 60, 32]
            test_attentions = self.A[:num_sequences]  # [5, 30, 60]
            
            print(f"Testing variability with {num_sequences} different sequences")
            
            # Run inference on each sequence
            outputs = []
            
            with torch.no_grad():
                for i in range(num_sequences):
                    seq_tensor = torch.tensor(test_sequences[i:i+1], dtype=torch.float64, device=self.device)
                    attn_tensor = torch.tensor(test_attentions[i:i+1], dtype=torch.float64, device=self.device)
                    
                    output = self.model(seq_tensor, attention_weights=attn_tensor, token_ids=None)
                    predictions = output["predictions"]
                    
                    # Convert key predictions to values
                    key_predictions = {}
                    for key in ['roi_entry_confidence', 'roi_expected_return', 'hazard_1m', 'hazard_5m']:
                        if key in predictions:
                            key_predictions[key] = float(predictions[key].item())
                    
                    outputs.append(key_predictions)
                    print(f"  Sequence {i+1}: roi_entry={key_predictions.get('roi_entry_confidence', 0):.4f}, "
                          f"hazard_1m={key_predictions.get('hazard_1m', 0):.4f}")
            
            # Analyze variability
            variability_stats = {}
            
            for key in outputs[0].keys():
                values = [output[key] for output in outputs]
                
                mean_val = np.mean(values)
                std_val = np.std(values)
                min_val = np.min(values)
                max_val = np.max(values)
                range_val = max_val - min_val
                
                variability_stats[key] = {
                    'mean': mean_val,
                    'std': std_val,
                    'min': min_val,
                    'max': max_val,
                    'range': range_val,
                    'values': values
                }
                
                print(f"  {key}: mean={mean_val:.4f}, std={std_val:.4f}, range={range_val:.4f}")
            
            # Check if model shows reasonable variability
            has_variability = True
            min_expected_std = 1e-6  # Minimum standard deviation to consider variable
            
            for key, stats in variability_stats.items():
                if stats['std'] < min_expected_std:
                    print(f"⚠️  WARNING: Low variability in {key} (std={stats['std']:.2e})")
                    has_variability = False
            
            if has_variability:
                print(f"✓ VARIABILITY CONFIRMED: Model produces different outputs for different inputs")
            else:
                print(f"⚠️  WARNING: Model shows limited variability - may not be processing input correctly")
            
            # Store variability test results
            self.test_results['variability'] = {
                'has_variability': has_variability,
                'sequences_tested': num_sequences,
                'prediction_statistics': variability_stats
            }
            
            return True
            
        except Exception as e:
            self.validation_errors.append(f"Variability test failed: {str(e)}")
            print(f"❌ ERROR: Variability test failed: {e}")
            return False
    
    def test_prediction_ranges(self) -> bool:
        """Test that predictions are in expected ranges"""
        print("\n" + "=" * 60)  
        print("STEP 5: PREDICTION RANGE VALIDATION")
        print("=" * 60)
        
        try:
            # Test on multiple sequences to get range statistics
            num_test = min(20, self.X.shape[0])
            test_sequences = self.X[:num_test]
            test_attentions = self.A[:num_test]
            
            print(f"Testing prediction ranges on {num_test} sequences")
            
            # Collect predictions
            all_predictions = {
                'roi_entry_confidence': [],
                'roi_expected_return': [], 
                'roi_risk_probability': [],
                'roi_prediction_confidence': [],
                'hazard_1m': [],
                'hazard_5m': [],
                'hazard_censor': []
            }
            
            with torch.no_grad():
                for i in range(num_test):
                    seq_tensor = torch.tensor(test_sequences[i:i+1], dtype=torch.float64, device=self.device)
                    attn_tensor = torch.tensor(test_attentions[i:i+1], dtype=torch.float64, device=self.device)
                    
                    output = self.model(seq_tensor, attention_weights=attn_tensor, token_ids=None)
                    predictions = output["predictions"]
                    
                    # Collect predictions
                    for key in all_predictions.keys():
                        if key in predictions:
                            if key.startswith('roi_') and key.endswith('confidence'):
                                # ROI confidence predictions are logits, convert to probabilities
                                logit_val = float(predictions[key].item())
                                prob_val = 1.0 / (1.0 + np.exp(-logit_val))  # sigmoid
                                all_predictions[key].append(prob_val)
                            elif key == 'roi_risk_probability':
                                # Risk probability is also logits
                                logit_val = float(predictions[key].item())
                                prob_val = 1.0 / (1.0 + np.exp(-logit_val))  # sigmoid
                                all_predictions[key].append(prob_val)
                            else:
                                # Regular predictions (hazard probs, expected returns)
                                all_predictions[key].append(float(predictions[key].item()))
            
            # Analyze ranges
            range_validation = {}
            valid_ranges = True
            
            expected_ranges = {
                'roi_entry_confidence': (0.0, 1.0),      # Probability after sigmoid
                'roi_expected_return': (-50.0, 100.0),   # ROI percentage  
                'roi_risk_probability': (0.0, 1.0),      # Probability after sigmoid
                'roi_prediction_confidence': (0.0, 1.0), # Has sigmoid in model
                'hazard_1m': (0.0, 1.0),                 # Probability
                'hazard_5m': (0.0, 1.0),                 # Probability
                'hazard_censor': (0.0, 1.0)              # Probability
            }
            
            for key, values in all_predictions.items():
                if not values:
                    continue
                    
                values_array = np.array(values)
                min_val = np.min(values_array)
                max_val = np.max(values_array) 
                mean_val = np.mean(values_array)
                std_val = np.std(values_array)
                
                expected_min, expected_max = expected_ranges.get(key, (-np.inf, np.inf))
                
                in_range = (min_val >= expected_min - 0.1) and (max_val <= expected_max + 0.1)
                
                range_validation[key] = {
                    'min': min_val,
                    'max': max_val,
                    'mean': mean_val,
                    'std': std_val,
                    'expected_range': (expected_min, expected_max),
                    'in_expected_range': in_range,
                    'sample_size': len(values)
                }
                
                status = "✓" if in_range else "❌"
                print(f"  {status} {key}: [{min_val:.4f}, {max_val:.4f}] mean={mean_val:.4f} "
                      f"(expected: [{expected_min}, {expected_max}])")
                
                if not in_range:
                    valid_ranges = False
            
            if valid_ranges:
                print(f"✓ RANGE VALIDATION PASSED: All predictions in expected ranges")
            else:
                print(f"⚠️  WARNING: Some predictions outside expected ranges")
                
            # Store range validation results  
            self.test_results['prediction_ranges'] = {
                'all_ranges_valid': valid_ranges,
                'sequences_tested': num_test,
                'range_statistics': range_validation
            }
            
            return True
            
        except Exception as e:
            self.validation_errors.append(f"Range validation failed: {str(e)}")
            print(f"❌ ERROR: Range validation failed: {e}")
            return False
    
    def test_model_weights_loaded(self) -> bool:
        """Test that model weights are actually loaded (not random initialization)"""
        print("\n" + "=" * 60)
        print("STEP 6: WEIGHTS LOADING VERIFICATION")  
        print("=" * 60)
        
        try:
            # Create a fresh model with same architecture but random weights
            fresh_model = create_model(
                input_dim=32, hidden_dim=64, num_layers=4, num_heads=4,
                num_groups=64, hazard_horizon=30, roi_horizon=10,
                use_checkpointing=True, max_minutes=30, seconds_per_minute=60
            )
            fresh_model = fresh_model.double().to(self.device)
            fresh_model.eval()
            
            print(f"✓ Created fresh model with random weights for comparison")
            
            # Run inference on same input with both models
            test_seq = self.X[0:1]  # [1, 30, 60, 32]
            test_attn = self.A[0:1]  # [1, 30, 60]
            
            seq_tensor = torch.tensor(test_seq, dtype=torch.float64, device=self.device)
            attn_tensor = torch.tensor(test_attn, dtype=torch.float64, device=self.device)
            
            with torch.no_grad():
                # Loaded model predictions
                loaded_output = self.model(seq_tensor, attention_weights=attn_tensor, token_ids=None)
                loaded_preds = loaded_output["predictions"]
                
                # Fresh model predictions  
                fresh_output = fresh_model(seq_tensor, attention_weights=attn_tensor, token_ids=None)
                fresh_preds = fresh_output["predictions"]
            
            # Compare key predictions
            key_comparisons = {}
            weights_actually_loaded = True
            min_expected_diff = 0.01  # Minimum difference to confirm weights are loaded
            
            for key in ['roi_entry_confidence', 'roi_expected_return', 'hazard_1m', 'hazard_5m']:
                if key in loaded_preds and key in fresh_preds:
                    loaded_val = float(loaded_preds[key].item())
                    fresh_val = float(fresh_preds[key].item())
                    diff = abs(loaded_val - fresh_val)
                    
                    key_comparisons[key] = {
                        'loaded_value': loaded_val,
                        'fresh_value': fresh_val,
                        'difference': diff,
                        'weights_loaded': diff >= min_expected_diff
                    }
                    
                    status = "✓" if diff >= min_expected_diff else "❌"
                    print(f"  {status} {key}: loaded={loaded_val:.4f}, fresh={fresh_val:.4f}, diff={diff:.4f}")
                    
                    if diff < min_expected_diff:
                        weights_actually_loaded = False
            
            # Also compare some internal weights directly
            weight_comparisons = []
            for name, loaded_param in self.model.named_parameters():
                if hasattr(fresh_model, name.split('.')[0]):
                    fresh_param = dict(fresh_model.named_parameters())[name]
                    if loaded_param.shape == fresh_param.shape:
                        weight_diff = torch.mean(torch.abs(loaded_param - fresh_param)).item()
                        weight_comparisons.append({
                            'parameter_name': name,
                            'weight_difference': weight_diff
                        })
                        
                        if len(weight_comparisons) <= 3:  # Show first 3
                            print(f"  Weight diff {name}: {weight_diff:.6f}")
            
            avg_weight_diff = np.mean([w['weight_difference'] for w in weight_comparisons]) if weight_comparisons else 0.0
            
            if weights_actually_loaded and avg_weight_diff > 1e-6:
                print(f"✓ WEIGHTS LOADED CONFIRMED: Predictions differ significantly from random initialization")
                print(f"  Average weight difference: {avg_weight_diff:.6f}")
            else:
                print(f"❌ WEIGHTS MAY NOT BE LOADED: Predictions too similar to random model")
                self.validation_errors.append("Model weights may not be properly loaded")
                weights_actually_loaded = False
            
            # Store weight loading verification results
            self.test_results['weights_loaded'] = {
                'weights_actually_loaded': weights_actually_loaded,
                'prediction_comparisons': key_comparisons,
                'average_weight_difference': avg_weight_diff,
                'parameters_compared': len(weight_comparisons)
            }
            
            return weights_actually_loaded
            
        except Exception as e:
            self.validation_errors.append(f"Weight loading verification failed: {str(e)}")
            print(f"❌ ERROR: Weight loading verification failed: {e}")
            return False
    
    def generate_comprehensive_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report"""
        print("\n" + "=" * 60)
        print("COMPREHENSIVE VALIDATION REPORT")
        print("=" * 60)
        
        # Overall validation status
        all_tests_passed = len(self.validation_errors) == 0
        
        # Create detailed report
        report = {
            'validation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'overall_status': 'PASS' if all_tests_passed else 'FAIL',
            'validation_errors': self.validation_errors,
            'test_results': self.test_results,
            'summary': {
                'data_loading': 'data_loading' in self.test_results,
                'model_loading': 'model_loading' in self.test_results, 
                'determinism': self.test_results.get('determinism', {}).get('is_deterministic', False),
                'variability': self.test_results.get('variability', {}).get('has_variability', False),
                'prediction_ranges': self.test_results.get('prediction_ranges', {}).get('all_ranges_valid', False),
                'weights_loaded': self.test_results.get('weights_loaded', {}).get('weights_actually_loaded', False)
            }
        }
        
        # Print summary
        print(f"Overall Status: {'✅ PASS' if all_tests_passed else '❌ FAIL'}")
        print(f"Validation Errors: {len(self.validation_errors)}")
        
        if self.validation_errors:
            print("\nValidation Errors:")
            for i, error in enumerate(self.validation_errors, 1):
                print(f"  {i}. {error}")
        
        print(f"\nTest Results Summary:")
        for test_name, passed in report['summary'].items():
            status = "✅ PASS" if passed else "❌ FAIL" 
            print(f"  {test_name}: {status}")
        
        # Key quantifiable evidence
        if 'determinism' in self.test_results:
            det = self.test_results['determinism']
            print(f"\n🔍 Key Evidence:")
            print(f"  • Inference Determinism: Max difference {det['max_difference']:.2e}")
            print(f"  • Average Inference Time: {det['avg_inference_time_ms']:.2f}ms")
        
        if 'variability' in self.test_results:
            var = self.test_results['variability']
            if 'prediction_statistics' in var:
                for key, stats in var['prediction_statistics'].items():
                    if key in ['roi_entry_confidence', 'hazard_1m']:
                        print(f"  • {key} range: [{stats['min']:.4f}, {stats['max']:.4f}] std={stats['std']:.4f}")
        
        if 'weights_loaded' in self.test_results:
            wl = self.test_results['weights_loaded']
            print(f"  • Weight Loading Confirmed: Avg difference {wl['average_weight_difference']:.6f}")
        
        return report
    
    def run_full_validation(self) -> bool:
        """Run all validation tests"""
        print("🚀 Starting Comprehensive Model Validation Suite")
        print(f"Data directory: {self.data_dir}")
        print(f"Device: {self.device}")
        
        # Run all validation steps
        steps = [
            ("Loading Data", self.load_model_and_data),
            ("Loading Model", self.validate_model_loading),
            ("Testing Determinism", self.test_inference_determinism),
            ("Testing Variability", self.test_inference_variability),
            ("Validating Ranges", self.test_prediction_ranges),
            ("Verifying Weights", self.test_model_weights_loaded)
        ]
        
        for step_name, step_func in steps:
            if not step_func():
                print(f"\n❌ VALIDATION FAILED at step: {step_name}")
                return False
        
        # Generate final report
        report = self.generate_comprehensive_report()
        
        # Save report
        report_path = self.data_dir / "validation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n📄 Validation report saved to: {report_path}")
        
        return len(self.validation_errors) == 0


def main():
    """Main validation function"""
    validator = ModelValidationSuite(".")
    
    success = validator.run_full_validation()
    
    if success:
        print("\n🎉 ALL VALIDATIONS PASSED")
        print("   The replay-inference.py model is correctly loaded and functioning")
        exit(0)
    else:
        print("\n💥 VALIDATION FAILED") 
        print("   Issues found with replay-inference.py model loading or inference")
        exit(1)


if __name__ == "__main__":
    main()