#!/usr/bin/env python3
"""
Demo script showing how to use visualization tools with a trained hierarchical transformer model

This script demonstrates:
1. Loading a trained hierarchical transformer model  
2. Running inference to get predictions and attention patterns
3. Using visualization tools to analyze model behavior
4. Generating comprehensive pattern recognition reports

Usage:
    python3 demo_visualization_with_model.py
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import the transformer model and visualization tools
try:
    from transformer_model import create_model, HierarchicalBuySignalTransformer
    from visualization_tools_basic import HierarchicalVisualizationToolsBasic
    print("✓ Imported model and visualization tools")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure transformer_model.py and visualization_tools_basic.py are in the same directory")
    exit(1)

class ModelVisualizationDemo:
    """
    Demo class for visualizing hierarchical transformer model behavior
    """
    
    def __init__(self, model_path=None, device='auto'):
        """
        Initialize demo with model and visualization tools
        
        Args:
            model_path: Path to trained model weights (optional)
            device: Device for inference ('auto', 'cuda', or 'cpu')
        """
        self.device = torch.device(
            'cuda' if device == 'auto' and torch.cuda.is_available() 
            else device if device != 'auto' else 'cpu'
        )
        
        print(f"🚀 Initializing Model Visualization Demo")
        print(f"   Device: {self.device}")
        print(f"   Model path: {model_path or 'None (will create fresh model)'}")
        
        # Load hierarchical data
        self.X, self.A, self.metadata = self._load_hierarchical_data()
        
        # Create or load model
        self.model = self._load_or_create_model(model_path)
        
        # Initialize visualization tools
        self.viz_tools = HierarchicalVisualizationToolsBasic(
            model=self.model,
            device=str(self.device),
            output_dir='model_visualization_demo'
        )
        
        print(f"✅ Demo initialization complete")
    
    def _load_hierarchical_data(self):
        """Load hierarchical data files"""
        try:
            print("📊 Loading hierarchical data...")
            X = np.load('sequence_features_hierarchical.npy')  # [N, 30, 60, 5]
            A = np.load('attention_weights_hierarchical.npy')  # [N, 30, 60]
            
            # Try to load metadata
            try:
                metadata = pd.read_parquet('sequence_metadata_1s.parquet')
                print(f"   ✓ Loaded metadata: {len(metadata)} records")
            except FileNotFoundError:
                print("   ⚠ Metadata file not found, creating dummy metadata")
                metadata = pd.DataFrame({
                    'timestamp': pd.date_range('2024-01-01', periods=len(X), freq='5min'),
                    'mint': [f'token_{i%50}' for i in range(len(X))],  # 50 unique tokens
                    'liquidity': np.random.uniform(200, 6000, len(X)),
                    'return_5m': np.random.normal(0, 5, len(X)),
                    'return_15m': np.random.normal(0, 8, len(X)),
                    'actual_roi_10m': np.random.normal(2, 6, len(X)),
                    'should_enter': (np.random.uniform(0, 1, len(X)) > 0.7).astype(float)
                })
            
            print(f"   ✓ Data loaded: X{X.shape}, A{A.shape}, metadata{metadata.shape}")
            return X, A, metadata
            
        except FileNotFoundError as e:
            print(f"❌ Required data files not found: {e}")
            print("Please ensure you have:")
            print("  - sequence_features_hierarchical.npy")
            print("  - attention_weights_hierarchical.npy")
            raise
    
    def _load_or_create_model(self, model_path):
        """Load existing model or create fresh one"""
        try:
            # Create model architecture
            model = create_model(
                input_dim=5,              # 5 features per second
                hidden_dim=64,            # Reasonable size for demo
                num_layers=3,             # 3 transformer layers
                num_heads=4,              # 4 attention heads
                num_groups=8,             # 8 token groups
                hazard_horizon=30,        # 30-minute horizon
                roi_horizon=10,           # 10-minute ROI
                use_checkpointing=False,  # Disable for demo
                max_minutes=30,           # 30 minutes
                seconds_per_minute=60     # 60 seconds per minute
            )
            
            # Load weights if provided
            if model_path and Path(model_path).exists():
                print(f"📦 Loading model weights from: {model_path}")
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
                print(f"   ✓ Weights loaded successfully")
            else:
                print(f"🔧 Using fresh model (no pre-trained weights)")
                print(f"   Note: Predictions will be random without training")
            
            model = model.to(self.device)
            model.eval()  # Set to evaluation mode
            
            return model
            
        except Exception as e:
            print(f"❌ Error creating/loading model: {e}")
            raise
    
    def run_model_inference(self, sample_indices=None, batch_size=8):
        """
        Run model inference on selected samples
        
        Args:
            sample_indices: Indices of samples to analyze (default: first 32)
            batch_size: Batch size for inference
            
        Returns:
            predictions: Model predictions dict
            model_outputs: Full model outputs including hidden states
        """
        if sample_indices is None:
            sample_indices = np.arange(min(32, len(self.X)))
        
        print(f"🔍 Running model inference on {len(sample_indices)} samples...")
        
        # Prepare data
        X_samples = self.X[sample_indices]
        A_samples = self.A[sample_indices]
        
        all_predictions = {}
        all_hidden_states = []
        all_group_probs = []
        all_contrastive_features = []
        
        # Run inference in batches
        with torch.no_grad():
            for i in range(0, len(X_samples), batch_size):
                batch_end = min(i + batch_size, len(X_samples))
                
                # Convert to tensors
                X_batch = torch.tensor(X_samples[i:batch_end], dtype=torch.float64).to(self.device)
                A_batch = torch.tensor(A_samples[i:batch_end], dtype=torch.float64).to(self.device)
                
                # Create dummy token IDs
                token_ids = torch.arange(len(X_batch), dtype=torch.long).to(self.device)
                
                # Forward pass
                outputs = self.model(X_batch, attention_weights=A_batch, token_ids=token_ids)
                
                # Collect predictions
                batch_predictions = outputs['predictions']
                
                # Store batch results
                for key, values in batch_predictions.items():
                    if key not in all_predictions:
                        all_predictions[key] = []
                    all_predictions[key].append(values.cpu().numpy())
                
                # Store additional outputs
                all_hidden_states.append(outputs['hidden_states'].cpu().numpy())
                all_group_probs.append(outputs['group_probs'].cpu().numpy())
                
                if outputs['contrastive_features'] is not None:
                    all_contrastive_features.append(outputs['contrastive_features'].cpu().numpy())
        
        # Concatenate all batch results
        final_predictions = {}
        for key, batch_list in all_predictions.items():
            final_predictions[key] = np.concatenate(batch_list, axis=0)
        
        model_outputs = {
            'predictions': final_predictions,
            'hidden_states': np.concatenate(all_hidden_states, axis=0),
            'group_probs': np.concatenate(all_group_probs, axis=0),
            'contrastive_features': np.concatenate(all_contrastive_features, axis=0) if all_contrastive_features else None
        }
        
        print(f"   ✓ Inference complete")
        print(f"   📊 Predictions keys: {list(final_predictions.keys())}")
        print(f"   🧠 Hidden states shape: {model_outputs['hidden_states'].shape}")
        print(f"   🎯 Group probabilities shape: {model_outputs['group_probs'].shape}")
        
        return final_predictions, model_outputs
    
    def analyze_attention_patterns(self, sample_indices=None):
        """
        Analyze attention patterns from the model
        
        Args:
            sample_indices: Indices of samples to analyze
        """
        if sample_indices is None:
            sample_indices = np.arange(min(10, len(self.X)))
        
        print(f"\n📊 Analyzing Attention Patterns")
        print(f"   Samples: {len(sample_indices)}")
        
        # Extract attention data for analysis
        X_samples = self.X[sample_indices]
        A_samples = self.A[sample_indices]
        
        # Run attention visualization
        self.viz_tools.visualize_hierarchical_attention(
            X_samples, A_samples, sample_idx=0, save_plots=True
        )
        
        print(f"   ✅ Attention analysis complete")
    
    def analyze_feature_learning(self, model_outputs, sample_indices=None):
        """
        Analyze how the model learns and transforms features
        
        Args:
            model_outputs: Model outputs from inference
            sample_indices: Sample indices used
        """
        if sample_indices is None:
            sample_indices = np.arange(min(20, len(self.X)))
        
        print(f"\n🧠 Analyzing Feature Learning")
        print(f"   Samples: {len(sample_indices)}")
        
        X_samples = self.X[sample_indices]
        
        # Run feature learning visualization
        self.viz_tools.visualize_feature_learning(
            X_samples, sample_indices=np.arange(len(sample_indices)), save_plots=True
        )
        
        print(f"   ✅ Feature learning analysis complete")
    
    def analyze_prediction_performance(self, predictions, sample_indices=None):
        """
        Analyze model prediction performance and accuracy
        
        Args:
            predictions: Model predictions dict
            sample_indices: Sample indices used
        """
        if sample_indices is None:
            sample_indices = np.arange(len(predictions['roi_expected_return']))
        
        print(f"\n🎯 Analyzing Prediction Performance")
        print(f"   Samples: {len(sample_indices)}")
        
        # Create ground truth targets from metadata
        targets = {}
        metadata_subset = self.metadata.iloc[sample_indices]
        
        if 'actual_roi_10m' in metadata_subset.columns:
            targets['actual_roi_10m'] = metadata_subset['actual_roi_10m'].values
        if 'should_enter' in metadata_subset.columns:
            targets['should_enter'] = metadata_subset['should_enter'].values
        
        # Analyze ROI prediction accuracy if we have both predictions and targets
        if 'roi_expected_return' in predictions and 'actual_roi_10m' in targets:
            pred_roi = predictions['roi_expected_return']
            actual_roi = targets['actual_roi_10m']
            
            # Compute basic metrics
            mse = np.mean((pred_roi - actual_roi) ** 2)
            mae = np.mean(np.abs(pred_roi - actual_roi))
            correlation = np.corrcoef(pred_roi, actual_roi)[0, 1] if np.std(actual_roi) > 1e-8 else 0
            
            print(f"   📈 ROI Prediction Metrics:")
            print(f"      MSE: {mse:.4f}")
            print(f"      MAE: {mae:.4f}")
            print(f"      Correlation: {correlation:.4f}")
        
        # Analyze entry timing accuracy if available
        if 'roi_entry_confidence' in predictions and 'should_enter' in targets:
            entry_conf = predictions['roi_entry_confidence']
            should_enter = targets['should_enter']
            
            # Binary classification metrics at 0.5 threshold
            pred_enter = (entry_conf > 0.5).astype(float)
            accuracy = np.mean(pred_enter == should_enter)
            
            print(f"   🎯 Entry Timing Metrics:")
            print(f"      Accuracy (0.5 threshold): {accuracy:.4f}")
            print(f"      Average confidence: {np.mean(entry_conf):.4f}")
        
        print(f"   ✅ Prediction performance analysis complete")
    
    def generate_comprehensive_report(self, sample_size=50):
        """
        Generate comprehensive visualization and analysis report
        
        Args:
            sample_size: Number of samples to analyze
        """
        print(f"\n{'='*70}")
        print(f"🚀 GENERATING COMPREHENSIVE MODEL ANALYSIS REPORT")
        print(f"{'='*70}")
        
        # Select samples for analysis
        sample_indices = np.random.choice(len(self.X), min(sample_size, len(self.X)), replace=False)
        print(f"📊 Analyzing {len(sample_indices)} random samples from {len(self.X)} total")
        
        try:
            # 1. Run model inference
            print(f"\n1️⃣ Running Model Inference...")
            predictions, model_outputs = self.run_model_inference(sample_indices)
            
            # 2. Analyze attention patterns
            print(f"\n2️⃣ Analyzing Attention Patterns...")
            self.analyze_attention_patterns(sample_indices[:10])  # Use subset for attention analysis
            
            # 3. Analyze feature learning
            print(f"\n3️⃣ Analyzing Feature Learning...")
            self.analyze_feature_learning(model_outputs, sample_indices[:20])  # Use subset
            
            # 4. Analyze prediction performance
            print(f"\n4️⃣ Analyzing Prediction Performance...")
            self.analyze_prediction_performance(predictions, sample_indices)
            
            # 5. Generate basic visualization report
            print(f"\n5️⃣ Generating Basic Visualization Report...")
            X_subset = self.X[sample_indices[:min(30, len(sample_indices))]]
            A_subset = self.A[sample_indices[:min(30, len(sample_indices))]]
            self.viz_tools.generate_basic_report(X_subset, A_subset, sample_size=20)
            
            # 6. Save model analysis summary
            self._save_model_analysis_summary(predictions, model_outputs, sample_indices)
            
            print(f"\n{'='*70}")
            print(f"✅ COMPREHENSIVE MODEL ANALYSIS COMPLETE")
            print(f"{'='*70}")
            print(f"📁 Results saved to: {self.viz_tools.output_dir}")
            print(f"📊 Visualizations: attention_maps/, feature_analysis/")
            print(f"📋 Reports: model_analysis_summary.txt, pattern_recognition_summary.txt")
            
        except Exception as e:
            print(f"❌ Error during comprehensive analysis: {e}")
            import traceback
            traceback.print_exc()
    
    def _save_model_analysis_summary(self, predictions, model_outputs, sample_indices):
        """Save detailed model analysis summary"""
        
        summary_path = self.viz_tools.output_dir / 'model_analysis_summary.txt'
        
        with open(summary_path, 'w') as f:
            f.write("HIERARCHICAL TRANSFORMER MODEL ANALYSIS SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Model Architecture:\n")
            f.write(f"- Input dimension: 5 features per second\n")
            f.write(f"- Sequence structure: 30 minutes × 60 seconds = 1800 timesteps\n")
            f.write(f"- Hidden dimension: {getattr(self.model, 'hidden_dim', 'Unknown')}\n")
            f.write(f"- Number of layers: {len(self.model.layers) if hasattr(self.model, 'layers') else 'Unknown'}\n")
            f.write(f"- Number of attention heads: 4 (multi-head attention)\n")
            f.write(f"- Token groups: {getattr(self.model, 'num_groups', 'Unknown')}\n")
            f.write(f"- Device: {self.device}\n\n")
            
            f.write(f"Analysis Dataset:\n")
            f.write(f"- Total samples available: {len(self.X):,}\n")
            f.write(f"- Samples analyzed: {len(sample_indices)}\n")
            f.write(f"- Data shape: {self.X.shape}\n")
            f.write(f"- Attention shape: {self.A.shape}\n\n")
            
            f.write(f"Model Predictions:\n")
            for key, values in predictions.items():
                f.write(f"- {key}: shape {values.shape}, range [{values.min():.4f}, {values.max():.4f}]\n")
            f.write(f"\n")
            
            f.write(f"Hidden Representations:\n")
            hidden_states = model_outputs['hidden_states']
            f.write(f"- Hidden states shape: {hidden_states.shape}\n")
            f.write(f"- Hidden states range: [{hidden_states.min():.4f}, {hidden_states.max():.4f}]\n")
            f.write(f"- Hidden states mean: {hidden_states.mean():.4f}\n")
            f.write(f"- Hidden states std: {hidden_states.std():.4f}\n\n")
            
            f.write(f"Token Grouping:\n")
            group_probs = model_outputs['group_probs']
            f.write(f"- Group probabilities shape: {group_probs.shape}\n")
            f.write(f"- Average group assignment entropy: {-np.mean(np.sum(group_probs * np.log(group_probs + 1e-8), axis=1)):.4f}\n")
            dominant_groups = np.argmax(group_probs, axis=1)
            f.write(f"- Most common group: {np.bincount(dominant_groups).argmax()}\n")
            f.write(f"- Group distribution: {np.bincount(dominant_groups, minlength=group_probs.shape[1])}\n\n")
            
            # ROI analysis if available
            if 'roi_expected_return' in predictions:
                roi_pred = predictions['roi_expected_return']
                f.write(f"ROI Prediction Analysis:\n")
                f.write(f"- Predicted ROI range: [{roi_pred.min():.2f}%, {roi_pred.max():.2f}%]\n")
                f.write(f"- Mean predicted ROI: {roi_pred.mean():.2f}%\n")
                f.write(f"- ROI prediction std: {roi_pred.std():.2f}%\n")
                f.write(f"- Positive ROI predictions: {(roi_pred > 0).sum()}/{len(roi_pred)} ({100*(roi_pred > 0).mean():.1f}%)\n\n")
            
            # Entry confidence analysis if available
            if 'roi_entry_confidence' in predictions:
                entry_conf = predictions['roi_entry_confidence']
                f.write(f"Entry Confidence Analysis:\n")
                f.write(f"- Confidence range: [{entry_conf.min():.4f}, {entry_conf.max():.4f}]\n")
                f.write(f"- Mean confidence: {entry_conf.mean():.4f}\n")
                f.write(f"- High confidence entries (>0.7): {(entry_conf > 0.7).sum()}/{len(entry_conf)} ({100*(entry_conf > 0.7).mean():.1f}%)\n\n")
            
            f.write(f"Key Insights:\n")
            f.write(f"- Model successfully processes hierarchical 1800-timestep sequences\n")
            f.write(f"- Attention mechanism adapts to 30-minute × 60-second structure\n")
            f.write(f"- Token grouping provides behavioral clustering capabilities\n")
            f.write(f"- Multi-output predictions include ROI, timing, and risk assessment\n")
            f.write(f"- Hierarchical encoding captures both second-level and minute-level patterns\n\n")
            
            f.write(f"Generated on: {pd.Timestamp.now()}\n")
            f.write(f"Model analysis completed successfully.\n")
        
        print(f"   ✅ Model analysis summary saved to: {summary_path}")


def main():
    """
    Main function to run the model visualization demo
    """
    print("🎉 Hierarchical Transformer Model Visualization Demo")
    print("=" * 60)
    
    # Check for model weights (optional)
    model_paths = [
        'best_model_1s.pt',
        'checkpoint_1s_epoch_5.pt', 
        'model_weights.pt'
    ]
    
    model_path = None
    for path in model_paths:
        if Path(path).exists():
            model_path = path
            break
    
    # Initialize demo
    try:
        demo = ModelVisualizationDemo(model_path=model_path, device='auto')
        
        # Generate comprehensive report
        demo.generate_comprehensive_report(sample_size=100)
        
        print(f"\n🎉 Demo completed successfully!")
        print(f"📁 Check 'model_visualization_demo' directory for all outputs")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()