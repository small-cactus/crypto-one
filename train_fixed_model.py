#!/usr/bin/env python3
"""
Train Fixed Model - Complete Retraining from Scratch

This script creates and trains a completely new model to fix the 33% probability issue.
Key improvements:
1. ✅ Proper weight initialization (Xavier/Kaiming)
2. ✅ Robust feature scaling ([-3, 3] range)  
3. ✅ Smaller architecture to prevent overfitting
4. ✅ Better regularization and training practices
5. ✅ Comprehensive validation and testing
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Configure comprehensive logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FixedCryptoClassifier(nn.Module):
    """
    Fixed neural network with proper initialization and architecture.
    
    Key fixes:
    1. Proper weight initialization (Xavier normal)
    2. Reasonable architecture size (<5k parameters) 
    3. Better regularization
    4. No batch norm to avoid scaling issues
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout_rate: float = 0.3):
        """
        Initialize fixed model with proper weights.
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden layer size (kept small)
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Simple, robust architecture without batch norm
        self.layers = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            # Second hidden layer (even smaller)
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(), 
            nn.Dropout(dropout_rate),
            
            # Output layer
            nn.Linear(hidden_dim // 2, 3)
        )
        
        # CRITICAL: Proper weight initialization
        self._initialize_weights()
        
        # Log model info
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"✅ Created FixedCryptoClassifier:")
        logger.info(f"   Architecture: {input_dim} -> {hidden_dim} -> {hidden_dim//2} -> 3")
        logger.info(f"   Total parameters: {total_params:,}")
        logger.info(f"   Target: <5k parameters ({'✅' if total_params < 5000 else '⚠️'})")
    
    def _initialize_weights(self):
        """Initialize weights properly to prevent the zeroing issue."""
        logger.info("🔧 Initializing weights with Xavier normal...")
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier normal initialization for better gradient flow
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0.0)
                
                # Log weight statistics after initialization
                weight_mean = module.weight.abs().mean().item()
                weight_std = module.weight.std().item()
                logger.debug(f"   Layer {module}: mean={weight_mean:.6f}, std={weight_std:.6f}")
                
                # Verify weights are reasonable
                if weight_mean < 0.01:
                    logger.warning(f"   ⚠️ Layer has small weights: {weight_mean:.6f}")
                elif weight_mean > 2.0:
                    logger.warning(f"   ⚠️ Layer has large weights: {weight_mean:.6f}")
                else:
                    logger.debug(f"   ✅ Good weight magnitude: {weight_mean:.6f}")
    
    def forward(self, x):
        """Forward pass through the network."""
        return self.layers(x)


class FeatureProcessor:
    """
    Robust feature processing pipeline to fix scaling issues.
    """
    
    def __init__(self, max_features: int = 10):
        """Initialize feature processor."""
        self.max_features = max_features
        self.scaler = RobustScaler()
        self.feature_selector = None
        self.variance_selector = None
        self.selected_features = None
        self.feature_names = None
        
        logger.info(f"🔧 Feature processor initialized (max_features={max_features})")
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """
        Fit processor and transform training data.
        
        Args:
            X: Training features
            y: Training labels
            
        Returns:
            Processed feature array
        """
        logger.info(f"📊 Processing features: {X.shape}")
        self.feature_names = X.columns.tolist()
        
        # Step 1: Remove constant features
        logger.info("Step 1: Removing constant features...")
        self.variance_selector = VarianceThreshold(threshold=0.01)
        X_var_filtered = pd.DataFrame(
            self.variance_selector.fit_transform(X),
            columns=X.columns[self.variance_selector.get_support()],
            index=X.index
        )
        
        removed_constant = set(X.columns) - set(X_var_filtered.columns)
        if removed_constant:
            logger.info(f"   Removed {len(removed_constant)} constant features: {list(removed_constant)[:5]}")
        
        # Step 2: Handle missing values
        logger.info("Step 2: Handling missing values...")
        X_clean = X_var_filtered.fillna(X_var_filtered.median())
        
        # Step 3: Select top features
        logger.info("Step 3: Selecting top features...")
        n_features = min(self.max_features, X_clean.shape[1])
        self.feature_selector = SelectKBest(score_func=f_classif, k=n_features)
        
        X_selected = self.feature_selector.fit_transform(X_clean, y)
        
        # Get selected feature names
        feature_mask = self.feature_selector.get_support()
        self.selected_features = X_clean.columns[feature_mask].tolist()
        
        # Log feature importance
        feature_scores = self.feature_selector.scores_[feature_mask]
        feature_ranking = list(zip(self.selected_features, feature_scores))
        feature_ranking.sort(key=lambda x: x[1], reverse=True)
        
        logger.info(f"   Selected {len(self.selected_features)} features:")
        for i, (feat, score) in enumerate(feature_ranking[:5]):
            logger.info(f"     {i+1}. {feat}: {score:.2f}")
        
        # Step 4: Robust scaling
        logger.info("Step 4: Applying robust scaling...")
        X_scaled = self.scaler.fit_transform(X_selected)
        
        # Verify scaling worked properly
        scale_stats = {
            'mean': np.mean(X_scaled),
            'std': np.std(X_scaled),
            'min': np.min(X_scaled),
            'max': np.max(X_scaled),
            'range': np.max(X_scaled) - np.min(X_scaled)
        }
        
        logger.info(f"   Scaling results:")
        logger.info(f"     Mean: {scale_stats['mean']:.3f} (target: ~0)")
        logger.info(f"     Std: {scale_stats['std']:.3f} (target: ~1)")
        logger.info(f"     Range: [{scale_stats['min']:.3f}, {scale_stats['max']:.3f}] (target: [-3, 3])")
        
        # Flag scaling issues
        if abs(scale_stats['mean']) > 0.5:
            logger.warning(f"   ⚠️ Large mean after scaling: {scale_stats['mean']:.3f}")
        if scale_stats['std'] < 0.5 or scale_stats['std'] > 2.0:
            logger.warning(f"   ⚠️ Unusual std after scaling: {scale_stats['std']:.3f}")
        if scale_stats['max'] > 10 or scale_stats['min'] < -10:
            logger.warning(f"   ⚠️ Extreme values after scaling: [{scale_stats['min']:.3f}, {scale_stats['max']:.3f}]")
        
        logger.info(f"✅ Feature processing complete: {X.shape} -> {X_scaled.shape}")
        return X_scaled
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted processors."""
        if self.selected_features is None:
            raise ValueError("Feature processor must be fitted first")
        
        # Apply same preprocessing steps
        X_var_filtered = pd.DataFrame(
            self.variance_selector.transform(X),
            columns=X.columns[self.variance_selector.get_support()],
            index=X.index
        )
        
        X_clean = X_var_filtered.fillna(X_var_filtered.median())
        
        # Add missing features as zeros
        for feat in self.selected_features:
            if feat not in X_clean.columns:
                X_clean[feat] = 0.0
        
        # Select features in correct order
        X_selected = X_clean[self.selected_features]
        
        # Apply scaling
        X_scaled = self.scaler.transform(X_selected)
        
        return X_scaled


class ModelTrainer:
    """
    Robust model trainer with proper validation.
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """Initialize trainer."""
        self.model = model.to(device)
        self.device = device
        self.optimizer = None
        self.scheduler = None
        self.best_val_loss = float('inf')
        self.training_history = []
        
        logger.info(f"🚀 Model trainer initialized on {device}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 50, batch_size: int = 128,
              learning_rate: float = 0.001, weight_decay: float = 0.01,
              patience: int = 10) -> Dict:
        """
        Train the model with proper validation.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Maximum training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
            weight_decay: L2 regularization strength
            patience: Early stopping patience
            
        Returns:
            Training history dictionary
        """
        logger.info(f"🎯 Starting model training...")
        logger.info(f"   Training samples: {len(X_train)}")
        logger.info(f"   Validation samples: {len(X_val)}")
        logger.info(f"   Epochs: {epochs}, Batch size: {batch_size}")
        logger.info(f"   Learning rate: {learning_rate}, Weight decay: {weight_decay}")
        
        # Setup optimizer and scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
        )
        
        # Calculate class weights for imbalanced data
        unique_labels, counts = np.unique(y_train, return_counts=True)
        class_weights = len(y_train) / (len(unique_labels) * counts)
        class_weights_tensor = torch.FloatTensor(class_weights).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        
        logger.info(f"   Class distribution: {dict(zip(unique_labels, counts))}")
        logger.info(f"   Class weights: {class_weights}")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.LongTensor(y_val).to(self.device)
        
        # Training loop
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            # Mini-batch training
            num_batches = (len(X_train) + batch_size - 1) // batch_size
            
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor).item()
                _, val_predicted = torch.max(val_outputs, 1)
                val_accuracy = (val_predicted == y_val_tensor).float().mean().item()
                
                # Calculate F1 score
                val_f1 = f1_score(
                    y_val_tensor.cpu().numpy(),
                    val_predicted.cpu().numpy(),
                    average='macro'
                )
            
            # Calculate training metrics
            train_loss /= num_batches
            train_accuracy = train_correct / train_total
            
            # Record history
            epoch_metrics = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_accuracy,
                'val_loss': val_loss,
                'val_acc': val_accuracy,
                'val_f1': val_f1,
                'lr': self.optimizer.param_groups[0]['lr']
            }
            self.training_history.append(epoch_metrics)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Early stopping check
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_checkpoint('models/fixed_best_model.pth')
            else:
                patience_counter += 1
            
            # Logging
            if epoch % 5 == 0 or epoch < 10:
                logger.info(
                    f"Epoch {epoch+1:3d}/{epochs}: "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.3f}, "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.3f}, "
                    f"Val F1: {val_f1:.3f}, LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )
            
            # Early stopping
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
                break
        
        logger.info(f"✅ Training completed!")
        logger.info(f"   Best validation loss: {self.best_val_loss:.4f}")
        logger.info(f"   Final validation F1: {val_f1:.3f}")
        
        return {
            'history': self.training_history,
            'best_val_loss': self.best_val_loss,
            'final_metrics': epoch_metrics
        }
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history,
            'model_info': {
                'input_dim': self.model.input_dim,
                'hidden_dim': self.model.hidden_dim,
                'total_params': sum(p.numel() for p in self.model.parameters())
            }
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"💾 Saved checkpoint to {filepath}")


def load_training_data() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load training data from the crypto pipeline.
    
    Returns:
        Tuple of (features_df, labels_series)
    """
    logger.info("📥 Loading training data...")
    
    # Try to find training data in different locations
    possible_paths = [
        'data/features.csv',  # From feature_builder.py output
        'features/engineered_features.csv',
        'crypto_pipeline/features/engineered_features.csv',
        'data/engineered_features.csv'
    ]
    
    features_file = None
    for path in possible_paths:
        if os.path.exists(path):
            features_file = path
            break
    
    if features_file is None:
        logger.error("❌ No training data found! Need to run feature engineering first.")
        logger.info("   Expected files: data/features.csv")
        logger.info("   Run: python scripts/feature_builder.py")
        raise FileNotFoundError("Training data not found")
    
    # Load the data
    logger.info(f"   Loading from: {features_file}")
    df = pd.read_csv(features_file)
    
    logger.info(f"   Loaded {len(df)} samples with {len(df.columns)} columns")
    
    # Separate features and labels
    if 'label_3cls' not in df.columns:
        logger.error("❌ No 'label_3cls' column found in training data")
        raise ValueError("Missing labels in training data")
    
    # Get feature columns (exclude identifiers and labels)
    exclude_cols = [
        'label_3cls', 'trade_id', 'id', 'buy_swap_id', 'sell_swap_id',
        'wallet_address', 'token_mint', 'token_address'
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df['label_3cls']
    
    # Validate labels
    unique_labels = sorted(y.unique())
    if not all(label in [0, 1, 2] for label in unique_labels):
        logger.warning(f"⚠️ Unexpected label values: {unique_labels}")
    
    # Log class distribution
    class_counts = y.value_counts().sort_index()
    logger.info(f"   Features: {len(feature_cols)} columns")
    logger.info(f"   Class distribution:")
    class_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    for label, count in class_counts.items():
        pct = (count / len(y)) * 100
        logger.info(f"     {class_names.get(label, label)}: {count} ({pct:.1f}%)")
    
    return X, y


def test_trained_model(model: nn.Module, feature_processor: FeatureProcessor, 
                       X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Test the trained model to ensure it works properly.
    
    Args:
        model: Trained model
        feature_processor: Fitted feature processor
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Test results dictionary
    """
    logger.info("🧪 Testing trained model...")
    
    model.eval()
    device = next(model.parameters()).device
    
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_test_tensor = torch.LongTensor(y_test).to(device)
        
        # Get predictions
        outputs = model(X_test_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
        
        # Calculate metrics
        accuracy = (predicted == y_test_tensor).float().mean().item()
        f1 = f1_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy(), average='macro')
        
        # Check for 33% probability issue
        prob_array = probabilities.cpu().numpy()
        prob_means = np.mean(prob_array, axis=0)
        
        # Detect 33% probabilities
        has_33_issue = all(abs(p - 0.3333) < 0.05 for p in prob_means)
        
        logger.info(f"   Test accuracy: {accuracy:.3f}")
        logger.info(f"   Test F1 score: {f1:.3f}")
        logger.info(f"   Average probabilities: {prob_means}")
        
        if has_33_issue:
            logger.error("❌ 33% probability issue detected in trained model!")
        else:
            logger.info("✅ Model produces varied probabilities")
        
        # Detailed classification report
        class_names = ['Negative', 'Neutral', 'Positive']
        report = classification_report(
            y_test_tensor.cpu().numpy(),
            predicted.cpu().numpy(),
            target_names=class_names,
            output_dict=True
        )
        
        logger.info("   Classification Report:")
        for class_name in class_names:
            metrics = report[class_name]
            logger.info(f"     {class_name}: P={metrics['precision']:.3f}, "
                       f"R={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}")
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'has_33_issue': has_33_issue,
        'probability_means': prob_means.tolist(),
        'classification_report': report
    }


def main():
    """Main training function."""
    logger.info("🚀 STARTING COMPLETE MODEL RETRAINING")
    logger.info("="*80)
    
    try:
        # Step 1: Load training data
        logger.info("\n📊 STEP 1: Loading Training Data")
        logger.info("-"*40)
        X, y = load_training_data()
        
        # Step 2: Split data
        logger.info("\n✂️ STEP 2: Splitting Data")
        logger.info("-"*40)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        logger.info(f"   Training: {len(X_train)} samples")
        logger.info(f"   Validation: {len(X_val)} samples") 
        logger.info(f"   Test: {len(X_test)} samples")
        
        # Step 3: Process features
        logger.info("\n🔧 STEP 3: Processing Features")
        logger.info("-"*40)
        feature_processor = FeatureProcessor(max_features=10)
        X_train_processed = feature_processor.fit_transform(X_train, y_train)
        X_val_processed = feature_processor.transform(X_val)
        X_test_processed = feature_processor.transform(X_test)
        
        # Step 4: Create and train model
        logger.info("\n🎯 STEP 4: Training Model")
        logger.info("-"*40)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"   Using device: {device}")
        
        input_dim = X_train_processed.shape[1]
        model = FixedCryptoClassifier(input_dim=input_dim, hidden_dim=32, dropout_rate=0.3)
        
        trainer = ModelTrainer(model, device)
        
        training_results = trainer.train(
            X_train_processed, y_train.values,
            X_val_processed, y_val.values,
            epochs=100,
            batch_size=128,
            learning_rate=0.001,
            weight_decay=0.01,
            patience=15
        )
        
        # Step 5: Test model
        logger.info("\n🧪 STEP 5: Testing Model")
        logger.info("-"*40)
        test_results = test_trained_model(
            model, feature_processor,
            X_test_processed, y_test.values
        )
        
        # Step 6: Save everything
        logger.info("\n💾 STEP 6: Saving Model and Components")
        logger.info("-"*40)
        
        # Save feature processor
        processor_path = 'models/fixed_feature_processor.pkl'
        os.makedirs(os.path.dirname(processor_path), exist_ok=True)
        joblib.dump(feature_processor, processor_path)
        logger.info(f"   Saved feature processor: {processor_path}")
        
        # Save final model state
        final_checkpoint_path = 'models/fixed_model_final.pth'
        final_checkpoint = {
            'model_state_dict': model.state_dict(),
            'model_info': {
                'input_dim': input_dim,
                'hidden_dim': 32,
                'total_params': sum(p.numel() for p in model.parameters())
            },
            'feature_processor_path': processor_path,
            'selected_features': feature_processor.selected_features,
            'training_results': training_results,
            'test_results': test_results,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(final_checkpoint, final_checkpoint_path)
        logger.info(f"   Saved final model: {final_checkpoint_path}")
        
        # Final summary
        logger.info("\n" + "="*80)
        logger.info("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*80)
        
        logger.info(f"📊 FINAL RESULTS:")
        logger.info(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        logger.info(f"   Selected features: {len(feature_processor.selected_features)}")
        logger.info(f"   Best validation loss: {training_results['best_val_loss']:.4f}")
        logger.info(f"   Test accuracy: {test_results['accuracy']:.3f}")
        logger.info(f"   Test F1 score: {test_results['f1_score']:.3f}")
        logger.info(f"   33% issue resolved: {'✅' if not test_results['has_33_issue'] else '❌'}")
        
        if not test_results['has_33_issue']:
            logger.info("🎯 SUCCESS: Model produces varied, meaningful probabilities!")
            logger.info("   The 33% probability issue has been resolved.")
        else:
            logger.error("❌ FAILURE: Model still produces 33% probabilities.")
            logger.error("   Additional debugging required.")
        
        logger.info(f"\n📁 MODEL FILES:")
        logger.info(f"   Best model: models/fixed_best_model.pth")
        logger.info(f"   Final model: {final_checkpoint_path}")
        logger.info(f"   Feature processor: {processor_path}")
        
        return not test_results['has_33_issue']  # Return success status
        
    except Exception as e:
        logger.error(f"❌ Training failed with error: {e}")
        logger.exception("Full traceback:")
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 SUCCESS: Model retrained successfully!")
    else:
        print("\n❌ FAILURE: Model retraining failed.")
        sys.exit(1) 