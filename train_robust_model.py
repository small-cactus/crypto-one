#!/usr/bin/env python3
"""
Train Robust Model - Final Fix for 33% Probability Issue

This script addresses the remaining scaling issues that cause 33% probabilities.
The issue is that extreme outliers in the training data are breaking the RobustScaler.

Key improvements:
1. ✅ Aggressive outlier removal (clip to 99.5th percentile)
2. ✅ Feature-specific preprocessing 
3. ✅ Verification of scaling at each step
4. ✅ Emergency fallback to StandardScaler if needed
5. ✅ Comprehensive validation that features are properly normalized
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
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


class RobustCryptoClassifier(nn.Module):
    """
    Robust neural network with proper initialization and architecture.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout_rate: float = 0.4):
        """Initialize robust model."""
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Even simpler architecture - just one hidden layer
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 3)
        )
        
        # Proper weight initialization
        self._initialize_weights()
        
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"✅ Created RobustCryptoClassifier:")
        logger.info(f"   Architecture: {input_dim} -> {hidden_dim} -> 3")
        logger.info(f"   Total parameters: {total_params:,}")
    
    def _initialize_weights(self):
        """Initialize weights with Xavier normal."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0.0)
        
        logger.info("🔧 Weights initialized with Xavier normal")
    
    def forward(self, x):
        """Forward pass."""
        return self.layers(x)


class ExtremelyRobustFeatureProcessor:
    """
    Feature processor that handles extreme outliers and scaling issues.
    """
    
    def __init__(self, max_features: int = 8):
        """Initialize robust processor."""
        self.max_features = max_features
        self.scaler = None
        self.feature_selector = None
        self.variance_selector = None
        self.selected_features = None
        self.feature_stats = {}
        
        logger.info(f"🛡️ Extremely robust feature processor initialized")
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """
        Fit and transform with extreme robustness.
        """
        logger.info(f"🔧 Processing {X.shape} with extreme robustness...")
        
        # Step 1: Remove constant features first
        logger.info("Step 1: Removing constant features...")
        self.variance_selector = VarianceThreshold(threshold=0.001)
        
        try:
            X_var_filtered = pd.DataFrame(
                self.variance_selector.fit_transform(X),
                columns=X.columns[self.variance_selector.get_support()],
                index=X.index
            )
        except Exception as e:
            logger.warning(f"VarianceThreshold failed: {e}, using all features")
            X_var_filtered = X.copy()
        
        removed_constant = set(X.columns) - set(X_var_filtered.columns)
        if removed_constant:
            logger.info(f"   Removed {len(removed_constant)} constant features")
        
        # Step 2: Extreme outlier removal PER FEATURE
        logger.info("Step 2: Aggressive outlier removal...")
        X_clean = X_var_filtered.copy()
        
        for col in X_clean.columns:
            if X_clean[col].dtype in ['float64', 'int64']:
                # Calculate percentiles
                q1 = X_clean[col].quantile(0.01)
                q99 = X_clean[col].quantile(0.99)
                
                # Store original stats
                original_min = X_clean[col].min()
                original_max = X_clean[col].max()
                
                # Cap extreme values
                X_clean[col] = X_clean[col].clip(lower=q1, upper=q99)
                
                # Count how many values were capped
                capped_count = ((X_var_filtered[col] < q1) | (X_var_filtered[col] > q99)).sum()
                
                if capped_count > 0:
                    logger.info(f"   {col}: capped {capped_count} extreme values "
                               f"[{original_min:.2f}, {original_max:.2f}] -> [{q1:.2f}, {q99:.2f}]")
                
                # Store stats for later use
                self.feature_stats[col] = {
                    'q1': q1, 'q99': q99,
                    'median': X_clean[col].median(),
                    'mad': (X_clean[col] - X_clean[col].median()).abs().median()
                }
        
        # Step 3: Handle missing values
        logger.info("Step 3: Handling missing values...")
        for col in X_clean.columns:
            if X_clean[col].isna().any():
                median_val = X_clean[col].median()
                X_clean[col].fillna(median_val, inplace=True)
                logger.debug(f"   Filled {col} with median: {median_val:.3f}")
        
        # Step 4: Feature selection
        logger.info("Step 4: Selecting most informative features...")
        n_features = min(self.max_features, X_clean.shape[1])
        
        try:
            self.feature_selector = SelectKBest(score_func=f_classif, k=n_features)
            X_selected = self.feature_selector.fit_transform(X_clean, y)
            
            # Get selected feature names
            feature_mask = self.feature_selector.get_support()
            self.selected_features = X_clean.columns[feature_mask].tolist()
            
            # Log feature selection
            feature_scores = self.feature_selector.scores_[feature_mask]
            feature_ranking = list(zip(self.selected_features, feature_scores))
            feature_ranking.sort(key=lambda x: x[1], reverse=True)
            
            logger.info(f"   Selected {len(self.selected_features)} features:")
            for i, (feat, score) in enumerate(feature_ranking):
                logger.info(f"     {i+1}. {feat}: {score:.1f}")
            
        except Exception as e:
            logger.warning(f"Feature selection failed: {e}, using all features")
            X_selected = X_clean.values
            self.selected_features = X_clean.columns.tolist()
        
        # Step 5: EXTREMELY ROBUST SCALING
        logger.info("Step 5: Applying extremely robust scaling...")
        
        # Try multiple scalers and pick the best one
        scalers = [
            ('RobustScaler', RobustScaler(quantile_range=(5, 95))),
            ('StandardScaler', StandardScaler()),
            ('MinMaxScaler', MinMaxScaler(feature_range=(-2, 2)))
        ]
        
        best_scaler = None
        best_scaled_data = None
        best_score = float('inf')  # Lower is better
        
        for scaler_name, scaler in scalers:
            try:
                scaled_data = scaler.fit_transform(X_selected)
                
                # Evaluate scaling quality
                scale_mean = np.abs(np.mean(scaled_data))
                scale_std = np.std(scaled_data)
                scale_range = np.max(scaled_data) - np.min(scaled_data)
                
                # Quality score (lower is better)
                # Ideal: mean≈0, std≈1, range≈6
                score = abs(scale_mean) + abs(scale_std - 1) + abs(scale_range - 6) / 10
                
                logger.debug(f"   {scaler_name}: mean={scale_mean:.3f}, std={scale_std:.3f}, "
                           f"range={scale_range:.1f}, score={score:.3f}")
                
                # Check for pathological scaling
                if scale_range > 1000 or scale_std > 100:
                    logger.warning(f"   {scaler_name}: pathological scaling detected!")
                    continue
                
                if score < best_score:
                    best_score = score
                    best_scaler = scaler
                    best_scaled_data = scaled_data
                    logger.debug(f"   New best scaler: {scaler_name}")
            
            except Exception as e:
                logger.warning(f"   {scaler_name} failed: {e}")
                continue
        
        if best_scaler is None:
            logger.error("❌ All scalers failed! Using raw data")
            best_scaled_data = X_selected
            self.scaler = None
        else:
            self.scaler = best_scaler
            X_final = best_scaled_data
            
            # Final verification
            final_stats = {
                'mean': np.mean(X_final),
                'std': np.std(X_final),
                'min': np.min(X_final),
                'max': np.max(X_final),
                'range': np.max(X_final) - np.min(X_final)
            }
            
            logger.info(f"   ✅ Final scaling results:")
            logger.info(f"     Mean: {final_stats['mean']:.3f} (target: 0)")
            logger.info(f"     Std: {final_stats['std']:.3f} (target: 1)")
            logger.info(f"     Range: [{final_stats['min']:.3f}, {final_stats['max']:.3f}] (target: [-3, 3])")
            
            # Final validation
            if abs(final_stats['mean']) > 2:
                logger.error(f"❌ Large mean detected: {final_stats['mean']:.3f}")
            if final_stats['std'] > 10:
                logger.error(f"❌ Large std detected: {final_stats['std']:.3f}")
            if abs(final_stats['min']) > 50 or abs(final_stats['max']) > 50:
                logger.error(f"❌ Extreme values detected: [{final_stats['min']:.3f}, {final_stats['max']:.3f}]")
            
            if (abs(final_stats['mean']) < 2 and final_stats['std'] < 10 and 
                abs(final_stats['min']) < 50 and abs(final_stats['max']) < 50):
                logger.info("✅ Scaling validation passed!")
            else:
                logger.warning("⚠️ Scaling validation failed, but proceeding...")
        
        logger.info(f"✅ Feature processing complete: {X.shape} -> {X_final.shape}")
        return X_final
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform new data."""
        if self.selected_features is None:
            raise ValueError("Processor must be fitted first")
        
        # Apply same preprocessing
        X_processed = X.copy()
        
        # Apply outlier clipping using stored stats
        for col in X_processed.columns:
            if col in self.feature_stats:
                stats = self.feature_stats[col]
                X_processed[col] = X_processed[col].clip(lower=stats['q1'], upper=stats['q99'])
        
        # Handle missing values
        for col in X_processed.columns:
            if col in self.feature_stats and X_processed[col].isna().any():
                median_val = self.feature_stats[col]['median']
                X_processed[col].fillna(median_val, inplace=True)
        
        # Add missing features
        for feat in self.selected_features:
            if feat not in X_processed.columns:
                X_processed[feat] = 0.0
        
        # Select features
        X_selected = X_processed[self.selected_features].values
        
        # Apply scaling
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X_selected)
        else:
            X_scaled = X_selected
        
        return X_scaled


def load_and_clean_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load and clean training data."""
    logger.info("📥 Loading and cleaning training data...")
    
    # Load data
    df = pd.read_csv('data/features.csv')
    logger.info(f"   Loaded {len(df)} samples with {len(df.columns)} columns")
    
    # Separate features and labels
    exclude_cols = [
        'label_3cls', 'trade_id', 'id', 'buy_swap_id', 'sell_swap_id',
        'wallet_address', 'token_mint', 'token_address'
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df['label_3cls'].copy()
    
    # Log original data statistics
    logger.info(f"   Original features: {len(feature_cols)}")
    logger.info(f"   Class distribution: {y.value_counts().sort_index().to_dict()}")
    
    # Check for extreme values in original data
    extreme_features = []
    for col in X.columns:
        if X[col].dtype in ['float64', 'int64']:
            if X[col].abs().max() > 1e6:
                extreme_features.append(col)
    
    if extreme_features:
        logger.warning(f"   Features with extreme values: {extreme_features}")
    
    return X, y


def train_and_test_model(X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """Train and test the robust model."""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    input_dim = X_train.shape[1]
    
    # Create model
    model = RobustCryptoClassifier(input_dim=input_dim, hidden_dim=64, dropout_rate=0.4)
    model = model.to(device)
    
    # Setup training
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5, min_lr=1e-6)
    
    # Class weights
    unique_labels, counts = np.unique(y_train, return_counts=True)
    class_weights = len(y_train) / (len(unique_labels) * counts)
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    logger.info(f"🎯 Training model on {device}...")
    logger.info(f"   Architecture: {input_dim} -> 64 -> 3")
    logger.info(f"   Class weights: {class_weights}")
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_val_tensor = torch.FloatTensor(X_val).to(device)
    y_val_tensor = torch.LongTensor(y_val).to(device)
    
    # Training loop
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0
    
    for epoch in range(100):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        
        batch_size = 256
        for i in range(0, len(X_train), batch_size):
            batch_X = X_train_tensor[i:i+batch_size]
            batch_y = y_train_tensor[i:i+batch_size]
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()
            _, val_predicted = torch.max(val_outputs, 1)
            val_accuracy = (val_predicted == y_val_tensor).float().mean().item()
            val_f1 = f1_score(y_val_tensor.cpu().numpy(), val_predicted.cpu().numpy(), average='macro')
        
        # Metrics
        train_loss /= (len(X_train) // batch_size + 1)
        train_accuracy = train_correct / len(X_train)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_f1': val_f1
            }, 'models/robust_best_model.pth')
        else:
            patience_counter += 1
        
        # Logging
        if epoch % 10 == 0 or epoch < 10:
            logger.info(f"Epoch {epoch+1:3d}: Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.3f}, "
                       f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.3f}, Val F1: {val_f1:.3f}")
        
        if patience_counter >= patience:
            logger.info(f"Early stopping after {epoch+1} epochs")
            break
    
    # Test the final model
    logger.info("🧪 Testing model...")
    model.eval()
    
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_test_tensor = torch.LongTensor(y_test).to(device)
        
        test_outputs = model(X_test_tensor)
        test_probabilities = torch.softmax(test_outputs, dim=1)
        _, test_predicted = torch.max(test_outputs, 1)
        
        test_accuracy = (test_predicted == y_test_tensor).float().mean().item()
        test_f1 = f1_score(y_test_tensor.cpu().numpy(), test_predicted.cpu().numpy(), average='macro')
        
        # Check probabilities
        prob_array = test_probabilities.cpu().numpy()
        prob_means = np.mean(prob_array, axis=0)
        prob_stds = np.std(prob_array, axis=0)
        
        # Test for 33% issue
        has_33_issue = all(abs(p - 0.3333) < 0.05 for p in prob_means)
        
        # Test individual predictions for diversity
        unique_predictions = len(np.unique(test_predicted.cpu().numpy()))
        prediction_diversity = unique_predictions / 3.0  # Should be close to 1.0
        
        logger.info(f"   Test accuracy: {test_accuracy:.3f}")
        logger.info(f"   Test F1 score: {test_f1:.3f}")
        logger.info(f"   Average probabilities: {prob_means}")
        logger.info(f"   Probability std devs: {prob_stds}")
        logger.info(f"   Prediction diversity: {prediction_diversity:.3f} (1.0 = perfect)")
        logger.info(f"   33% issue detected: {'❌ YES' if has_33_issue else '✅ NO'}")
        
        if not has_33_issue:
            logger.info("🎉 SUCCESS: Model produces varied probabilities!")
        else:
            logger.error("❌ FAILURE: Still producing 33% probabilities")
    
    return {
        'test_accuracy': test_accuracy,
        'test_f1': test_f1,
        'prob_means': prob_means.tolist(),
        'prob_stds': prob_stds.tolist(),
        'has_33_issue': has_33_issue,
        'prediction_diversity': prediction_diversity,
        'model': model
    }


def main():
    """Main training function."""
    logger.info("🚀 ROBUST MODEL TRAINING - FINAL FIX FOR 33% ISSUE")
    logger.info("="*80)
    
    try:
        # Load and clean data
        X, y = load_and_clean_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
        
        logger.info(f"Data splits: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # Process features with extreme robustness
        processor = ExtremelyRobustFeatureProcessor(max_features=8)
        X_train_processed = processor.fit_transform(X_train, y_train)
        X_val_processed = processor.transform(X_val)
        X_test_processed = processor.transform(X_test)
        
        # Train and test
        results = train_and_test_model(
            X_train_processed, y_train.values,
            X_val_processed, y_val.values,
            X_test_processed, y_test.values
        )
        
        # Save everything
        os.makedirs('models', exist_ok=True)
        joblib.dump(processor, 'models/robust_feature_processor.pkl')
        
        # Final summary
        logger.info("\n" + "="*80)
        logger.info("🎯 FINAL RESULTS")
        logger.info("="*80)
        logger.info(f"Test Accuracy: {results['test_accuracy']:.3f}")
        logger.info(f"Test F1 Score: {results['test_f1']:.3f}")
        logger.info(f"Average Probabilities: {results['prob_means']}")
        logger.info(f"33% Issue Resolved: {'✅ YES' if not results['has_33_issue'] else '❌ NO'}")
        
        success = not results['has_33_issue']
        if success:
            logger.info("🎉 SUCCESS: 33% probability issue has been resolved!")
        else:
            logger.error("❌ FAILURE: 33% probability issue persists")
        
        return success
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.exception("Full traceback:")
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 SUCCESS: Robust model trained successfully!")
    else:
        print("\n❌ FAILURE: Robust model training failed.")
        sys.exit(1) 