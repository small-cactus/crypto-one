#!/usr/bin/env python3
"""
Overfitting Fix Implementation Script

Implements solutions to fix overfitting issues identified in the model:
1. Improved feature selection and engineering
2. Enhanced regularization techniques
3. Better data preprocessing
4. Cross-validation improvements
5. Model architecture adjustments
"""

import os
import sys
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Data processing imports
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
import joblib

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# Configuration imports
from dotenv import load_dotenv
import yaml

# Import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from scripts.train_model import CryptoTradeClassifier, TradingDataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('overfitting_fix.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ImprovedCryptoTradeClassifier(nn.Module):
    """
    Improved neural network with better regularization and architecture.
    """
    
    def __init__(self, input_dim: int, num_classes: int = 3, 
                 dropout_rate: float = 0.5, l2_lambda: float = 0.01):
        """
        Initialize improved model with better regularization.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            dropout_rate: Dropout probability (increased for regularization)
            l2_lambda: L2 regularization strength
        """
        super(ImprovedCryptoTradeClassifier, self).__init__()
        
        self.l2_lambda = l2_lambda
        
        # Smaller, more regularized architecture
        hidden_dims = [64, 32, 16]  # Smaller than original to reduce overfitting
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer
            linear = nn.Linear(prev_dim, hidden_dim)
            
            # Initialize weights properly
            nn.init.xavier_normal_(linear.weight)
            nn.init.constant_(linear.bias, 0)
            
            layers.append(linear)
            
            # Batch normalization
            layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            layers.append(nn.ReLU())
            
            # Progressive dropout (more in later layers)
            dropout_prob = dropout_rate * (1 + i * 0.2)
            layers.append(nn.Dropout(min(dropout_prob, 0.8)))
            
            prev_dim = hidden_dim
        
        # Output layer
        output_layer = nn.Linear(prev_dim, num_classes)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.constant_(output_layer.bias, 0)
        layers.append(output_layer)
        
        self.model = nn.Sequential(*layers)
        
        # Log model info
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Improved model created with {total_params:,} parameters")
        logger.info(f"Architecture: {input_dim} -> {' -> '.join(map(str, hidden_dims))} -> {num_classes}")
        logger.info(f"Regularization: dropout={dropout_rate}, L2={l2_lambda}")
    
    def forward(self, x):
        """Forward pass."""
        return self.model(x)
    
    def get_l2_loss(self):
        """Calculate L2 regularization loss."""
        l2_loss = 0
        for param in self.parameters():
            l2_loss += torch.sum(param ** 2)
        return self.l2_lambda * l2_loss


class OverfittingFixer:
    """
    Main class for implementing overfitting fixes.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the overfitting fixer."""
        logger.info("Initializing Overfitting Fixer...")
        
        # Load configuration
        load_dotenv()
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.scaler = RobustScaler()  # More robust to outliers
        self.feature_selector = None
        self.selected_features = None
        
        logger.info("Overfitting Fixer initialized")
    
    def load_and_preprocess_data(self):
        """Load and preprocess the training data with improved methods."""
        logger.info("Loading and preprocessing data...")
        
        # Load data
        features_path = self.config['features']['output']['features_file']
        df = pd.read_csv(features_path)
        
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} columns")
        
        # Remove any potential data leakage features
        leakage_keywords = ['exit', 'sell', 'outcome', 'result', 'roi', 'pnl', 'profit', 'loss']
        leaky_features = []
        
        for col in df.columns:
            if any(keyword in col.lower() for keyword in leakage_keywords):
                leaky_features.append(col)
        
        if leaky_features:
            logger.warning(f"Removing {len(leaky_features)} potentially leaky features: {leaky_features}")
            df = df.drop(columns=leaky_features)
        
        # Separate features and labels
        if 'label_3cls' not in df.columns:
            raise ValueError("Label column 'label_3cls' not found")
        
        # Get feature columns
        feature_cols = [col for col in df.columns 
                       if col not in ['label_3cls', 'trade_id', 'id']]
        
        X = df[feature_cols].values
        y = df['label_3cls'].values
        
        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Labels shape: {y.shape}")
        
        # Advanced preprocessing
        X_processed = self._advanced_preprocessing(X, feature_cols)
        
        # Feature selection
        X_selected, selected_features = self._select_best_features(X_processed, y, feature_cols)
        
        # Store selected features for later use
        self.selected_features = selected_features
        
        logger.info(f"Selected {len(selected_features)} best features")
        logger.info(f"Final feature shape: {X_selected.shape}")
        
        return X_selected, y, selected_features
    
    def _advanced_preprocessing(self, X: np.ndarray, feature_names: list) -> np.ndarray:
        """Apply advanced preprocessing techniques."""
        logger.info("Applying advanced preprocessing...")
        
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(X, columns=feature_names)
        
        # 1. Handle infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # 2. Handle missing values with more sophisticated imputation
        for col in df.columns:
            if df[col].isnull().any():
                # Use median for numeric columns
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                logger.debug(f"Filled {col} missing values with median: {median_val}")
        
        # 3. Remove constant features
        constant_features = []
        for col in df.columns:
            if df[col].nunique() <= 1:
                constant_features.append(col)
        
        if constant_features:
            logger.info(f"Removing {len(constant_features)} constant features")
            df = df.drop(columns=constant_features)
        
        # 4. Cap extreme outliers more aggressively
        for col in df.columns:
            Q1 = df[col].quantile(0.05)  # More aggressive than 0.25
            Q3 = df[col].quantile(0.95)  # More aggressive than 0.75
            IQR = Q3 - Q1
            
            if IQR > 0:
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Count outliers before capping
                outliers_before = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                
                # Cap outliers
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                
                if outliers_before > 0:
                    logger.debug(f"Capped {outliers_before} outliers in {col}")
        
        # 5. Apply robust scaling
        X_scaled = self.scaler.fit_transform(df.values)
        
        logger.info("Advanced preprocessing complete")
        return X_scaled
    
    def _select_best_features(self, X: np.ndarray, y: np.ndarray, 
                             feature_names: list) -> tuple:
        """Select the best features to reduce overfitting."""
        logger.info("Selecting best features...")
        
        # Method 1: Statistical feature selection
        k_best = min(15, X.shape[1])  # Select top 15 features or all if less
        selector_stats = SelectKBest(score_func=f_classif, k=k_best)
        X_stats = selector_stats.fit_transform(X, y)
        stats_features = [feature_names[i] for i in selector_stats.get_support(indices=True)]
        
        # Method 2: Random Forest feature importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        feature_importance = rf.feature_importances_
        
        # Get top features by importance
        top_rf_indices = np.argsort(feature_importance)[-k_best:]
        rf_features = [feature_names[i] for i in top_rf_indices]
        
        # Method 3: Recursive Feature Elimination
        estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        rfe_selector = RFE(estimator, n_features_to_select=k_best, step=1)
        rfe_selector.fit(X, y)
        rfe_features = [feature_names[i] for i in rfe_selector.get_support(indices=True)]
        
        # Combine methods - use features selected by at least 2 methods
        all_selected = stats_features + rf_features + rfe_features
        feature_counts = {feat: all_selected.count(feat) for feat in set(all_selected)}
        
        # Keep features selected by at least 2 methods
        final_features = [feat for feat, count in feature_counts.items() if count >= 2]
        
        # If too few features, add top RF features
        if len(final_features) < 8:
            final_features = rf_features[:15]
        
        # Get final feature indices
        final_indices = [feature_names.index(feat) for feat in final_features]
        X_selected = X[:, final_indices]
        
        logger.info(f"Feature selection methods:")
        logger.info(f"  Statistical: {len(stats_features)} features")
        logger.info(f"  Random Forest: {len(rf_features)} features")
        logger.info(f"  RFE: {len(rfe_features)} features")
        logger.info(f"  Final: {len(final_features)} features")
        
        # Log top features
        logger.info("Selected features:")
        for i, feat in enumerate(final_features[:10], 1):
            importance = feature_importance[feature_names.index(feat)]
            logger.info(f"  {i:2d}. {feat}: {importance:.4f}")
        
        return X_selected, final_features
    
    def create_improved_model(self, input_dim: int) -> ImprovedCryptoTradeClassifier:
        """Create the improved model architecture."""
        logger.info("Creating improved model architecture...")
        
        model = ImprovedCryptoTradeClassifier(
            input_dim=input_dim,
            num_classes=3,
            dropout_rate=0.5,  # Higher dropout for regularization
            l2_lambda=0.01     # L2 regularization
        ).to(self.device)
        
        return model
    
    def train_with_cross_validation(self, X: np.ndarray, y: np.ndarray, 
                                   model: ImprovedCryptoTradeClassifier) -> dict:
        """Train model with proper cross-validation."""
        logger.info("Training with cross-validation...")
        
        # Create stratified folds
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        fold_results = []
        best_model_state = None
        best_val_score = -float('inf')
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            logger.info(f"Training fold {fold}/5...")
            
            # Split data
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Create datasets
            train_dataset = TradingDataset(X_train_fold, y_train_fold)
            val_dataset = TradingDataset(X_val_fold, y_val_fold)
            
            # Create data loaders with class balancing
            class_weights = compute_class_weight('balanced', 
                                               classes=np.unique(y_train_fold), 
                                               y=y_train_fold)
            sample_weights = [class_weights[label] for label in y_train_fold]
            sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
            
            train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            
            # Reset model for this fold
            model = self.create_improved_model(X.shape[1])
            
            # Train this fold
            fold_result = self._train_single_fold(model, train_loader, val_loader, 
                                                 class_weights, fold)
            fold_results.append(fold_result)
            
            # Save best model
            if fold_result['best_val_score'] > best_val_score:
                best_val_score = fold_result['best_val_score']
                best_model_state = fold_result['best_model_state']
        
        # Calculate cross-validation statistics
        cv_results = {
            'fold_results': fold_results,
            'mean_val_accuracy': np.mean([r['best_val_score'] for r in fold_results]),
            'std_val_accuracy': np.std([r['best_val_score'] for r in fold_results]),
            'mean_train_accuracy': np.mean([r['best_train_score'] for r in fold_results]),
            'std_train_accuracy': np.std([r['best_train_score'] for r in fold_results]),
            'best_model_state': best_model_state
        }
        
        # Calculate overfitting indicator
        train_val_gap = cv_results['mean_train_accuracy'] - cv_results['mean_val_accuracy']
        cv_results['overfitting_gap'] = train_val_gap
        
        logger.info(f"Cross-validation results:")
        logger.info(f"  Mean validation accuracy: {cv_results['mean_val_accuracy']:.4f} ± {cv_results['std_val_accuracy']:.4f}")
        logger.info(f"  Mean training accuracy: {cv_results['mean_train_accuracy']:.4f} ± {cv_results['std_train_accuracy']:.4f}")
        logger.info(f"  Overfitting gap: {train_val_gap:.4f}")
        
        if train_val_gap > 0.1:
            logger.warning("Still some overfitting detected - consider further regularization")
        else:
            logger.info("✅ Overfitting successfully reduced!")
        
        return cv_results
    
    def _train_single_fold(self, model: ImprovedCryptoTradeClassifier, 
                          train_loader: DataLoader, val_loader: DataLoader,
                          class_weights: np.ndarray, fold: int) -> dict:
        """Train a single fold."""
        
        # Setup training
        weight_tensor = torch.FloatTensor(class_weights).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        
        # Use Adam with weight decay for additional regularization
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6
        )
        
        # Early stopping
        best_val_score = -float('inf')
        best_train_score = -float('inf')
        best_model_state = None
        patience_counter = 0
        max_patience = 15  # Increased patience
        
        # Training loop
        for epoch in range(100):  # Max 100 epochs per fold
            # Training phase
            model.train()
            train_correct = 0
            train_total = 0
            train_loss_total = 0
            
            for batch_features, batch_labels in train_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = model(batch_features)
                ce_loss = criterion(outputs, batch_labels)
                l2_loss = model.get_l2_loss()
                total_loss = ce_loss + l2_loss
                
                total_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                # Statistics
                train_loss_total += total_loss.item() * batch_features.size(0)
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_labels.size(0)
                train_correct += (predicted == batch_labels).sum().item()
            
            train_accuracy = train_correct / train_total
            
            # Validation phase
            model.eval()
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_features, batch_labels in val_loader:
                    batch_features = batch_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = model(batch_features)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_labels.size(0)
                    val_correct += (predicted == batch_labels).sum().item()
            
            val_accuracy = val_correct / val_total
            
            # Update learning rate
            scheduler.step(val_accuracy)
            
            # Early stopping check
            if val_accuracy > best_val_score:
                best_val_score = val_accuracy
                best_train_score = train_accuracy
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Log every 10 epochs
            if epoch % 10 == 0:
                logger.debug(f"  Fold {fold}, Epoch {epoch}: "
                           f"Train Acc: {train_accuracy:.4f}, "
                           f"Val Acc: {val_accuracy:.4f}")
            
            # Early stopping
            if patience_counter >= max_patience:
                logger.debug(f"  Fold {fold}: Early stopping at epoch {epoch}")
                break
        
        return {
            'best_val_score': best_val_score,
            'best_train_score': best_train_score,
            'best_model_state': best_model_state,
            'epochs_trained': epoch + 1
        }
    
    def save_improved_model(self, model_state: dict, selected_features: list):
        """Save the improved model and related artifacts."""
        logger.info("Saving improved model...")
        
        # Create output directory
        output_dir = "improved_model"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model checkpoint
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = os.path.join(output_dir, f'improved_model_{timestamp}.pth')
        
        checkpoint = {
            'model_state_dict': model_state,
            'input_dim': len(selected_features),
            'selected_features': selected_features,
            'model_config': {
                'architecture': 'ImprovedCryptoTradeClassifier',
                'regularization': {
                    'dropout_rate': 0.5,
                    'l2_lambda': 0.01,
                    'weight_decay': 0.01
                },
                'hidden_dims': [64, 32, 16]
            },
            'timestamp': timestamp
        }
        
        torch.save(checkpoint, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        # Save scaler
        scaler_path = os.path.join(output_dir, f'improved_scaler_{timestamp}.pkl')
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"Scaler saved to: {scaler_path}")
        
        # Save selected features
        features_path = os.path.join(output_dir, f'selected_features_{timestamp}.pkl')
        joblib.dump(selected_features, features_path)
        logger.info(f"Selected features saved to: {features_path}")
        
        # Update config file to point to new model
        updated_config = self.config.copy()
        updated_config['inference']['model_path'] = model_path
        updated_config['features']['output']['scaler_file'] = scaler_path
        
        config_path = os.path.join(output_dir, f'improved_config_{timestamp}.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(updated_config, f)
        logger.info(f"Updated config saved to: {config_path}")
        
        return {
            'model_path': model_path,
            'scaler_path': scaler_path,
            'features_path': features_path,
            'config_path': config_path
        }
    
    def run_complete_fix(self):
        """Run the complete overfitting fix process."""
        logger.info("="*60)
        logger.info("STARTING OVERFITTING FIX PROCESS")
        logger.info("="*60)
        
        try:
            # Step 1: Load and preprocess data
            logger.info("\n1. Loading and preprocessing data...")
            X, y, selected_features = self.load_and_preprocess_data()
            
            # Step 2: Create improved model
            logger.info("\n2. Creating improved model architecture...")
            model = self.create_improved_model(X.shape[1])
            
            # Step 3: Train with cross-validation
            logger.info("\n3. Training with cross-validation...")
            cv_results = self.train_with_cross_validation(X, y, model)
            
            # Step 4: Save improved model
            logger.info("\n4. Saving improved model...")
            saved_paths = self.save_improved_model(
                cv_results['best_model_state'], 
                selected_features
            )
            
            # Step 5: Generate report
            logger.info("\n5. Generating improvement report...")
            self._generate_improvement_report(cv_results, saved_paths)
            
            logger.info("\n" + "="*60)
            logger.info("OVERFITTING FIX PROCESS COMPLETE!")
            logger.info("="*60)
            
            return {
                'cv_results': cv_results,
                'saved_paths': saved_paths,
                'selected_features': selected_features
            }
            
        except Exception as e:
            logger.error(f"Overfitting fix process failed: {e}")
            raise
    
    def _generate_improvement_report(self, cv_results: dict, saved_paths: dict):
        """Generate a report on the improvements made."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = f'overfitting_fix_report_{timestamp}.txt'
        
        with open(report_path, 'w') as f:
            f.write("OVERFITTING FIX REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("IMPROVEMENTS IMPLEMENTED:\n")
            f.write("- Removed potentially leaky features\n")
            f.write("- Advanced outlier handling and preprocessing\n")
            f.write("- Feature selection using multiple methods\n")
            f.write("- Smaller, more regularized model architecture\n")
            f.write("- Increased dropout and L2 regularization\n")
            f.write("- Cross-validation for robust evaluation\n")
            f.write("- Early stopping with increased patience\n")
            f.write("- Class balancing with weighted sampling\n\n")
            
            f.write("CROSS-VALIDATION RESULTS:\n")
            f.write(f"Mean Validation Accuracy: {cv_results['mean_val_accuracy']:.4f} ± {cv_results['std_val_accuracy']:.4f}\n")
            f.write(f"Mean Training Accuracy: {cv_results['mean_train_accuracy']:.4f} ± {cv_results['std_train_accuracy']:.4f}\n")
            f.write(f"Overfitting Gap: {cv_results['overfitting_gap']:.4f}\n\n")
            
            if cv_results['overfitting_gap'] < 0.1:
                f.write("✅ OVERFITTING SUCCESSFULLY REDUCED!\n")
            else:
                f.write("⚠️  Some overfitting may still remain\n")
            
            f.write("\nSAVED FILES:\n")
            for key, path in saved_paths.items():
                f.write(f"{key}: {path}\n")
            
            f.write("\nNEXT STEPS:\n")
            f.write("1. Test the improved model on fresh data\n")
            f.write("2. Update the inference pipeline to use new model\n")
            f.write("3. Monitor performance on real-world data\n")
            f.write("4. Consider retraining with more diverse data if needed\n")
        
        logger.info(f"Improvement report saved to: {report_path}")


async def main():
    """Main entry point."""
    try:
        fixer = OverfittingFixer()
        results = fixer.run_complete_fix()
        
        print("\n" + "="*60)
        print("OVERFITTING FIX SUMMARY")
        print("="*60)
        
        cv_results = results['cv_results']
        print(f"🎯 Cross-Validation Results:")
        print(f"   Validation Accuracy: {cv_results['mean_val_accuracy']:.3f} ± {cv_results['std_val_accuracy']:.3f}")
        print(f"   Training Accuracy: {cv_results['mean_train_accuracy']:.3f} ± {cv_results['std_train_accuracy']:.3f}")
        print(f"   Overfitting Gap: {cv_results['overfitting_gap']:.3f}")
        
        if cv_results['overfitting_gap'] < 0.1:
            print("✅ Overfitting successfully reduced!")
        else:
            print("⚠️  Some overfitting may still remain")
        
        print(f"\n📁 Improved model saved to:")
        for key, path in results['saved_paths'].items():
            print(f"   {key}: {path}")
        
        print(f"\n🔧 Selected {len(results['selected_features'])} best features")
        
    except Exception as e:
        logger.error(f"Overfitting fix failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    import asyncio
    asyncio.run(main()) 