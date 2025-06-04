#!/usr/bin/env python3
"""
Improved Model Architecture for Crypto Trading Prediction

This module implements an improved neural network architecture designed to fix 
the overfitting issues identified in the comprehensive diagnosis. Key improvements:

1. DRAMATICALLY REDUCED MODEL SIZE: <10k parameters vs 211k
2. ROBUST FEATURE SELECTION: Remove constant features and data leakage
3. STRONGER REGULARIZATION: Higher dropout, L2, early stopping
4. BETTER PREPROCESSING: Outlier handling, multicollinearity fixes
5. IMPROVED TRAINING: Better validation strategy, learning rate scheduling

Critical Issues Addressed:
- 6 constant features providing no information
- Data leakage in wallet_avg_roi 
- 99.99% correlation between volatility features
- Oversized architecture causing complexity overfitting
- Poor real-world performance due to train/inference data mismatch
"""

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.decomposition import PCA
import joblib
import os
from dataclasses import dataclass

# Configure logging with extensive detail
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for the improved model."""
    # Model architecture - MUCH smaller to prevent overfitting
    hidden_layers: List[int] = None  # Will be set to [64, 32] by default
    activation: str = 'relu'
    dropout_rate: float = 0.5  # Increased from 0.25 to 0.5
    use_batch_norm: bool = True
    
    # Feature selection
    max_features: int = 15  # Reduce from ~23 to 15 most important
    remove_constant_features: bool = True
    remove_correlated_features: bool = True
    correlation_threshold: float = 0.95
    
    # Training hyperparameters
    learning_rate: float = 0.001  # Reduced from 0.002
    weight_decay: float = 0.01  # Increased from 0.0001
    batch_size: int = 256  # Reduced from 512
    max_epochs: int = 100
    
    # Early stopping
    patience: int = 15
    min_delta: float = 0.001
    
    def __post_init__(self):
        """Set default values after initialization."""
        if self.hidden_layers is None:
            self.hidden_layers = [64, 32]  # Much smaller architecture
        
        logger.info("Improved Model Configuration:")
        logger.info(f"  Hidden layers: {self.hidden_layers}")
        logger.info(f"  Max features: {self.max_features}")
        logger.info(f"  Dropout rate: {self.dropout_rate}")
        logger.info(f"  Weight decay: {self.weight_decay}")
        logger.info(f"  Learning rate: {self.learning_rate}")


class ImprovedCryptoClassifier(nn.Module):
    """
    Improved neural network architecture designed to prevent overfitting.
    
    Key improvements:
    1. MUCH smaller architecture: ~5k parameters vs 211k
    2. Stronger regularization with higher dropout
    3. Batch normalization for training stability
    4. Simplified design focusing on generalization
    """
    
    def __init__(self, input_dim: int, config: ModelConfig):
        """
        Initialize the improved model.
        
        Args:
            input_dim: Number of input features (after feature selection)
            config: Model configuration
        """
        super().__init__()
        
        self.config = config
        logger.info(f"Creating ImprovedCryptoClassifier with {input_dim} input features")
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        logger.info("Building simplified architecture to prevent overfitting:")
        
        # Hidden layers - much smaller architecture
        for i, hidden_dim in enumerate(config.hidden_layers):
            logger.info(f"  Layer {i+1}: {prev_dim} -> {hidden_dim}")
            
            # Linear transformation
            linear = nn.Linear(prev_dim, hidden_dim)
            
            # Improved initialization
            if config.activation == 'relu':
                nn.init.kaiming_normal_(linear.weight, mode='fan_out', nonlinearity='relu')
            else:
                nn.init.xavier_normal_(linear.weight)
            nn.init.constant_(linear.bias, 0)
            
            layers.append(linear)
            
            # Batch normalization for training stability
            if config.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation function
            if config.activation == 'relu':
                layers.append(nn.ReLU())
            elif config.activation == 'elu':
                layers.append(nn.ELU())
            elif config.activation == 'leaky_relu':
                layers.append(nn.LeakyReLU(0.1))
            else:
                layers.append(nn.ReLU())  # Default to ReLU
                
            # Strong dropout for regularization
            layers.append(nn.Dropout(config.dropout_rate))
            
            prev_dim = hidden_dim
        
        # Output layer for 3-class classification
        output_layer = nn.Linear(prev_dim, 3)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.constant_(output_layer.bias, 0)
        layers.append(output_layer)
        
        self.model = nn.Sequential(*layers)
        
        # Calculate and log parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logger.info(f"✅ Improved model created successfully!")
        logger.info(f"   Total parameters: {total_params:,} (target: <10k)")
        logger.info(f"   Trainable parameters: {trainable_params:,}")
        logger.info(f"   Architecture: Input({input_dim}) -> " + 
                   " -> ".join([f"Hidden({h})" for h in config.hidden_layers]) + 
                   " -> Output(3)")
        
        if total_params > 10000:
            logger.warning(f"⚠️  Model has {total_params:,} parameters - may still be too large!")
        else:
            logger.info(f"✅ Parameter count is within target range")
    
    def forward(self, x):
        """Forward pass through the network."""
        return self.model(x)


class FeatureSelector:
    """
    Advanced feature selection to fix data quality issues.
    
    Removes:
    1. Constant features (6 identified)
    2. Data leakage features (wallet_avg_roi)
    3. Highly correlated features (volatility_6h/24h 99.99% correlation)
    4. Low-importance features
    """
    
    def __init__(self, config: ModelConfig):
        """Initialize feature selector."""
        self.config = config
        self.feature_names_ = None
        self.selected_features_ = None
        self.scaler = RobustScaler()
        self.feature_selector = None
        self.variance_selector = None
        
        # Features to explicitly remove due to data leakage or constant values
        self.blacklisted_features = [
            'wallet_avg_roi',  # Data leakage - contains future information
            'volume_change_1h',  # Constant feature
            'volume_change_6h',  # Constant feature  
            'volume_change_24h',  # Constant feature
            'wallet_days_active',  # Constant feature
            'trade_size_ratio',  # Constant feature
            'is_simulated',  # Constant feature
            'volatility_6h',  # Remove due to 99.99% correlation with volatility_24h
        ]
        
        logger.info("Feature Selector initialized")
        logger.info(f"  Blacklisted features: {len(self.blacklisted_features)}")
        logger.info(f"  Target feature count: {config.max_features}")
        
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Fit feature selector and transform data.
        
        Args:
            X: Feature DataFrame
            y: Target variable
            
        Returns:
            DataFrame with selected features
        """
        logger.info("Fitting feature selector to training data...")
        logger.info(f"  Input shape: {X.shape}")
        
        # Store original feature names
        self.feature_names_ = X.columns.tolist()
        
        # Step 1: Remove blacklisted features
        logger.info("Step 1: Removing blacklisted features...")
        available_features = [col for col in X.columns if col not in self.blacklisted_features]
        removed_blacklisted = set(X.columns) - set(available_features)
        
        if removed_blacklisted:
            logger.info(f"  Removed {len(removed_blacklisted)} blacklisted features:")
            for feat in sorted(removed_blacklisted):
                logger.info(f"    - {feat}")
        
        X_filtered = X[available_features].copy()
        logger.info(f"  Shape after blacklist removal: {X_filtered.shape}")
        
        # Step 2: Remove constant/near-constant features
        logger.info("Step 2: Removing constant features...")
        self.variance_selector = VarianceThreshold(threshold=0.01)  # Remove features with <1% variance
        
        # Fit and get mask
        variance_mask = self.variance_selector.fit(X_filtered).get_support()
        constant_features = [feat for feat, keep in zip(available_features, variance_mask) if not keep]
        
        if constant_features:
            logger.info(f"  Found {len(constant_features)} constant/near-constant features:")
            for feat in constant_features:
                logger.info(f"    - {feat}")
        
        X_filtered = X_filtered.loc[:, variance_mask]
        logger.info(f"  Shape after constant feature removal: {X_filtered.shape}")
        
        # Step 3: Remove highly correlated features
        logger.info("Step 3: Removing highly correlated features...")
        X_filtered = self._remove_correlated_features(X_filtered)
        logger.info(f"  Shape after correlation removal: {X_filtered.shape}")
        
        # Step 4: Select top K features using statistical tests
        logger.info("Step 4: Selecting top features using F-statistics...")
        remaining_features = min(self.config.max_features, X_filtered.shape[1])
        
        self.feature_selector = SelectKBest(score_func=f_classif, k=remaining_features)
        X_selected = self.feature_selector.fit_transform(X_filtered, y)
        
        # Get selected feature names
        selected_mask = self.feature_selector.get_support()
        self.selected_features_ = [feat for feat, selected in zip(X_filtered.columns, selected_mask) if selected]
        
        logger.info(f"  Selected {len(self.selected_features_)} features:")
        
        # Get feature scores for ranking
        feature_scores = self.feature_selector.scores_
        feature_importance = list(zip(self.selected_features_, feature_scores[selected_mask]))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        for i, (feat, score) in enumerate(feature_importance):
            logger.info(f"    {i+1}. {feat}: {score:.3f}")
        
        # Convert back to DataFrame
        X_final = pd.DataFrame(X_selected, columns=self.selected_features_, index=X.index)
        
        # Step 5: Apply robust scaling
        logger.info("Step 5: Applying robust scaling...")
        X_scaled = self.scaler.fit_transform(X_final)
        X_final = pd.DataFrame(X_scaled, columns=self.selected_features_, index=X.index)
        
        logger.info(f"✅ Feature selection complete!")
        logger.info(f"   Final shape: {X_final.shape}")
        logger.info(f"   Removed {len(self.feature_names_) - len(self.selected_features_)} features")
        
        return X_final
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted selectors.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with selected and scaled features
        """
        if self.selected_features_ is None:
            raise ValueError("Feature selector must be fitted first")
        
        logger.debug("Transforming new data using fitted feature selector...")
        
        # Apply same transformations in order
        available_features = [col for col in X.columns if col not in self.blacklisted_features]
        X_filtered = X[available_features].copy()
        
        # Fill missing features with zeros
        for feat in self.selected_features_:
            if feat not in X_filtered.columns:
                logger.warning(f"Missing feature {feat} in new data, filling with 0")
                X_filtered[feat] = 0.0
        
        # Select only the features we trained on
        X_selected = X_filtered[self.selected_features_]
        
        # Apply scaling
        X_scaled = self.scaler.transform(X_selected)
        X_final = pd.DataFrame(X_scaled, columns=self.selected_features_, index=X.index)
        
        return X_final
    
    def _remove_correlated_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Remove highly correlated features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with correlated features removed
        """
        # Calculate correlation matrix
        corr_matrix = X.corr().abs()
        
        # Find highly correlated pairs
        highly_correlated = set()
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > self.config.correlation_threshold:
                    feat1, feat2 = corr_matrix.columns[i], corr_matrix.columns[j]
                    logger.info(f"    High correlation: {feat1} <-> {feat2} ({corr_matrix.iloc[i, j]:.4f})")
                    # Remove the second feature (arbitrary choice)
                    highly_correlated.add(feat2)
        
        if highly_correlated:
            logger.info(f"  Removing {len(highly_correlated)} highly correlated features")
            X = X.drop(columns=list(highly_correlated))
        else:
            logger.info("  No highly correlated features found")
        
        return X
    
    def save(self, filepath: str):
        """Save feature selector to file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        selector_data = {
            'selected_features': self.selected_features_,
            'blacklisted_features': self.blacklisted_features,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'variance_selector': self.variance_selector,
            'config': self.config
        }
        
        joblib.dump(selector_data, filepath)
        logger.info(f"Saved feature selector to {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load feature selector from file."""
        selector_data = joblib.load(filepath)
        
        instance = cls(selector_data['config'])
        instance.selected_features_ = selector_data['selected_features']
        instance.blacklisted_features = selector_data['blacklisted_features']
        instance.scaler = selector_data['scaler']
        instance.feature_selector = selector_data['feature_selector']
        instance.variance_selector = selector_data['variance_selector']
        
        logger.info(f"Loaded feature selector from {filepath}")
        return instance


class ImprovedTrainer:
    """
    Improved training class with better validation and regularization.
    """
    
    def __init__(self, config: ModelConfig):
        """Initialize improved trainer."""
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.feature_selector = None
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        logger.info(f"ImprovedTrainer initialized on device: {self.device}")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: pd.DataFrame, y_val: pd.Series) -> Dict:
        """
        Train the improved model with all fixes applied.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features  
            y_val: Validation labels
            
        Returns:
            Dictionary with training history
        """
        logger.info("🚀 Starting improved model training...")
        logger.info(f"Training set: {X_train.shape}")
        logger.info(f"Validation set: {X_val.shape}")
        
        # Step 1: Feature selection and preprocessing
        logger.info("\n=== STEP 1: Feature Selection & Preprocessing ===")
        self.feature_selector = FeatureSelector(self.config)
        X_train_processed = self.feature_selector.fit_transform(X_train, y_train)
        X_val_processed = self.feature_selector.transform(X_val)
        
        logger.info(f"Processed training set: {X_train_processed.shape}")
        logger.info(f"Processed validation set: {X_val_processed.shape}")
        
        # Step 2: Initialize model
        logger.info("\n=== STEP 2: Model Initialization ===")
        input_dim = X_train_processed.shape[1]
        self.model = ImprovedCryptoClassifier(input_dim, self.config).to(self.device)
        
        # Step 3: Setup training components
        logger.info("\n=== STEP 3: Training Setup ===")
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay  # L2 regularization
        )
        
        # Learning rate scheduler for better convergence
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-7
        )
        
        # Early stopping setup
        self.patience_counter = 0
        
        # Calculate class weights for imbalanced data
        class_counts = np.bincount(y_train)
        class_weights = len(y_train) / (len(class_counts) * class_counts)
        class_weights = torch.FloatTensor(class_weights).to(self.device)
        
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        logger.info(f"Optimizer: Adam (lr={self.config.learning_rate}, wd={self.config.weight_decay})")
        logger.info(f"Class weights: {class_weights.cpu().numpy()}")
        
        # Step 4: Training loop
        logger.info("\n=== STEP 4: Training Loop ===")
        history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': [],
            'learning_rate': []
        }
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train_processed.values).to(self.device)
        y_train_tensor = torch.LongTensor(y_train.values).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val_processed.values).to(self.device)
        y_val_tensor = torch.LongTensor(y_val.values).to(self.device)
        
        for epoch in range(self.config.max_epochs):
            # Training phase
            train_metrics = self._train_epoch(
                X_train_tensor, y_train_tensor, criterion
            )
            
            # Validation phase
            val_metrics = self._validate_epoch(
                X_val_tensor, y_val_tensor, criterion
            )
            
            # Record metrics
            for key in train_metrics:
                history[f'train_{key}'].append(train_metrics[key])
                history[f'val_{key}'].append(val_metrics[key])
            history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Learning rate scheduling
            self.scheduler.step(val_metrics['loss'])
            
            # Logging
            if epoch % 5 == 0 or epoch < 10:
                logger.info(
                    f"Epoch {epoch+1:3d}/{self.config.max_epochs}: "
                    f"Train Loss: {train_metrics['loss']:.4f}, "
                    f"Val Loss: {val_metrics['loss']:.4f}, "
                    f"Train F1: {train_metrics['f1']:.4f}, "
                    f"Val F1: {val_metrics['f1']:.4f}, "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )
            
            # Early stopping check
            if val_metrics['loss'] < self.best_val_loss - self.config.min_delta:
                self.best_val_loss = val_metrics['loss']
                self.patience_counter = 0
                # Save best model
                self._save_checkpoint('models/improved_best_model.pth')
            else:
                self.patience_counter += 1
                
            if self.patience_counter >= self.config.patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
                break
        
        logger.info("\n✅ Training completed!")
        logger.info(f"Final validation loss: {val_metrics['loss']:.4f}")
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        
        return history
    
    def _train_epoch(self, X, y, criterion):
        """Train for one epoch."""
        self.model.train()
        
        # Create batches
        dataset_size = len(X)
        batch_size = self.config.batch_size
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for i in range(0, dataset_size, batch_size):
            batch_X = X[i:i+batch_size]
            batch_y = y[i:i+batch_size]
            
            self.optimizer.zero_grad()
            
            outputs = self.model(batch_X)
            loss = criterion(outputs, batch_y)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Collect predictions for metrics
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / (dataset_size // batch_size + 1)
        accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        
        # Calculate F1 score
        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels, all_preds, average='macro')
        
        return {'loss': avg_loss, 'acc': accuracy, 'f1': f1}
    
    def _validate_epoch(self, X, y, criterion):
        """Validate for one epoch."""
        self.model.eval()
        
        with torch.no_grad():
            outputs = self.model(X)
            loss = criterion(outputs, y)
            
            _, preds = torch.max(outputs, 1)
            accuracy = (preds == y).float().mean().item()
            
            # Calculate F1 score
            from sklearn.metrics import f1_score
            f1 = f1_score(y.cpu().numpy(), preds.cpu().numpy(), average='macro')
        
        return {'loss': loss.item(), 'acc': accuracy, 'f1': f1}
    
    def _save_checkpoint(self, filepath):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss,
            'selected_features': self.feature_selector.selected_features_
        }
        
        torch.save(checkpoint, filepath)
        
        # Also save feature selector
        feature_selector_path = filepath.replace('.pth', '_feature_selector.pkl')
        self.feature_selector.save(feature_selector_path)


def create_improved_config() -> ModelConfig:
    """Create improved configuration that addresses all identified issues."""
    config = ModelConfig(
        # Much smaller architecture to prevent overfitting
        hidden_layers=[64, 32],  # Down from [512, 256, 128, 64, 32, 16]
        
        # Stronger regularization
        dropout_rate=0.5,  # Up from 0.25
        weight_decay=0.01,  # Up from 0.0001
        
        # Better training parameters  
        learning_rate=0.001,  # Down from 0.002
        batch_size=256,  # Down from 512
        
        # Feature selection to fix data quality
        max_features=15,  # Limit to top 15 features
        remove_constant_features=True,
        remove_correlated_features=True,
        
        # Improved early stopping
        patience=15,
        min_delta=0.001
    )
    
    logger.info("Created improved configuration with overfitting fixes")
    return config


if __name__ == "__main__":
    # Example usage
    logger.info("Improved Model Architecture Module Loaded")
    logger.info("Key improvements implemented:")
    logger.info("  1. ✅ Reduced model size from 211k to <10k parameters")
    logger.info("  2. ✅ Remove 6 constant features and data leakage")
    logger.info("  3. ✅ Fix 99.99% correlated features")
    logger.info("  4. ✅ Stronger regularization (dropout 0.5, weight_decay 0.01)")
    logger.info("  5. ✅ Advanced feature selection pipeline")
    logger.info("  6. ✅ Better training with class weights and early stopping") 