#!/usr/bin/env python3
"""
Model Training Script for Crypto Swap Trade Outcome Classification

This script trains a neural network model on the engineered features
to classify trades into three outcome categories (negative, neutral, positive).

The training includes:
- Class weighting for imbalanced data
- Early stopping to prevent overfitting
- Model checkpointing to save best weights
- Comprehensive evaluation metrics
"""

import os
import sys
import json
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Data processing imports
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report, balanced_accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# Configuration imports
from dotenv import load_dotenv
import yaml

# Progress bar
from tqdm import tqdm

# Type hints
from typing import Dict, List, Optional, Tuple, Any

# Configure logging with color support
try:
    import colorlog
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'red,bg_white',
        }
    ))
    logger = colorlog.getLogger(__name__)
    logger.addHandler(handler)
except ImportError:
    # Fallback to standard logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)


class TradingDataset(Dataset):
    """
    PyTorch Dataset for crypto trading data.
    
    Handles loading and serving batches of features and labels.
    """
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Initialize the dataset.
        
        Args:
            features: Numpy array of features
            labels: Numpy array of labels
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        
        logger.debug(f"Created dataset with {len(self.features)} samples")
        logger.debug(f"Feature shape: {self.features.shape}")
        logger.debug(f"Label distribution: {np.bincount(labels)}")
    
    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.features)
    
    def __getitem__(self, idx):
        """
        Get a single sample.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (features, label)
        """
        return self.features[idx], self.labels[idx]


class CryptoTradeClassifier(nn.Module):
    """
    Neural network model for classifying crypto trades.
    
    Enhanced multi-layer perceptron with:
    - Deeper architecture for better feature extraction
    - Batch normalization for training stability
    - Dropout for regularization
    - Optional residual connections for very deep networks
    """
    
    def __init__(self, input_dim: int, hidden_layers: List[int], 
                 num_classes: int = 3, dropout_rate: float = 0.3,
                 activation: str = 'relu', use_residual: bool = False):
        """
        Initialize the model.
        
        Args:
            input_dim: Number of input features
            hidden_layers: List of hidden layer sizes
            num_classes: Number of output classes
            dropout_rate: Dropout probability
            activation: Activation function ('relu', 'tanh', 'sigmoid', 'leaky_relu', 'elu')
            use_residual: Whether to use residual connections (for very deep networks)
        """
        super(CryptoTradeClassifier, self).__init__()
        
        self.use_residual = use_residual
        
        # Select activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.1)
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            logger.warning(f"Unknown activation: {activation}, using ReLU")
            self.activation = nn.ReLU()
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        # Store dimensions for residual connections
        self.layer_dims = [input_dim] + hidden_layers
        
        # Add hidden layers
        for i, hidden_dim in enumerate(hidden_layers):
            # Linear layer
            linear = nn.Linear(prev_dim, hidden_dim)
            
            # Better initialization for deeper networks
            if activation in ['relu', 'leaky_relu', 'elu']:
                nn.init.kaiming_normal_(linear.weight, mode='fan_out', nonlinearity='relu')
            else:
                nn.init.xavier_normal_(linear.weight)
            nn.init.constant_(linear.bias, 0)
            
            layers.append(linear)
            
            # Batch normalization (helps with training stability)
            layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            layers.append(self.activation)
            
            # Dropout (less aggressive for deeper networks)
            # Use less dropout in early layers
            if i < len(hidden_layers) // 2:
                layers.append(nn.Dropout(dropout_rate * 0.5))
            else:
                layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
            
            logger.debug(f"Added hidden layer {i+1}: {self.layer_dims[i]} -> {hidden_dim}")
        
        # Output layer
        output_layer = nn.Linear(prev_dim, num_classes)
        nn.init.xavier_normal_(output_layer.weight)
        nn.init.constant_(output_layer.bias, 0)
        layers.append(output_layer)
        
        # Create sequential model
        self.model = nn.Sequential(*layers)
        
        # Add residual connections if requested (for very deep networks)
        if use_residual and len(hidden_layers) > 2:
            self.residual_projections = nn.ModuleList()
            # Create projection layers for residual connections
            for i in range(0, len(hidden_layers) - 1, 2):
                if i + 2 < len(self.layer_dims):
                    if self.layer_dims[i] != self.layer_dims[i + 2]:
                        # Need projection to match dimensions
                        proj = nn.Linear(self.layer_dims[i], self.layer_dims[i + 2])
                        nn.init.xavier_normal_(proj.weight)
                        self.residual_projections.append(proj)
                    else:
                        self.residual_projections.append(nn.Identity())
        
        # Log model architecture
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"Enhanced model created with {total_params:,} parameters "
                   f"({trainable_params:,} trainable)")
        
        # Log architecture details
        logger.info(f"Architecture: Input({input_dim}) -> " + 
                   " -> ".join([f"Hidden({h})" for h in hidden_layers]) + 
                   f" -> Output({num_classes})")
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor
            
        Returns:
            Output logits (before softmax)
        """
        if self.use_residual and hasattr(self, 'residual_projections'):
            # Forward pass with residual connections
            # This is a simplified implementation
            out = x
            layer_idx = 0
            residual_idx = 0
            
            for module in self.model[:-1]:  # All except final layer
                out = module(out)
                
                # Add residual connection every 4 layers (after Linear, BN, Act, Dropout)
                if isinstance(module, nn.Dropout) and residual_idx < len(self.residual_projections):
                    if layer_idx % 8 == 7:  # Every other block
                        # Add residual connection
                        residual = self.residual_projections[residual_idx](x)
                        out = out + residual
                        x = out  # Update for next residual
                        residual_idx += 1
                
                layer_idx += 1
            
            # Final output layer
            out = self.model[-1](out)
            return out
        else:
            # Standard forward pass
            return self.model(x)


class ModelTrainer:
    """
    Main class for training the crypto trade classifier.
    
    Handles the entire training pipeline including:
    - Data loading and splitting
    - Model initialization
    - Training loop with validation
    - Early stopping and checkpointing
    - Evaluation and reporting
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the trainer.
        
        Args:
            config_path: Path to configuration file
        """
        logger.info("Initializing Model Trainer...")
        
        # Load environment variables
        load_dotenv()
        logger.info("Loaded environment variables")
        
        # Load configuration
        self.config = self._load_config(config_path)
        logger.info(f"Loaded configuration from {config_path}")
        
        # Set logging level
        log_level = getattr(logging, self.config['logging']['level'])
        logger.setLevel(log_level)
        
        # Set device (GPU if available)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model, optimizer, loss
        self.model = None
        self.optimizer = None
        self.criterion = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'val_f1_macro': [],
            'val_balanced_acc': [],
            'epoch_times': []
        }
        
        # Best model tracking
        self.best_metric = -float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        
        logger.info("Model Trainer initialization complete")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and split the feature dataset.
        
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        # Load feature dataset
        features_path = self.config['features']['output']['features_file']
        logger.info(f"Loading features from {features_path}")
        
        try:
            # Load CSV file
            df = pd.read_csv(features_path)
            logger.info(f"Loaded {len(df)} samples with {len(df.columns)} columns")
            
            # Convert boolean columns to float
            bool_columns = df.select_dtypes(include=['bool']).columns
            if len(bool_columns) > 0:
                logger.debug(f"Converting {len(bool_columns)} boolean columns to float")
                for col in bool_columns:
                    df[col] = df[col].astype(float)
            
            # Check for object columns and drop them
            object_columns = df.select_dtypes(include=['object']).columns
            if len(object_columns) > 0:
                logger.warning(f"Dropping {len(object_columns)} object columns: {object_columns.tolist()}")
                df = df.drop(columns=object_columns)
            
            # Separate features and labels
            label_col = 'label_3cls'
            id_col = 'trade_id'
            
            # Get feature columns
            feature_cols = [col for col in df.columns 
                           if col not in [label_col, id_col]]
            
            X = df[feature_cols].values
            y = df[label_col].values
            
            logger.debug(f"Feature shape: {X.shape}")
            logger.debug(f"Label distribution: {np.bincount(y)}")
            
            # Split data based on configuration
            split_method = self.config['features']['output']['split_method']
            val_split = self.config['features']['output']['validation_split']
            
            if split_method == 'chronological':
                # Chronological split - use last portion for validation
                logger.info("Using chronological split (time-based)")
                split_idx = int(len(X) * (1 - val_split))
                X_train, X_val = X[:split_idx], X[split_idx:]
                y_train, y_val = y[:split_idx], y[split_idx:]
            else:
                # Random stratified split
                logger.info("Using random stratified split")
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=val_split, stratify=y, random_state=42
                )
            
            # Log split statistics
            logger.info(f"Training set: {len(X_train)} samples")
            logger.info(f"Validation set: {len(X_val)} samples")
            
            # Log class distributions
            train_dist = np.bincount(y_train)
            val_dist = np.bincount(y_val)
            
            logger.info("Training class distribution:")
            for i, count in enumerate(train_dist):
                pct = (count / len(y_train)) * 100
                logger.info(f"  Class {i}: {count} ({pct:.1f}%)")
            
            logger.info("Validation class distribution:")
            for i, count in enumerate(val_dist):
                pct = (count / len(y_val)) * 100
                logger.info(f"  Class {i}: {count} ({pct:.1f}%)")
            
            return X_train, X_val, y_train, y_val
            
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            raise
    
    def init_model(self, input_dim: int):
        """
        Initialize the model, optimizer, and loss function.
        
        Args:
            input_dim: Number of input features
        """
        # Get model configuration
        model_config = self.config['training']['model']
        
        # Create model
        self.model = CryptoTradeClassifier(
            input_dim=input_dim,
            hidden_layers=model_config['hidden_layers'],
            dropout_rate=model_config['dropout_rate'],
            activation=model_config['activation'],
            use_residual=model_config.get('use_residual', False)  # Optional parameter
        ).to(self.device)
        
        # Create optimizer
        hyperparams = self.config['training']['hyperparameters']
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=hyperparams['learning_rate'],
            weight_decay=hyperparams['weight_decay']
        )
        logger.info(f"Using Adam optimizer with lr={hyperparams['learning_rate']}")
        
        # Create learning rate scheduler for better convergence
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max',  # Maximize validation metric
            factor=0.5,  # Reduce LR by half
            patience=10,  # Wait 10 epochs before reducing
            min_lr=1e-6  # Minimum learning rate
        )
        logger.info("Using ReduceLROnPlateau scheduler")
        
        # Create loss function with class weights if configured
        if self.config['training']['class_weights']['use_weights']:
            # Will be set in train() method with actual class weights
            self.criterion = nn.CrossEntropyLoss()
            logger.info("Will use weighted cross-entropy loss")
        else:
            self.criterion = nn.CrossEntropyLoss()
            logger.info("Using standard cross-entropy loss")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray):
        """
        Train the model with early stopping and checkpointing.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
        """
        # Create datasets and loaders
        train_dataset = TradingDataset(X_train, y_train)
        val_dataset = TradingDataset(X_val, y_val)
        
        batch_size = self.config['training']['hyperparameters']['batch_size']
        
        # Compute class weights if configured
        if self.config['training']['class_weights']['use_weights']:
            logger.info("Computing class weights for imbalanced data...")
            
            # Compute weights
            classes = np.unique(y_train)
            if self.config['training']['class_weights']['weight_method'] == 'balanced':
                class_weights = compute_class_weight(
                    'balanced', classes=classes, y=y_train
                )
            else:
                # Inverse frequency
                class_counts = np.bincount(y_train)
                class_weights = 1.0 / class_counts
                class_weights = class_weights / class_weights.sum() * len(classes)
            
            # Log class weights
            for i, weight in enumerate(class_weights):
                logger.info(f"  Class {i} weight: {weight:.3f}")
            
            # Update criterion with weights
            weight_tensor = torch.FloatTensor(class_weights).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weight_tensor)
            
            # Create weighted sampler for balanced batches
            sample_weights = [class_weights[label] for label in y_train]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, sampler=sampler
            )
        else:
            # Standard random sampling
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True
            )
        
        # Validation loader (no sampling needed)
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False
        )
        
        # Training parameters
        max_epochs = self.config['training']['hyperparameters']['max_epochs']
        early_stop_config = self.config['training']['early_stopping']
        
        logger.info(f"\nStarting training for up to {max_epochs} epochs...")
        logger.info(f"Early stopping: monitor={early_stop_config['monitor']}, "
                   f"patience={early_stop_config['patience']}")
        
        # Training loop
        for epoch in range(max_epochs):
            epoch_start = datetime.now()
            
            # Training phase
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            # Progress bar for training
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs} [Train]")
            
            for batch_features, batch_labels in train_pbar:
                # Move to device
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                # Forward pass
                outputs = self.model(batch_features)
                loss = self.criterion(outputs, batch_labels)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping to prevent explosion in deep networks
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                # Statistics
                train_loss += loss.item() * batch_features.size(0)
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_labels.size(0)
                train_correct += (predicted == batch_labels).sum().item()
                
                # Update progress bar
                train_pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{100*train_correct/train_total:.1f}%"
                })
            
            # Calculate training metrics
            train_loss = train_loss / train_total
            train_acc = train_correct / train_total
            
            # Validation phase
            val_metrics = self.evaluate(val_loader)
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1_macro'].append(val_metrics['f1_macro'])
            self.history['val_balanced_acc'].append(val_metrics['balanced_accuracy'])
            
            epoch_time = (datetime.now() - epoch_start).total_seconds()
            self.history['epoch_times'].append(epoch_time)
            
            # Print epoch summary
            logger.info(f"\nEpoch {epoch+1}/{max_epochs} Summary:")
            logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            logger.info(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            logger.info(f"  Val F1 Macro: {val_metrics['f1_macro']:.4f}, "
                       f"Val Balanced Acc: {val_metrics['balanced_accuracy']:.4f}")
            logger.info(f"  Time: {epoch_time:.1f}s")
            
            # Update learning rate scheduler
            monitor_metric = val_metrics[early_stop_config['monitor'].replace('val_', '')]
            self.scheduler.step(monitor_metric)
            
            # Check for best model
            if early_stop_config['mode'] == 'max':
                is_best = monitor_metric > self.best_metric
            else:
                is_best = monitor_metric < self.best_metric
            
            if is_best:
                self.best_metric = monitor_metric
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                
                # Save best model
                self.save_checkpoint()
                logger.info(f"  New best model! {early_stop_config['monitor']} = {monitor_metric:.4f}")
            else:
                self.patience_counter += 1
                logger.debug(f"  No improvement. Patience: {self.patience_counter}/{early_stop_config['patience']}")
            
            # Early stopping check
            if early_stop_config['enabled'] and self.patience_counter >= early_stop_config['patience']:
                logger.info(f"\nEarly stopping triggered at epoch {epoch+1}")
                logger.info(f"Best model was at epoch {self.best_epoch} with "
                           f"{early_stop_config['monitor']} = {self.best_metric:.4f}")
                break
        
        logger.info("\nTraining completed!")
    
    def evaluate(self, data_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on a dataset.
        
        Args:
            data_loader: DataLoader for the dataset
            
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_features, batch_labels in data_loader:
                # Move to device
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                # Forward pass
                outputs = self.model(batch_features)
                loss = self.criterion(outputs, batch_labels)
                
                # Accumulate loss
                total_loss += loss.item() * batch_features.size(0)
                
                # Get predictions
                _, predicted = torch.max(outputs.data, 1)
                
                # Store for metrics
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(all_labels)
        accuracy = accuracy_score(all_labels, all_predictions)
        balanced_acc = balanced_accuracy_score(all_labels, all_predictions)
        
        # Per-class metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average=None, zero_division=0
        )
        
        # Macro averages
        f1_macro = f1.mean()
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'f1_macro': f1_macro,
            'precision_per_class': precision,
            'recall_per_class': recall,
            'f1_per_class': f1
        }
    
    def save_checkpoint(self):
        """Save the best model checkpoint."""
        checkpoint_path = self.config['training']['checkpoint']['save_path']
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        
        checkpoint = {
            'epoch': self.best_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.config['training']['checkpoint']['save_optimizer'] else None,
            'best_metric': self.best_metric,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.debug(f"Saved checkpoint to {checkpoint_path}")
    
    def evaluate_best_model(self, X_val: np.ndarray, y_val: np.ndarray):
        """
        Load and evaluate the best model on validation set.
        
        Args:
            X_val: Validation features
            y_val: Validation labels
        """
        # Load best model
        checkpoint_path = self.config['training']['checkpoint']['save_path']
        logger.info(f"Loading best model from {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Create validation loader
        val_dataset = TradingDataset(X_val, y_val)
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['training']['hyperparameters']['batch_size'],
            shuffle=False
        )
        
        # Evaluate
        metrics = self.evaluate(val_loader)
        
        # Generate classification report
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(self.device)
                outputs = self.model(batch_features)
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.numpy())
        
        # Print detailed results
        logger.info("\nBest Model Performance on Validation Set:")
        logger.info(f"  Overall Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        logger.info(f"  Macro F1 Score: {metrics['f1_macro']:.4f}")
        
        logger.info("\nPer-Class Metrics:")
        class_names = ['Negative', 'Neutral', 'Positive']
        for i in range(3):
            logger.info(f"  Class {i} ({class_names[i]}):")
            logger.info(f"    Precision: {metrics['precision_per_class'][i]:.4f}")
            logger.info(f"    Recall: {metrics['recall_per_class'][i]:.4f}")
            logger.info(f"    F1 Score: {metrics['f1_per_class'][i]:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        logger.info("\nConfusion Matrix:")
        logger.info("  Predicted: Neg  Neu  Pos")
        for i in range(3):
            row = f"  Actual {class_names[i][:3]}: "
            row += "  ".join(f"{cm[i,j]:3d}" for j in range(3))
            logger.info(row)
    
    def save_history(self):
        """Save training history to file."""
        history_path = self.config['training']['output']['history_file']
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        
        # Add metadata
        history_data = {
            'history': self.history,
            'best_epoch': self.best_epoch,
            'best_metric': self.best_metric,
            'total_epochs': len(self.history['train_loss']),
            'config': self.config
        }
        
        with open(history_path, 'w') as f:
            json.dump(history_data, f, indent=2)
        
        logger.info(f"Saved training history to {history_path}")
    
    def run(self):
        """
        Main execution method for training pipeline.
        """
        logger.info("="*60)
        logger.info("Starting Model Training Pipeline")
        logger.info("="*60)
        
        try:
            # Step 1: Load data
            logger.info("\nStep 1: Loading feature dataset...")
            X_train, X_val, y_train, y_val = self.load_data()
            logger.info(f"Training samples: {len(X_train)}")
            logger.info(f"Validation samples: {len(X_val)}")
            
            # Step 2: Initialize model
            logger.info("\nStep 2: Initializing model...")
            self.init_model(X_train.shape[1])
            
            # Step 3: Train model
            logger.info("\nStep 3: Training model...")
            self.train(X_train, y_train, X_val, y_val)
            
            # Step 4: Evaluate best model
            logger.info("\nStep 4: Evaluating best model...")
            self.evaluate_best_model(X_val, y_val)
            
            # Step 5: Save training history
            logger.info("\nStep 5: Saving training history...")
            self.save_history()
            
            logger.info("\n" + "="*60)
            logger.info("Model Training Pipeline Complete!")
            logger.info("="*60)
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            raise


def main():
    """Main entry point for the training script."""
    import argparse
    parser = argparse.ArgumentParser(description="Train crypto trade classifier")
    parser.add_argument('--config', default='config.yaml', help='Path to configuration file')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    args = parser.parse_args()
    
    # Set verbose logging if requested
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Create and run trainer
    try:
        trainer = ModelTrainer(config_path=args.config)
        trainer.run()
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main() 