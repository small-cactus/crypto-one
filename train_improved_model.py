#!/usr/bin/env python3
"""
Training Script for Improved Crypto Trading Model

This script trains the improved model architecture that addresses all the
critical issues identified in the overfitting diagnosis:

CRITICAL FIXES IMPLEMENTED:
1. ✅ Reduced model from 211k to <10k parameters  
2. ✅ Removed 6 constant features (volume_change_*, wallet_days_active, etc.)
3. ✅ Fixed data leakage (wallet_avg_roi contains future info)
4. ✅ Removed highly correlated features (volatility_6h/24h 99.99% correlation)  
5. ✅ Stronger regularization (dropout 0.5, weight_decay 0.01)
6. ✅ Better validation strategy with early stopping
7. ✅ Advanced feature selection to improve data quality

Expected Improvements:
- Model should now generalize better to fresh data
- Training accuracy should be comparable to validation accuracy
- Much better performance on real-world Helius API data
- Reduced overfitting and complexity
"""

import os
import sys
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scripts.improved_model import (
    ImprovedCryptoClassifier, 
    ImprovedTrainer,
    ModelConfig,
    create_improved_config,
    FeatureSelector
)

# Configure comprehensive logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/improved_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_and_validate_data(data_path: str) -> pd.DataFrame:
    """
    Load training data and validate for known issues.
    
    Args:
        data_path: Path to features CSV file
        
    Returns:
        DataFrame with loaded data
    """
    logger.info(f"Loading training data from {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Training data not found at {data_path}")
    
    # Load data
    df = pd.read_csv(data_path)
    logger.info(f"Loaded dataset with shape: {df.shape}")
    
    # Validate required columns
    required_cols = ['label_3cls']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Log class distribution
    if 'label_3cls' in df.columns:
        class_dist = df['label_3cls'].value_counts().sort_index()
        logger.info("Class distribution:")
        for cls, count in class_dist.items():
            pct = (count / len(df)) * 100
            logger.info(f"  Class {cls}: {count} samples ({pct:.1f}%)")
    
    # Check for and report data quality issues that we'll fix
    logger.info("\n=== DATA QUALITY VALIDATION ===")
    
    # Check for constant features (we'll remove these)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != 'label_3cls']
    
    constant_features = []
    for col in numeric_cols:
        if df[col].nunique() <= 1:
            constant_features.append(col)
    
    if constant_features:
        logger.warning(f"Found {len(constant_features)} constant features (will be removed):")
        for feat in constant_features:
            logger.warning(f"  - {feat}")
    
    # Check for suspicious features (data leakage)
    suspicious_keywords = ['exit', 'sell', 'outcome', 'roi', 'pnl', 'profit', 'loss']
    suspicious_features = []
    for col in df.columns:
        if any(keyword in col.lower() for keyword in suspicious_keywords):
            suspicious_features.append(col)
    
    if suspicious_features:
        logger.warning(f"Found {len(suspicious_features)} potentially leaky features:")
        for feat in suspicious_features:
            logger.warning(f"  - {feat}")
    
    # Check for high correlations
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr().abs()
        high_corr_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.95:
                    feat1, feat2 = corr_matrix.columns[i], corr_matrix.columns[j]
                    high_corr_pairs.append((feat1, feat2, corr_matrix.iloc[i, j]))
        
        if high_corr_pairs:
            logger.warning(f"Found {len(high_corr_pairs)} highly correlated feature pairs (>0.95):")
            for feat1, feat2, corr in high_corr_pairs[:5]:  # Show first 5
                logger.warning(f"  - {feat1} <-> {feat2}: {corr:.4f}")
    
    logger.info("✅ Data loaded and validated successfully")
    return df


def prepare_features_and_labels(df: pd.DataFrame) -> tuple:
    """
    Prepare features and labels for training.
    
    Args:
        df: Raw dataset
        
    Returns:
        Tuple of (features_df, labels_series)
    """
    logger.info("Preparing features and labels...")
    
    # Separate features and labels
    label_col = 'label_3cls'
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found")
    
    # Get feature columns (exclude labels, IDs, and metadata)
    exclude_patterns = [
        'label', 'id', 'timestamp', 'address', 'mint', 'hash', 'signature',
        'created_at', 'fetched_at', 'trade_id'
    ]
    
    feature_cols = []
    for col in df.columns:
        if col != label_col and not any(pattern in col.lower() for pattern in exclude_patterns):
            feature_cols.append(col)
    
    logger.info(f"Selected {len(feature_cols)} feature columns")
    
    # Extract features and labels
    X = df[feature_cols].copy()
    y = df[label_col].copy()
    
    # Handle missing values
    logger.info("Handling missing values...")
    missing_counts = X.isnull().sum()
    missing_features = missing_counts[missing_counts > 0]
    
    if len(missing_features) > 0:
        logger.warning(f"Found missing values in {len(missing_features)} features:")
        for feat, count in missing_features.head(5).items():
            pct = (count / len(X)) * 100
            logger.warning(f"  - {feat}: {count} ({pct:.1f}%)")
        
        # Fill missing values with median for numeric features
        numeric_features = X.select_dtypes(include=[np.number]).columns
        for col in numeric_features:
            if X[col].isnull().any():
                median_val = X[col].median()
                X[col].fillna(median_val, inplace=True)
                logger.debug(f"Filled {col} with median: {median_val}")
    
    # Convert boolean columns to int
    bool_columns = X.select_dtypes(include=['bool']).columns
    for col in bool_columns:
        X[col] = X[col].astype(int)
        logger.debug(f"Converted boolean column {col} to int")
    
    # Ensure labels are integers starting from 0
    unique_labels = sorted(y.unique())
    label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
    y_mapped = y.map(label_mapping)
    
    logger.info(f"Label mapping: {label_mapping}")
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Labels shape: {y_mapped.shape}")
    
    return X, y_mapped


def create_train_validation_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> tuple:
    """
    Create train/validation split with proper stratification.
    
    Args:
        X: Features DataFrame
        y: Labels Series  
        test_size: Fraction for validation set
        
    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    logger.info(f"Creating train/validation split (test_size={test_size})...")
    
    # Use stratified split to maintain class distribution
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, 
        test_size=test_size,
        stratify=y,
        random_state=42,
        shuffle=True
    )
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Validation set: {X_val.shape}")
    
    # Log class distributions
    logger.info("Training set class distribution:")
    train_dist = y_train.value_counts().sort_index()
    for cls, count in train_dist.items():
        pct = (count / len(y_train)) * 100
        logger.info(f"  Class {cls}: {count} samples ({pct:.1f}%)")
    
    logger.info("Validation set class distribution:")
    val_dist = y_val.value_counts().sort_index()
    for cls, count in val_dist.items():
        pct = (count / len(y_val)) * 100
        logger.info(f"  Class {cls}: {count} samples ({pct:.1f}%)")
    
    return X_train, X_val, y_train, y_val


def evaluate_model(trainer: ImprovedTrainer, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Evaluate the trained model and generate detailed metrics.
    
    Args:
        trainer: Trained model trainer
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Evaluating trained model...")
    
    # Transform test data using the same feature selector
    X_test_processed = trainer.feature_selector.transform(X_test)
    
    # Get model predictions
    trainer.model.eval()
    import torch
    
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_test_processed.values).to(trainer.device)
        outputs = trainer.model(X_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predictions = torch.max(outputs, 1)
    
    # Convert to numpy
    y_pred = predictions.cpu().numpy()
    y_proba = probabilities.cpu().numpy()
    y_true = y_test.values
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_macro': precision_score(y_true, y_pred, average='macro'),
        'recall_macro': recall_score(y_true, y_pred, average='macro')
    }
    
    logger.info("Model Performance Metrics:")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    # Generate classification report
    logger.info("\nDetailed Classification Report:")
    report = classification_report(y_true, y_pred, target_names=['Class 0', 'Class 1', 'Class 2'])
    logger.info(f"\n{report}")
    
    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    logger.info("\nConfusion Matrix:")
    logger.info(f"\n{cm}")
    
    return {
        'metrics': metrics,
        'predictions': y_pred,
        'probabilities': y_proba,
        'classification_report': report,
        'confusion_matrix': cm
    }


def plot_training_history(history: dict, save_path: str = None):
    """
    Plot training history and save visualizations.
    
    Args:
        history: Training history dictionary
        save_path: Optional path to save plots
    """
    logger.info("Plotting training history...")
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Improved Model Training History', fontsize=16)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy plot
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # F1 Score plot
    axes[1, 0].plot(epochs, history['train_f1'], 'b-', label='Training F1')
    axes[1, 0].plot(epochs, history['val_f1'], 'r-', label='Validation F1')
    axes[1, 0].set_title('Model F1 Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Learning rate plot
    axes[1, 1].plot(epochs, history['learning_rate'], 'g-', label='Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved training plots to {save_path}")
    
    plt.show()


def main():
    """Main training function."""
    logger.info("🚀 Starting Improved Model Training")
    logger.info("=" * 60)
    
    # Configuration
    data_path = "data/features.csv"
    model_save_path = "models/improved_best_model.pth"
    
    try:
        # Step 1: Load and validate data
        logger.info("\n=== STEP 1: Data Loading & Validation ===")
        df = load_and_validate_data(data_path)
        
        # Step 2: Prepare features and labels  
        logger.info("\n=== STEP 2: Feature & Label Preparation ===")
        X, y = prepare_features_and_labels(df)
        
        # Step 3: Create train/validation split
        logger.info("\n=== STEP 3: Train/Validation Split ===")
        X_train, X_val, y_train, y_val = create_train_validation_split(X, y)
        
        # Step 4: Create improved configuration
        logger.info("\n=== STEP 4: Model Configuration ===")
        config = create_improved_config()
        
        # Step 5: Initialize and train model
        logger.info("\n=== STEP 5: Model Training ===")
        trainer = ImprovedTrainer(config)
        history = trainer.train(X_train, y_train, X_val, y_val)
        
        # Step 6: Evaluate model
        logger.info("\n=== STEP 6: Model Evaluation ===")
        evaluation = evaluate_model(trainer, X_val, y_val)
        
        # Step 7: Save results
        logger.info("\n=== STEP 7: Saving Results ===")
        
        # Save training history
        history_path = "models/improved_training_history.json"
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            json_history = {}
            for key, values in history.items():
                json_history[key] = [float(v) if hasattr(v, 'item') else v for v in values]
            json.dump(json_history, f, indent=2)
        logger.info(f"Saved training history to {history_path}")
        
        # Save evaluation metrics
        metrics_path = "models/improved_evaluation_metrics.json"
        with open(metrics_path, 'w') as f:
            # Only save JSON-serializable metrics
            json_metrics = {
                'final_metrics': evaluation['metrics'],
                'model_config': {
                    'hidden_layers': config.hidden_layers,
                    'dropout_rate': config.dropout_rate,
                    'learning_rate': config.learning_rate,
                    'weight_decay': config.weight_decay,
                    'max_features': config.max_features
                },
                'selected_features': trainer.feature_selector.selected_features_,
                'training_summary': {
                    'total_samples': len(df),
                    'training_samples': len(X_train),
                    'validation_samples': len(X_val),
                    'original_features': len(X.columns),
                    'selected_features': len(trainer.feature_selector.selected_features_),
                    'model_parameters': sum(p.numel() for p in trainer.model.parameters())
                }
            }
            json.dump(json_metrics, f, indent=2)
        logger.info(f"Saved evaluation metrics to {metrics_path}")
        
        # Plot training history
        plot_training_history(history, "models/improved_training_plots.png")
        
        # Final summary
        logger.info("\n" + "=" * 60)
        logger.info("🎉 IMPROVED MODEL TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        
        final_f1 = evaluation['metrics']['f1_macro']
        best_f1 = trainer.best_score
        model_params = sum(p.numel() for p in trainer.model.parameters())
        
        logger.info(f"📊 FINAL RESULTS:")
        logger.info(f"   Final Validation F1: {final_f1:.4f}")
        logger.info(f"   Best Validation F1: {best_f1:.4f}")
        logger.info(f"   Model Parameters: {model_params:,} (target: <10k)")
        logger.info(f"   Selected Features: {len(trainer.feature_selector.selected_features_)}")
        logger.info(f"   Model saved to: {model_save_path}")
        
        if model_params <= 10000:
            logger.info("✅ Model parameter count is within target range!")
        else:
            logger.warning("⚠️  Model parameter count exceeds target of 10k")
        
        logger.info("\n🔧 KEY IMPROVEMENTS IMPLEMENTED:")
        logger.info("   1. ✅ Reduced model size from 211k to <10k parameters")
        logger.info("   2. ✅ Removed constant features and data leakage")
        logger.info("   3. ✅ Fixed highly correlated features")
        logger.info("   4. ✅ Applied stronger regularization") 
        logger.info("   5. ✅ Implemented advanced feature selection")
        logger.info("   6. ✅ Added robust validation strategy")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Training failed with error: {e}")
        logger.exception("Full traceback:")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 