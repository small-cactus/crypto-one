#!/usr/bin/env python3
"""
Compare different model architectures to find the best one for crypto trade classification.

This script tests various configurations:
- Different layer sizes
- Different depths
- Different activation functions
- With/without residual connections
"""

import os
import sys
import yaml
import json
import logging
from datetime import datetime
import subprocess
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Model architectures to test
ARCHITECTURES = [
    {
        "name": "baseline_small",
        "description": "Original small model",
        "config": {
            "hidden_layers": [64, 32],
            "activation": "relu",
            "dropout_rate": 0.4,
            "use_residual": False
        },
        "hyperparams": {
            "batch_size": 128,
            "learning_rate": 0.0005
        }
    },
    {
        "name": "deep_standard",
        "description": "4-layer deep network",
        "config": {
            "hidden_layers": [256, 128, 64, 32],
            "activation": "leaky_relu",
            "dropout_rate": 0.3,
            "use_residual": False
        },
        "hyperparams": {
            "batch_size": 256,
            "learning_rate": 0.001
        }
    },
    {
        "name": "very_deep",
        "description": "6-layer very deep network",
        "config": {
            "hidden_layers": [512, 256, 128, 64, 32, 16],
            "activation": "elu",
            "dropout_rate": 0.25,
            "use_residual": True
        },
        "hyperparams": {
            "batch_size": 512,
            "learning_rate": 0.002
        }
    },
    {
        "name": "wide_shallow",
        "description": "Wide but shallow network",
        "config": {
            "hidden_layers": [512, 128],
            "activation": "leaky_relu",
            "dropout_rate": 0.35,
            "use_residual": False
        },
        "hyperparams": {
            "batch_size": 256,
            "learning_rate": 0.001
        }
    },
    {
        "name": "pyramid",
        "description": "Pyramid architecture with gradual compression",
        "config": {
            "hidden_layers": [384, 192, 96, 48, 24],
            "activation": "elu",
            "dropout_rate": 0.3,
            "use_residual": False
        },
        "hyperparams": {
            "batch_size": 384,
            "learning_rate": 0.0015
        }
    },
    {
        "name": "bottleneck",
        "description": "Bottleneck architecture",
        "config": {
            "hidden_layers": [256, 64, 256, 64],
            "activation": "leaky_relu",
            "dropout_rate": 0.3,
            "use_residual": False
        },
        "hyperparams": {
            "batch_size": 256,
            "learning_rate": 0.001
        }
    }
]

def load_config():
    """Load the base configuration file."""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def save_config(config):
    """Save configuration to file."""
    with open('config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def train_model(architecture_name: str, max_epochs: int = 50):
    """Train a model with the given architecture."""
    logger.info(f"Training model: {architecture_name}")
    
    # Run feature builder first
    logger.info("Building features...")
    result = subprocess.run(
        [sys.executable, "scripts/feature_builder.py"],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        logger.error(f"Feature building failed: {result.stderr}")
        return None
    
    # Run training
    logger.info("Starting model training...")
    result = subprocess.run(
        [sys.executable, "scripts/train_model.py"],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        logger.error(f"Training failed: {result.stderr}")
        return None
    
    # Load training history
    history_file = "models/training_history.json"
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
        return history
    
    return None

def compare_architectures(max_epochs_per_model: int = 50):
    """Compare all architectures and find the best one."""
    results = []
    base_config = load_config()
    
    # Create results directory
    results_dir = f"architecture_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(results_dir, exist_ok=True)
    
    for arch in ARCHITECTURES:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing architecture: {arch['name']}")
        logger.info(f"Description: {arch['description']}")
        logger.info(f"Config: {arch['config']}")
        logger.info(f"{'='*60}")
        
        # Update config
        config = base_config.copy()
        config['training']['model'].update(arch['config'])
        config['training']['hyperparameters'].update(arch['hyperparams'])
        config['training']['hyperparameters']['max_epochs'] = max_epochs_per_model
        
        # Save config
        save_config(config)
        
        # Train model
        start_time = time.time()
        history = train_model(arch['name'], max_epochs_per_model)
        training_time = time.time() - start_time
        
        if history:
            # Extract best metrics
            best_val_acc = max(history['history']['val_acc'])
            best_val_f1 = max(history['history']['val_f1_macro'])
            best_epoch = history['best_epoch']
            
            result = {
                'name': arch['name'],
                'description': arch['description'],
                'config': arch['config'],
                'hyperparams': arch['hyperparams'],
                'best_val_accuracy': best_val_acc,
                'best_val_f1_macro': best_val_f1,
                'best_epoch': best_epoch,
                'total_epochs': history['total_epochs'],
                'training_time_seconds': training_time,
                'final_val_accuracy': history['history']['val_acc'][-1],
                'final_val_f1_macro': history['history']['val_f1_macro'][-1]
            }
            
            results.append(result)
            
            # Save model and history with architecture name
            os.rename(
                "models/best_model.pth",
                os.path.join(results_dir, f"{arch['name']}_model.pth")
            )
            os.rename(
                "models/training_history.json",
                os.path.join(results_dir, f"{arch['name']}_history.json")
            )
            
            logger.info(f"✅ Completed {arch['name']}")
            logger.info(f"   Best Val Accuracy: {best_val_acc:.4f}")
            logger.info(f"   Best Val F1-Macro: {best_val_f1:.4f}")
            logger.info(f"   Best Epoch: {best_epoch}")
            logger.info(f"   Training Time: {training_time/60:.1f} minutes")
        else:
            logger.error(f"❌ Failed to train {arch['name']}")
    
    # Save comparison results
    comparison_file = os.path.join(results_dir, "comparison_results.json")
    with open(comparison_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("ARCHITECTURE COMPARISON SUMMARY")
    logger.info(f"{'='*60}")
    
    # Sort by best validation F1 score
    sorted_results = sorted(results, key=lambda x: x['best_val_f1_macro'], reverse=True)
    
    logger.info("\nTop 3 Architectures by F1-Macro Score:")
    for i, result in enumerate(sorted_results[:3]):
        logger.info(f"\n{i+1}. {result['name']} ({result['description']})")
        logger.info(f"   Best Val F1-Macro: {result['best_val_f1_macro']:.4f}")
        logger.info(f"   Best Val Accuracy: {result['best_val_accuracy']:.4f}")
        logger.info(f"   Architecture: {result['config']['hidden_layers']}")
        logger.info(f"   Activation: {result['config']['activation']}")
        logger.info(f"   Best Epoch: {result['best_epoch']}/{result['total_epochs']}")
    
    # Find the overall best
    best_arch = sorted_results[0]
    logger.info(f"\n🏆 BEST ARCHITECTURE: {best_arch['name']}")
    logger.info(f"   Copying best model to models/best_model.pth")
    
    # Copy best model back
    import shutil
    shutil.copy(
        os.path.join(results_dir, f"{best_arch['name']}_model.pth"),
        "models/best_model.pth"
    )
    
    # Update config with best architecture
    config = base_config.copy()
    config['training']['model'].update(best_arch['config'])
    config['training']['hyperparameters'].update(best_arch['hyperparams'])
    save_config(config)
    
    logger.info(f"\n✅ Results saved to: {results_dir}")
    logger.info("✅ Best model configuration saved to config.yaml")
    
    return sorted_results

def main():
    """Main entry point."""
    import argparse
    parser = argparse.ArgumentParser(
        description="Compare different model architectures for crypto trade classification"
    )
    parser.add_argument(
        '--max-epochs', 
        type=int, 
        default=50,
        help='Maximum epochs per model (default: 50)'
    )
    parser.add_argument(
        '--quick-test',
        action='store_true',
        help='Quick test with only 10 epochs'
    )
    
    args = parser.parse_args()
    
    if args.quick_test:
        max_epochs = 10
        logger.info("Running quick test with 10 epochs per model")
    else:
        max_epochs = args.max_epochs
    
    logger.info(f"Comparing architectures with max {max_epochs} epochs per model")
    logger.info("This may take a while...\n")
    
    try:
        results = compare_architectures(max_epochs)
        logger.info("\n✨ Architecture comparison complete!")
        
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Comparison interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Comparison failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main() 