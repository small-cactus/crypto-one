#!/usr/bin/env python3
"""
Test script for the ML pipeline components.

This script verifies that all components can be imported and initialized properly.
It doesn't require a database connection for basic testing.
"""

import sys
import os
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all required modules can be imported."""
    logger.info("Testing imports...")
    
    try:
        # Test standard library imports
        import yaml
        import json
        from datetime import datetime
        logger.info("✓ Standard library imports successful")
        
        # Test data science imports
        import numpy as np
        import pandas as pd
        import sklearn
        logger.info("✓ Data science library imports successful")
        
        # Test PyTorch imports
        import torch
        import torch.nn as nn
        logger.info(f"✓ PyTorch imports successful (version: {torch.__version__})")
        
        # Check CUDA availability
        if torch.cuda.is_available():
            logger.info(f"✓ CUDA is available! Device: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("ℹ CUDA not available, will use CPU")
        
        # Test database imports
        import psycopg2
        import sqlalchemy
        logger.info("✓ Database library imports successful")
        
        # Test other required libraries
        import joblib
        from dotenv import load_dotenv
        import tqdm
        logger.info("✓ Utility library imports successful")
        
        return True
        
    except ImportError as e:
        logger.error(f"✗ Import error: {e}")
        logger.error("Please run: pip install -r requirements.txt")
        return False


def test_config():
    """Test configuration file loading."""
    logger.info("\nTesting configuration...")
    
    try:
        import yaml
        
        if not os.path.exists('config.yaml'):
            logger.warning("✗ config.yaml not found")
            return False
        
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Check required sections
        required_sections = ['database', 'features', 'training', 'inference', 'logging']
        missing_sections = [s for s in required_sections if s not in config]
        
        if missing_sections:
            logger.error(f"✗ Missing config sections: {missing_sections}")
            return False
        
        logger.info("✓ Configuration file loaded successfully")
        logger.info(f"  - Database tables: {list(config['database']['tables'].keys())}")
        logger.info(f"  - Model architecture: {config['training']['model']['hidden_layers']}")
        logger.info(f"  - ROI thresholds: negative < {config['features']['roi_thresholds']['negative_threshold']}%, "
                   f"positive > {config['features']['roi_thresholds']['positive_threshold']}%")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Configuration error: {e}")
        return False


def test_pipeline_scripts():
    """Test that pipeline scripts can be imported."""
    logger.info("\nTesting pipeline scripts...")
    
    try:
        # Add scripts directory to path
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        
        # Test feature builder import
        from scripts.feature_builder import FeatureBuilder
        logger.info("✓ FeatureBuilder imported successfully")
        
        # Test model training import
        from scripts.train_model import ModelTrainer, CryptoTradeClassifier
        logger.info("✓ ModelTrainer and CryptoTradeClassifier imported successfully")
        
        # Test inference import
        from scripts.inference import ModelInference
        logger.info("✓ ModelInference imported successfully")
        
        return True
        
    except ImportError as e:
        logger.error(f"✗ Script import error: {e}")
        logger.error("Make sure scripts/__init__.py exists")
        return False


def test_model_architecture():
    """Test model architecture creation."""
    logger.info("\nTesting model architecture...")
    
    try:
        from scripts.train_model import CryptoTradeClassifier
        import torch
        
        # Create a small test model
        model = CryptoTradeClassifier(
            input_dim=50,  # Example feature count
            hidden_layers=[128, 64, 32],
            num_classes=3,
            dropout_rate=0.3
        )
        
        # Test forward pass
        test_input = torch.randn(10, 50)  # Batch of 10 samples
        output = model(test_input)
        
        assert output.shape == (10, 3), f"Expected output shape (10, 3), got {output.shape}"
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"✓ Model created successfully with {total_params:,} parameters")
        logger.info(f"  - Input dimension: 50")
        logger.info(f"  - Hidden layers: [128, 64, 32]")
        logger.info(f"  - Output classes: 3")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Model architecture error: {e}")
        return False


def test_directories():
    """Test that required directories exist or can be created."""
    logger.info("\nTesting directory structure...")
    
    required_dirs = ['data', 'models', 'scripts', 'predictions', 'logs']
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            logger.info(f"✓ Directory '{dir_name}' exists")
        else:
            try:
                os.makedirs(dir_name, exist_ok=True)
                logger.info(f"✓ Created directory '{dir_name}'")
            except Exception as e:
                logger.error(f"✗ Could not create directory '{dir_name}': {e}")
                return False
    
    return True


def test_environment():
    """Test environment variables."""
    logger.info("\nTesting environment variables...")
    
    from dotenv import load_dotenv
    import os
    
    # Load .env file if it exists
    if os.path.exists('.env'):
        load_dotenv()
        logger.info("✓ Loaded .env file")
        
        # Check for database variables (don't print values for security)
        db_vars = ['DB_HOST', 'DB_PORT', 'DB_NAME', 'DB_USER', 'DB_PASSWORD']
        missing_vars = [var for var in db_vars if not os.getenv(var)]
        
        if missing_vars:
            logger.warning(f"ℹ Missing environment variables: {missing_vars}")
            logger.warning("  These are required for database connection")
        else:
            logger.info("✓ All database environment variables are set")
    else:
        logger.warning("ℹ No .env file found - will use defaults or system environment")
    
    return True


def create_sample_data():
    """Create a small sample dataset for testing."""
    logger.info("\nCreating sample data for testing...")
    
    try:
        import pandas as pd
        import numpy as np
        
        # Create sample trades
        n_samples = 100
        np.random.seed(42)
        
        # Generate features
        data = {
            'trade_id': range(n_samples),
            'roi_percentage': np.random.normal(0, 10, n_samples),  # Normal distribution around 0
            'hold_duration_hours': np.random.exponential(24, n_samples),  # Exponential distribution
            'price_change_1h': np.random.normal(0, 2, n_samples),
            'price_change_6h': np.random.normal(0, 5, n_samples),
            'price_change_24h': np.random.normal(0, 10, n_samples),
            'volume_change_24h': np.random.normal(0, 50, n_samples),
            'wallet_trade_count': np.random.poisson(10, n_samples),
            'wallet_win_rate': np.random.beta(2, 2, n_samples),  # Beta distribution for rates
            'is_simulated': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        }
        
        df = pd.DataFrame(data)
        
        # Generate labels based on ROI
        df['label_3cls'] = 1  # Default neutral
        df.loc[df['roi_percentage'] < -1, 'label_3cls'] = 0  # Negative
        df.loc[df['roi_percentage'] > 1, 'label_3cls'] = 2   # Positive
        
        # Save sample data
        sample_path = 'data/sample_features.csv'
        df.to_csv(sample_path, index=False)
        
        # Print statistics
        logger.info(f"✓ Created sample dataset with {n_samples} trades")
        logger.info(f"  - Saved to: {sample_path}")
        logger.info(f"  - Class distribution: {dict(df['label_3cls'].value_counts().sort_index())}")
        logger.info(f"  - ROI range: [{df['roi_percentage'].min():.2f}, {df['roi_percentage'].max():.2f}]")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Sample data creation error: {e}")
        return False


def main():
    """Run all tests."""
    logger.info("="*60)
    logger.info("ML Pipeline Component Tests")
    logger.info("="*60)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Pipeline Scripts", test_pipeline_scripts),
        ("Model Architecture", test_model_architecture),
        ("Directory Structure", test_directories),
        ("Environment Variables", test_environment),
        ("Sample Data Creation", create_sample_data)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            logger.error(f"✗ {test_name} test failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("Test Summary")
    logger.info("="*60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        logger.info(f"{test_name:.<40} {status}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("\n✅ All tests passed! The ML pipeline is ready to use.")
        logger.info("\nNext steps:")
        logger.info("1. Ensure your database is populated with trade data")
        logger.info("2. Run: python scripts/feature_builder.py")
        logger.info("3. Run: python scripts/train_model.py")
        logger.info("4. Run: python scripts/inference.py")
    else:
        logger.warning("\n⚠️  Some tests failed. Please fix the issues before running the pipeline.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 