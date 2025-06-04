#!/usr/bin/env python3
"""
Test script to debug the 33% probability issue with comprehensive logging.

This script will:
1. Verify model weights loaded correctly 
2. Inspect features before processing
3. Check for constant features that cause 33% probabilities
4. Test with synthetic input to isolate the issue
5. Provide clear diagnosis and recommendations
"""

import sys
import os
import logging

# Add the scripts directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'scripts'))

# Configure detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Run comprehensive debugging of the inference system."""
    logger.info("🔍 Starting comprehensive inference debugging...")
    logger.info("This will identify why we're getting 33% probabilities for all classes")
    
    try:
        # Import after setting up path
        from improved_inference import run_inference_example
        
        # Run the improved inference example with all debugging
        run_inference_example()
        
    except ImportError as e:
        logger.error(f"❌ Import failed: {e}")
        logger.error("Make sure the improved model files are in the scripts/ directory")
        
        # Try to run a basic test without imports
        logger.info("Running basic diagnostic...")
        
        # Check if model files exist
        model_files = [
            "models/improved_best_model.pth",
            "models/improved_best_model_feature_selector.pkl"
        ]
        
        for file_path in model_files:
            if os.path.exists(file_path):
                logger.info(f"✅ Found: {file_path}")
            else:
                logger.error(f"❌ Missing: {file_path}")
                logger.error("   You need to train the improved model first!")
        
    except Exception as e:
        logger.error(f"❌ Debugging failed: {e}")
        logger.exception("Full traceback:")
        
        # Provide troubleshooting guidance
        logger.info("\n" + "="*60)
        logger.info("TROUBLESHOOTING GUIDE")
        logger.info("="*60)
        logger.info("1. Make sure you've trained the improved model:")
        logger.info("   python scripts/train_improved_model.py")
        logger.info("")
        logger.info("2. Check that model files exist:")
        logger.info("   - models/improved_best_model.pth")
        logger.info("   - models/improved_best_model_feature_selector.pkl")
        logger.info("")
        logger.info("3. If you're getting 33% probabilities:")
        logger.info("   - Model weights may not have loaded (check logs)")
        logger.info("   - Features may be constant (check feature inspection logs)")
        logger.info("   - Price history calculation may be using same data for all windows")
        logger.info("")
        logger.info("4. Run synthetic test to isolate the issue:")
        logger.info("   - If synthetic test fails: model loading problem")
        logger.info("   - If only real data fails: feature calculation problem")


if __name__ == "__main__":
    main() 