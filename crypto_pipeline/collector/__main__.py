#!/usr/bin/env python3
"""
Entry point for running crypto_pipeline.collector as a module.

Usage:
    python -m crypto_pipeline.collector
"""

import sys
import os

print("🚀 CRYPTO-PIPELINE COLLECTOR MODULE")
print("Executing price_worker.main()...")

try:
    from .price_worker import main
    print("✅ Imported main function")
    main()
except Exception as e:
    print(f"❌ Error executing collector module: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1) 