#!/usr/bin/env python3
"""
Run the inference server for the crypto one model.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

def main():
    """Run the FastAPI inference server."""
    try:
        import uvicorn
        print("🚀 Starting inference server on http://0.0.0.0:8000")
        print("📝 API documentation available at http://0.0.0.0:8000/docs")
        print("Press Ctrl+C to stop the server")
        
        uvicorn.run(
            "models.inference_server:app", 
            host="0.0.0.0", 
            port=8000, 
            reload=False,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 