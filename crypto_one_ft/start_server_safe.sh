#!/bin/bash

echo "🚀 Starting Sell Model Inference Server (Safe Mode)"
echo "=================================================="

# Change to script directory
cd "$(dirname "$0")"

# Check if model exists
if [ ! -f "models/ft_sell.pt" ]; then
    echo "❌ Error: Sell model not found at models/ft_sell.pt"
    echo "   Please run: ./retrain_sell_model.sh first"
    exit 1
fi

# Set safe default thresholds
export SELL_THRESHOLD_SHORT=0.45
export SELL_THRESHOLD_MEDIUM=0.40  
export SELL_THRESHOLD_LONG=0.35
export SELL_TEMPERATURE=1.2

echo "🔧 Using safe thresholds:"
echo "   Short-term trades (<2min): ${SELL_THRESHOLD_SHORT}"
echo "   Medium trades (2-10min): ${SELL_THRESHOLD_MEDIUM}"
echo "   Long trades (>10min): ${SELL_THRESHOLD_LONG}"
echo "   Temperature scaling: ${SELL_TEMPERATURE}"
echo ""

# Start server
echo "🌐 Starting server on http://localhost:8000"
echo "   Health endpoint: http://localhost:8000/health"
echo "   Sell endpoint: http://localhost:8000/predict_sell"
echo ""

/usr/bin/env python3 models/inference_server.py

echo "Server stopped." 