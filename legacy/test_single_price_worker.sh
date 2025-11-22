#!/bin/bash

# Test script to run a single optimized price worker with conservative settings
# This should avoid 401 errors by not overwhelming the API

echo "🧪 SINGLE PRICE WORKER TEST"
echo "=========================="
echo "Running one worker with conservative settings to avoid 401 errors"
echo ""

# Load environment variables
export $(grep -v '^#' .env | xargs)
export PYTHONPATH="$(pwd)"

# Stop all existing price workers first
echo "🛑 Stopping all existing price workers..."
pkill -f price_worker.py
pkill -f optimized_price_worker.py
pkill -f price_coordinator.py
sleep 3

# Activate virtual environment
source venv/bin/activate

# Create log directory
mkdir -p logs/test

# Run a single optimized worker without coordinator
echo "🚀 Starting single optimized price worker..."
echo "   • No coordinator (direct queue access)"
echo "   • Conservative rate limiting"
echo "   • Single instance only"
echo ""

# Run the worker
python crypto_pipeline/collector/optimized_price_worker.py \
    --instance-id 1 \
    --total-instances 1 \
    --max-batches 10 \
    2>&1 | tee logs/test/single_worker_test.log &

WORKER_PID=$!
echo "✅ Worker started with PID: $WORKER_PID"

echo ""
echo "📊 Monitor the log with:"
echo "   tail -f logs/test/single_worker_test.log"
echo ""
echo "🛑 Stop with:"
echo "   kill $WORKER_PID"
echo ""
echo "If this works without 401 errors, the issue is concurrent rate limiting."
echo "Solution: Run fewer workers or implement better rate limiting." 