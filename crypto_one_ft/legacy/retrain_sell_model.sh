#!/bin/bash

echo "🔄 Retraining Sell Model (Token-Agnostic, Multi-Task)"
echo "=================================================="
echo "Starting at: $(date)"
echo ""

# Change to the correct directory
cd "$(dirname "$0")"

# Backup old model if it exists
if [ -f "models/ft_sell.pt" ]; then
    echo "📦 Backing up existing model..."
    mv models/ft_sell.pt "models/ft_sell_backup_$(date +%Y%m%d_%H%M%S).pt"
fi

# Step 1: Check if snapshot data exists
echo "1️⃣ Checking for snapshot data..."
if [ ! -f "features/sell_snapshots.pkl" ]; then
    echo "❌ No snapshot data found. Building snapshots..."
    echo "   This will require database access and may take a while."
else
    echo "✅ Snapshot data found!"
fi

# Step 2: Run training
echo ""
echo "2️⃣ Starting model training..."
echo "   - BINARY_ONLY = False (multi-task training)"
echo "   - No categorical features (token-agnostic)"
echo "   - Loss weights: 0.6 (sell) + 0.3 (ROI) + 0.1 (AUC)"
echo ""

/usr/bin/env python3 models/train_sell.py

if [ $? -ne 0 ]; then
    echo "❌ Training failed!"
    exit 1
fi

# Step 3: Verify the new model
echo ""
echo "3️⃣ Verifying the retrained model..."
/usr/bin/env python3 verify_sell_model_roi.py

# Step 4: Test integration
echo ""
echo "4️⃣ Running integration tests..."
echo "   Make sure the inference server is running!"
echo ""

# Check if server is running
curl -s http://localhost:8000/health > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "⚠️  Inference server not running. Starting it..."
    echo "   Run: ./start_server_safe.sh"
    echo "   Then run: /usr/bin/env python3 test_sell_integration.py"
else
    echo "✅ Server is running. Running tests..."
    /usr/bin/env python3 test_sell_integration.py
fi

echo ""
echo "✅ Retraining complete!"
echo "   Finished at: $(date)" 