#!/bin/bash
# Run the full pipeline: build features, train model, create distilled model, and start inference server

echo "🚀 Starting the full pipeline"
echo "=============================="

# Change to project root directory
cd "$(dirname "$0")/.."
ROOT_DIR=$(pwd)

# Check if we're in the right directory
if [ ! -d "models" ] || [ ! -d "features" ]; then
    echo "❌ Not in the project root directory. Please run this script from the project root."
    exit 1
fi

# 1. Build features
echo -e "\n📊 Step 1: Building features"
echo "------------------------------"
python features/feature_builder.py
if [ $? -ne 0 ]; then
    echo "❌ Feature building failed. Please check the error messages above."
    exit 1
fi

# 2. Train model
echo -e "\n🧠 Step 2: Training model"
echo "------------------------------"
python models/train.py
if [ $? -ne 0 ]; then
    echo "❌ Model training failed. Please check the error messages above."
    exit 1
fi

# 3. Create distilled model
echo -e "\n🔄 Step 3: Creating distilled model"
echo "------------------------------"
python models/distill.py
if [ $? -ne 0 ]; then
    echo "⚠️ Distilled model creation failed. Continuing with the original model."
fi

# 4. Start inference server
echo -e "\n🚀 Step 4: Starting inference server"
echo "------------------------------"
echo "The server will be available at http://localhost:8000"
echo "API documentation at http://localhost:8000/docs"
echo "Press Ctrl+C to stop the server"
python scripts/run_inference_server.py 