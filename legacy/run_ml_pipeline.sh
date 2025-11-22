#!/bin/bash
# ML Pipeline Setup and Execution Script
# This script sets up the environment and runs the complete ML pipeline
# including feature extraction, model training with validation, and inference

set -e  # Exit on error

echo "========================================"
echo "Crypto ML Pipeline Setup & Execution"
echo "========================================"

# Color codes for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored messages
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# Function to compare version numbers
version_ge() {
    # Returns 0 if version1 >= version2
    local version1=$1
    local version2=$2
    printf '%s\n%s' "$version2" "$version1" | sort -V | head -n1 | grep -q "^$version2$"
}

# Step 1: Check Python version
echo -e "\n${GREEN}Step 1: Checking Python version...${NC}"
python_version=$(python3 --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
required_version="3.8"

if version_ge "$python_version" "$required_version"; then
    print_status "Python $python_version found (>= $required_version required)"
else
    print_error "Python $python_version found, but >= $required_version required"
    exit 1
fi

# Step 2: Handle virtual environment
echo -e "\n${GREEN}Step 2: Setting up virtual environment...${NC}"

# Check if we're already in a virtual environment
if [ -n "$VIRTUAL_ENV" ]; then
    print_status "Already in virtual environment: $VIRTUAL_ENV"
    # Skip venv creation and activation
else
    if [ ! -d "venv" ]; then
        print_status "Creating virtual environment..."
        python3 -m venv venv
    else
        print_status "Virtual environment already exists"
    fi
    
    print_status "Activating virtual environment..."
    source venv/bin/activate
fi

# Step 3: Upgrade pip and install dependencies
echo -e "\n${GREEN}Step 3: Installing dependencies...${NC}"
print_status "Checking pip version..."
pip --version

print_status "Installing/updating requirements..."
pip install -r requirements.txt --quiet --disable-pip-version-check

# Step 4: Check for .env file
echo -e "\n${GREEN}Step 4: Checking environment configuration...${NC}"
if [ ! -f ".env" ]; then
    print_error ".env file not found!"
    print_warning "Please create a .env file with EITHER:"
    echo ""
    echo "Option 1 - Database URL:"
    echo "DB_URL=postgresql://username:password@host:port/database"
    echo ""
    echo "Option 2 - Individual variables:"
    echo "DB_HOST=your_host"
    echo "DB_PORT=5432"
    echo "DB_NAME=your_database"
    echo "DB_USER=your_username"
    echo "DB_PASSWORD=your_password"
    exit 1
else
    print_status ".env file found"
fi

# Step 5: Load environment variables
print_status "Loading environment variables..."
set -a
source .env
set +a

# Step 6: Test database connection
echo -e "\n${GREEN}Step 5: Testing database connection...${NC}"
python3 -c "
import os
import sys
import re
try:
    import psycopg2
    
    # Try DB_URL first
    db_url = os.getenv('DB_URL')
    if db_url:
        # Parse PostgreSQL URL: postgresql://user:password@host:port/database
        match = re.match(r'postgresql://([^:]+):([^@]+)@([^:]+):(\d+)/(.+)', db_url)
        if match:
            user, password, host, port, database = match.groups()
            conn = psycopg2.connect(
                host=host,
                port=port,
                database=database,
                user=user,
                password=password
            )
        else:
            # Try direct connection string
            conn = psycopg2.connect(db_url)
    else:
        # Fall back to individual variables
        conn = psycopg2.connect(
            host=os.getenv('DB_HOST', 'localhost'),
            port=os.getenv('DB_PORT', '5432'),
            database=os.getenv('DB_NAME'),
            user=os.getenv('DB_USER'),
            password=os.getenv('DB_PASSWORD')
        )
    
    conn.close()
    print('Database connection successful!')
except ImportError:
    print('psycopg2 not installed. Installing now...')
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'psycopg2-binary'])
    print('psycopg2 installed successfully. Please run the script again.')
    sys.exit(1)
except Exception as e:
    print(f'Database connection failed: {e}')
    sys.exit(1)
" || { print_error "Database connection failed. Please check your .env file."; exit 1; }

print_status "Database connection successful"

# Step 7: Create necessary directories
echo -e "\n${GREEN}Step 6: Creating necessary directories...${NC}"
mkdir -p data models predictions logs
print_status "Directories created/verified"

# Step 8: Reset configuration to use full dataset
echo -e "\n${GREEN}Step 7: Configuring for full dataset...${NC}"
# Ensure we're using the full features.csv, not sample data
python3 -c "
import yaml
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['features']['output']['features_file'] = 'data/features.csv'
with open('config.yaml', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print('Configuration updated to use full dataset')
"
print_status "Configuration updated"

# Step 9: Run the ML pipeline
echo -e "\n${GREEN}Step 8: Running ML Pipeline...${NC}"
echo "This will:"
echo "  1. Extract ALL features from the database"
echo "  2. Train the model with validation (80/20 chronological split)"
echo "  3. Save the best model based on validation F1 score"
echo "  4. Generate predictions on recent trades"
echo ""

# Feature extraction
echo -e "\n${YELLOW}[1/3] Feature Extraction${NC}"
print_status "Extracting features from database..."
print_warning "This may take several minutes depending on database size..."
python3 scripts/feature_builder.py || { print_error "Feature extraction failed"; exit 1; }

# Model training with validation
echo -e "\n${YELLOW}[2/3] Model Training${NC}"
print_status "Training model with validation..."
print_warning "Training on full dataset with early stopping..."
python3 scripts/train_model.py || { print_error "Model training failed"; exit 1; }

# Show training results
echo -e "\n${YELLOW}Training Results:${NC}"
if [ -f "models/training_history.json" ]; then
    python3 -c "
import json
with open('models/training_history.json', 'r') as f:
    history = json.load(f)
print(f'Best epoch: {history[\"best_epoch\"]}')
print(f'Best validation F1 score: {history[\"best_metric\"]:.4f}')
print(f'Total epochs trained: {history[\"total_epochs\"]}')
print(f'Final validation accuracy: {history[\"history\"][\"val_acc\"][-1]:.4f}')

# Show per-class performance
print('\nValidation Performance by Class:')
val_f1_per_class = history['history'].get('val_f1_per_class', [])
if val_f1_per_class and val_f1_per_class[-1]:
    classes = ['Negative', 'Neutral', 'Positive']
    for i, cls in enumerate(classes):
        if i < len(val_f1_per_class[-1]):
            print(f'  {cls}: F1={val_f1_per_class[-1][i]:.3f}')
"
fi

# Run inference on recent trades
echo -e "\n${YELLOW}[3/3] Inference on New Trades${NC}"
print_status "Running inference on recent trades (last 24 hours)..."
python3 scripts/inference.py || print_warning "No new trades found or inference failed"

# Step 10: Summary
echo -e "\n${GREEN}========================================"
echo "ML Pipeline Execution Complete!"
echo "========================================${NC}"
echo ""
echo "Results:"
echo "  - Features saved to: data/features.csv"
echo "  - Model saved to: models/best_model.pth"
echo "  - Training history: models/training_history.json"
echo "  - Predictions saved to: predictions/"
echo ""
echo "Dataset Statistics:"
if [ -f "data/features.csv" ]; then
    echo "  - Total samples: $(tail -n +2 data/features.csv | wc -l)"
fi
echo ""
echo "To view detailed training metrics:"
echo "  make ml_history"
echo ""
echo "To run inference on new trades later:"
echo "  python3 scripts/inference.py"
echo ""
echo "To retrain with updated data:"
echo "  ./run_ml_pipeline.sh" 