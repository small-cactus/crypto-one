#!/bin/bash
# Setup and Run Random Token Inference Script
# This script ensures the environment is properly set up before running inference

set -e  # Exit on error

echo "========================================="
echo "Random Token ML Inference Setup & Run"
echo "========================================="

# Color codes for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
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

print_info() {
    echo -e "${CYAN}[i]${NC} $1"
}

# Step 1: Check if we're in the project directory
if [ ! -f "config.yaml" ]; then
    print_error "Not in the crypto-one project directory!"
    print_info "Please run this script from the project root directory"
    exit 1
fi

# Step 2: Check Python version
echo -e "\n${GREEN}Step 1: Checking Python version...${NC}"
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 8 ]; then
    print_status "Python $PYTHON_VERSION found"
else
    print_error "Python 3.8+ required, but $PYTHON_VERSION found"
    exit 1
fi

# Step 3: Check/Create virtual environment
echo -e "\n${GREEN}Step 2: Setting up virtual environment...${NC}"
if [ ! -d "venv" ]; then
    print_warning "Virtual environment not found, creating..."
    python3 -m venv venv
    print_status "Virtual environment created"
else
    print_status "Virtual environment found"
fi

# Step 4: Activate virtual environment
echo -e "\n${GREEN}Step 3: Activating virtual environment...${NC}"
source venv/bin/activate
print_status "Virtual environment activated"

# Step 5: Install/Update dependencies
echo -e "\n${GREEN}Step 4: Installing dependencies...${NC}"
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
print_status "Dependencies installed"

# Step 6: Check for .env file
echo -e "\n${GREEN}Step 5: Checking environment configuration...${NC}"
if [ ! -f ".env" ]; then
    print_error ".env file not found!"
    print_warning "Please create a .env file with:"
    echo ""
    echo "HELIUS_API_KEY=your_helius_api_key"
    echo ""
    echo "And either:"
    echo "DB_URL=postgresql://username:password@host:port/database"
    echo ""
    echo "Or individual variables:"
    echo "DB_HOST=your_host"
    echo "DB_PORT=5432"
    echo "DB_NAME=your_database"
    echo "DB_USER=your_username"
    echo "DB_PASSWORD=your_password"
    exit 1
else
    print_status ".env file found"
fi

# Step 7: Load environment variables
export $(grep -v '^#' .env | xargs)

# Step 8: Check for HELIUS_API_KEY
if [ -z "$HELIUS_API_KEY" ]; then
    print_error "HELIUS_API_KEY not found in .env file!"
    print_info "Please add your Helius API key to the .env file"
    exit 1
else
    print_status "HELIUS_API_KEY found"
fi

# Step 9: Check if ML model exists
echo -e "\n${GREEN}Step 6: Checking ML model...${NC}"
if [ ! -f "models/best_model.pth" ]; then
    print_warning "ML model not found!"
    print_info "Would you like to train the model first? (y/n)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        print_info "Running ML pipeline to train model..."
        ./run_ml_pipeline.sh
        echo ""
    else
        print_warning "Continuing without trained model (will use mock predictions)"
    fi
else
    print_status "ML model found"
fi

# Step 10: Run the inference script
echo -e "\n${GREEN}Step 7: Running inference on random token...${NC}"
echo "========================================="
echo ""

# Run the Python script
python3 run_inference_random_token.py

# Deactivate virtual environment
deactivate

echo ""
echo "========================================="
print_status "Inference complete!"
echo "=========================================" 