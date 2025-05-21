#!/bin/bash

# CRYPTO-ONE UNIFIED SYSTEM LAUNCHER
# This script handles stopping existing processes, starting new crawlers,
# and displaying system statistics

# Output colors
GREEN="\033[0;32m"
YELLOW="\033[0;33m"
BLUE="\033[0;34m"
RED="\033[0;31m"
CYAN="\033[0;36m"
NC="\033[0m" # No Color

# Configuration
NUM_INSTANCES=10
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="crypto_pipeline/collector/crawl_worker.py"
VENV_PATH="venv"
LOG_DIR="logs/crawlers"
ENV_FILE=".env"
STATS_DELAY=5  # Seconds to wait before showing stats

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Timestamp for this batch
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# --- FUNCTIONS ---

# Function to display section headers
print_header() {
    echo -e "${BLUE}========== $1 ==========${NC}"
}

# Function to display success messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Function to display warning messages
print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

# Function to display error messages
print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Function to display info messages
print_info() {
    echo -e "${CYAN}ℹ $1${NC}"
}

# Function to check if prerequisites are met
check_prerequisites() {
    print_header "CHECKING PREREQUISITES"
    
    # Check for virtual environment
    if [ ! -d "$VENV_PATH" ]; then
        print_error "Virtual environment not found at $VENV_PATH"
        echo "Create it with: python -m venv venv"
        exit 1
    fi
    print_success "Virtual environment found"
    
    # Check for .env file
    if [ ! -f "$ENV_FILE" ]; then
        print_warning ".env file not found. Will use existing environment variables."
    else
        print_success ".env file found"
    fi
    
    # Make scripts executable
    chmod +x run_crawlers.sh check_crawlers.sh run_distributed_crawlers.sh 2>/dev/null
    print_success "Made scripts executable"
}

# Function to stop existing processes
stop_existing_processes() {
    print_header "STOPPING EXISTING PROCESSES"
    
    # Check for existing crawler processes
    EXISTING_CRAWLERS=$(ps aux | grep [c]rawl_worker.py | wc -l)
    EXISTING_MONITORS=$(ps aux | grep [m]onitor_crawlers.py | wc -l)
    
    if [ "$EXISTING_CRAWLERS" -gt 0 ]; then
        print_warning "Found $EXISTING_CRAWLERS existing crawler process(es). Stopping..."
        pkill -f crawl_worker.py
        sleep 2
        print_success "Stopped existing crawler processes"
    else
        print_info "No existing crawler processes found"
    fi
    
    if [ "$EXISTING_MONITORS" -gt 0 ]; then
        print_warning "Found $EXISTING_MONITORS existing monitor process(es). Stopping..."
        pkill -f monitor_crawlers.py
        sleep 1
        print_success "Stopped existing monitor processes"
    else
        print_info "No existing monitor processes found"
    fi
}

# Function to load environment variables
load_environment() {
    print_header "LOADING ENVIRONMENT"
    
    # First clear PYTHONPATH to ensure we set it correctly
    unset PYTHONPATH
    
    # Set PYTHONPATH to project root
    export PYTHONPATH="$PROJECT_ROOT"
    print_success "Set PYTHONPATH to $PYTHONPATH"
    
    # Load variables from .env if it exists
    if [ -f "$ENV_FILE" ]; then
        print_info "Loading variables from $ENV_FILE"
        export $(grep -v '^#' "$ENV_FILE" | xargs)
        
        # Check required environment variables
        if [ -z "$DB_URL" ] || [ -z "$HELIUS_API_KEY" ] || [ -z "$HELIUS_RPC_URL" ] || [ -z "$HELIUS_REST_URL" ]; then
            print_error "Required environment variables are missing"
            [ -z "$DB_URL" ] && print_error "DB_URL is not set"
            [ -z "$HELIUS_API_KEY" ] && print_error "HELIUS_API_KEY is not set"
            [ -z "$HELIUS_RPC_URL" ] && print_error "HELIUS_RPC_URL is not set"
            [ -z "$HELIUS_REST_URL" ] && print_error "HELIUS_REST_URL is not set"
            exit 1
        fi
        
        print_success "Environment variables loaded"
    else
        print_warning "No .env file found. Using existing environment variables."
        # Check if variables are already set
        if [ -z "$DB_URL" ] || [ -z "$HELIUS_API_KEY" ] || [ -z "$HELIUS_RPC_URL" ] || [ -z "$HELIUS_REST_URL" ]; then
            print_error "Required environment variables are missing"
            exit 1
        fi
        print_success "Using existing environment variables"
    fi
}

# Function to activate virtual environment
activate_venv() {
    print_header "ACTIVATING VIRTUAL ENVIRONMENT"
    
    # Source the virtual environment
    source "$VENV_PATH/bin/activate"
    
    # Verify activation
    if [[ "$VIRTUAL_ENV" == *"$VENV_PATH"* ]]; then
        print_success "Virtual environment activated"
    else
        print_error "Failed to activate virtual environment"
        exit 1
    fi
    
    # Check for required packages
    print_info "Checking required packages..."
    python3 -c "import asyncpg, aiohttp, solana, rich, psutil" 2>/dev/null
    if [ $? -ne 0 ]; then
        print_error "Required Python packages not found (asyncpg, aiohttp, solana, rich, psutil)"
        echo "  Install them with: pip install -r requirements.txt"
        exit 1
    fi
    print_success "All required packages are installed"
}

# Function to start crawler instances
start_crawlers() {
    print_header "STARTING $NUM_INSTANCES CRAWLER INSTANCES"
    
    # Array to store PIDs
    declare -a CRAWLER_PIDS
    
    for i in $(seq 1 $NUM_INSTANCES); do
        INSTANCE_LOG="$LOG_DIR/crawler_${i}_${TIMESTAMP}.log"
        print_info "Starting instance #$i - Log: $INSTANCE_LOG"
        
        # Start the crawler with PYTHONPATH set
        PYTHONPATH="$PROJECT_ROOT" python3 "$PROJECT_ROOT/$PYTHON_SCRIPT" --instance-id "$i" > "$INSTANCE_LOG" 2>&1 &
        
        # Store the PID
        PID=$!
        CRAWLER_PIDS+=($PID)
        echo "$PID" > "$LOG_DIR/crawler_${i}.pid"
        print_success "Instance #$i started (PID: $PID)"
        
        sleep 1 # Small delay to prevent startup race conditions
    done
    
    print_success "All $NUM_INSTANCES crawler instances started!"
    print_info "Each instance logs to a separate file in $LOG_DIR"
}

# Function to show database statistics
show_db_stats() {
    print_header "DATABASE STATISTICS"
    
    # Wait a bit to let the system start up
    print_info "Waiting $STATS_DELAY seconds for the system to initialize..."
    sleep $STATS_DELAY
    
    # Run a Python script to get database statistics
    python3 - <<EOF
import os
import asyncio
import asyncpg
import sys
from datetime import datetime

DB_URL = os.getenv("DB_URL")
if not DB_URL:
    print("Error: DB_URL environment variable not set")
    sys.exit(1)

async def get_stats():
    try:
        # Connect to the database
        conn = await asyncpg.connect(DB_URL)
        
        # Get queue sizes
        wallet_queue = await conn.fetchval("SELECT COUNT(*) FROM wallet_queue")
        token_queue = await conn.fetchval("SELECT COUNT(*) FROM token_queue")
        
        # Get seen counts
        wallets_seen = await conn.fetchval("SELECT COUNT(*) FROM wallets_seen")
        tokens_seen = await conn.fetchval("SELECT COUNT(*) FROM tokens_seen")
        
        # Get swap counts
        swaps = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps")
        
        # Print statistics
        print(f"\n\033[0;36mCurrent Queue Status:\033[0m")
        print(f"  Wallet Queue: {wallet_queue} wallets waiting")
        print(f"  Token Queue: {token_queue} tokens waiting")
        
        print(f"\n\033[0;36mDiscovery Progress:\033[0m")
        print(f"  Unique Wallets: {wallets_seen}")
        print(f"  Unique Tokens: {tokens_seen}")
        print(f"  Total Swaps Recorded: {swaps}")
        
        # Close the connection
        await conn.close()
    except Exception as e:
        print(f"\033[0;31mError querying database: {e}\033[0m")

# Run the async function
asyncio.run(get_stats())
EOF
}

# Function to start monitoring
start_monitoring() {
    print_header "STARTING REAL-TIME MONITOR"
    
    print_info "Starting the monitoring dashboard in a new terminal window..."
    
    # Use absolute path for monitor script
    MONITOR_SCRIPT="$PROJECT_ROOT/$LOG_DIR/run_monitor_${TIMESTAMP}.sh"
    cat > "$MONITOR_SCRIPT" << EOFMONITOR
#!/bin/bash
cd '$PROJECT_ROOT'
source '$VENV_PATH/bin/activate'
export PYTHONPATH='$PROJECT_ROOT'
export DB_URL='$DB_URL'
export HELIUS_API_KEY='$HELIUS_API_KEY'
export HELIUS_RPC_URL='$HELIUS_RPC_URL'
export HELIUS_REST_URL='$HELIUS_REST_URL'
python3 monitor_crawlers.py
EOFMONITOR
    
    chmod +x "$MONITOR_SCRIPT"
    print_info "Created monitor script with environment variables at $MONITOR_SCRIPT"
    
    # Different approach based on OS
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        osascript -e "tell application \"Terminal\" to do script \"'$MONITOR_SCRIPT'\""
        print_success "Monitor started in a new Terminal window"
    elif command -v gnome-terminal &> /dev/null; then
        # Linux with gnome-terminal
        gnome-terminal -- bash -c "'$MONITOR_SCRIPT'; read -p 'Press Enter to close'"
        print_success "Monitor started in a new terminal window"
    elif command -v xterm &> /dev/null; then
        # Linux with xterm
        xterm -e "'$MONITOR_SCRIPT'; read -p 'Press Enter to close'" &
        print_success "Monitor started in a new terminal window"
    else
        # Fallback to starting in current terminal
        print_warning "Could not start monitor in a new window. Running in this terminal..."
        "$MONITOR_SCRIPT"
    fi
}

# Function to show current status
show_status() {
    print_header "SYSTEM STATUS"
    
    # Check running instances
    RUNNING_CRAWLERS=$(ps aux | grep [c]rawl_worker.py | wc -l)
    print_info "Currently running crawler instances: $RUNNING_CRAWLERS"
    
    if [ "$RUNNING_CRAWLERS" -gt 0 ]; then
        ps aux | grep [c]rawl_worker.py | awk '{printf "  PID %s: %s %s %s\n", $2, $11, $12, $13}'
    fi
    
    print_info "To monitor logs in real-time, run:"
    echo "  tail -f $LOG_DIR/crawler_*_$TIMESTAMP.log"
    
    print_info "To stop all instances, run:"
    echo "  pkill -f crawl_worker.py"
    
    print_info "To restart the system, run this script again:"
    echo "  ./start_system.sh"
}

# --- MAIN EXECUTION ---

# Check if user wants to show help
if [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    echo "Usage: ./start_system.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -h, --help    Show this help message"
    echo "  --instances N Set number of crawler instances (default: $NUM_INSTANCES)"
    echo "  --no-monitor  Don't start the monitoring dashboard"
    echo ""
    exit 0
fi

# Parse command line arguments
SHOULD_START_MONITOR=true
for arg in "$@"; do
    case $arg in
        --instances=*)
            NUM_INSTANCES="${arg#*=}"
            ;;
        --no-monitor)
            SHOULD_START_MONITOR=false
            ;;
    esac
done

# Start the system
check_prerequisites
stop_existing_processes
load_environment
activate_venv
start_crawlers
show_db_stats

# Start monitoring if requested
if [ "$SHOULD_START_MONITOR" = true ]; then
    start_monitoring
fi

show_status

print_header "SYSTEM STARTED SUCCESSFULLY"
print_info "The Crypto-One crawler system is now running with $NUM_INSTANCES instances" 