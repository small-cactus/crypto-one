#!/bin/bash

# Script to launch the coordinator and multiple crawler instances in a distributed setup
# This script will start the coordinator and a configurable number of crawlers

# Configuration
NUM_INSTANCES=5                   # Number of crawler instances to launch
COORDINATOR_ENABLED=true          # Set to false to run crawlers in standalone mode
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="venv"
LOG_DIR="logs/distributed"
ENV_FILE=".env"                  # Environment variables file
WALLET_ONLY_MODE=true            # Set to false to process both wallets and tokens

# Create the log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Timestamp for this batch
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Load environment variables
if [ -f "$ENV_FILE" ]; then
  echo "Loading environment variables from $ENV_FILE"
  export $(grep -v '^#' "$ENV_FILE" | xargs)
else
  echo "Warning: $ENV_FILE file not found. Make sure environment variables are set manually."
fi

# Check for required environment variables
if [ -z "$DB_URL" ] || [ -z "$HELIUS_API_KEY" ] || [ -z "$HELIUS_RPC_URL" ] || [ -z "$HELIUS_REST_URL" ]; then
  echo "Error: Required environment variables are not set."
  echo "Please ensure DB_URL, HELIUS_API_KEY, HELIUS_RPC_URL, and HELIUS_REST_URL are set in $ENV_FILE or the environment."
  exit 1
fi

# Export the coordinator setting as environment variable
export USE_COORDINATOR="$COORDINATOR_ENABLED"

# Activate the virtual environment
source "$VENV_PATH/bin/activate"

# Verify Python and dependencies
python -c "import asyncpg, aiohttp, solana" 2>/dev/null
if [ $? -ne 0 ]; then
  echo "Error: Required Python dependencies not found. Make sure your virtual environment is properly set up."
  echo "You may need to run: pip install -r requirements.txt"
  exit 1
fi

# Function to start the coordinator
start_coordinator() {
  local log_file="$LOG_DIR/coordinator_${TIMESTAMP}.log"
  
  echo "Starting crawler coordinator - Log: $log_file"
  
  # Run the coordinator script
  python "crypto_pipeline/collector/crawl_coordinator.py" > "$log_file" 2>&1 &
  
  # Store the process ID
  local pid=$!
  echo "$pid" > "$LOG_DIR/coordinator.pid"
  echo "Coordinator started with PID: $pid"
  
  # Allow the coordinator to initialize
  sleep 5
}

# Function to start a crawler instance
start_crawler() {
  local instance_id=$1
  local log_file="$LOG_DIR/crawler_${instance_id}_${TIMESTAMP}.log"
  local coordinator_flag=""
  
  if [ "$COORDINATOR_ENABLED" = true ]; then
    coordinator_flag="--coordinator"
  fi
  
  echo "Starting crawler instance #$instance_id - Log: $log_file"
  
  # Run the Python script with instance ID as an argument
  python "crypto_pipeline/collector/crawl_worker.py" --instance-id "$instance_id" $coordinator_flag > "$log_file" 2>&1 &
  
  # Store the process ID
  local pid=$!
  echo "$pid" > "$LOG_DIR/crawler_${instance_id}.pid"
  echo "Crawler instance #$instance_id started with PID: $pid"
}

# Start the coordinator if enabled
if [ "$COORDINATOR_ENABLED" = true ]; then
  echo "Running in coordinator mode"
  start_coordinator
else
  echo "Running in standalone mode (no coordinator)"
fi

# Start all crawler instances
echo "Starting $NUM_INSTANCES crawler instances..."
for i in $(seq 1 $NUM_INSTANCES); do
  start_crawler $i
  sleep 2 # Small delay to prevent startup race conditions
done

echo "All $NUM_INSTANCES crawler instances started!"
echo "Coordinator mode: $COORDINATOR_ENABLED"
echo "Each instance logs to a separate file in $LOG_DIR"
echo ""
echo "To monitor all logs in real-time, run: tail -f $LOG_DIR/crawler_*_$TIMESTAMP.log"
echo "To monitor coordinator log: tail -f $LOG_DIR/coordinator_$TIMESTAMP.log"
echo "To check running instances: ps aux | grep crawl_"
echo "To stop all instances: pkill -f crawl_"

# Create a status checking script
cat > check_distributed.sh << 'EOF'
#!/bin/bash
echo "Currently running distributed crawler system:"
echo "---------------------------------------------"
echo -n "Coordinator: "
ps aux | grep "[c]rawl_coordinator.py" | wc -l
echo -n "Crawlers: "
ps aux | grep "[c]rawl_worker.py" | wc -l
echo "---------------------------------------------"
echo "Coordinator process:"
ps aux | grep "[c]rawl_coordinator.py"
echo "---------------------------------------------"
echo "Crawler processes:"
ps aux | grep "[c]rawl_worker.py"
EOF

chmod +x check_distributed.sh
echo "Created check_distributed.sh script to monitor running system"

# Create a stop script to gracefully stop all components
cat > stop_distributed.sh << 'EOF'
#!/bin/bash
echo "Stopping all distributed crawler components..."

# Stop crawlers first
echo "Stopping crawler instances..."
pkill -f crawl_worker.py

# Then stop coordinator
echo "Stopping coordinator..."
pkill -f crawl_coordinator.py

echo "All components stopped."
EOF

chmod +x stop_distributed.sh
echo "Created stop_distributed.sh script to stop all components" 