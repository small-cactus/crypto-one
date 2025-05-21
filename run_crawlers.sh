#!/bin/bash

# Script to launch multiple crawler instances in parallel
# Each instance will log to its own file

# Configuration
NUM_INSTANCES=10
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="crypto_pipeline/collector/crawl_worker.py"
VENV_PATH="venv"
LOG_DIR="logs/crawlers"
ENV_FILE=".env" # Environment variables file

# Create the log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Timestamp for this batch of crawlers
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

# Activate the virtual environment
source "$VENV_PATH/bin/activate"

# Verify Python and dependencies
python -c "import asyncpg, aiohttp, solana" 2>/dev/null
if [ $? -ne 0 ]; then
  echo "Error: Required Python dependencies not found. Make sure your virtual environment is properly set up."
  echo "You may need to run: pip install -r requirements.txt"
  exit 1
fi

# Function to start a crawler instance
start_crawler() {
  local instance_id=$1
  local log_file="$LOG_DIR/crawler_${instance_id}_${TIMESTAMP}.log"
  
  echo "Starting crawler instance #$instance_id - Log: $log_file"
  
  # Run the Python script with instance ID as an argument
  # The ampersand (&) makes it run in the background
  python "$PYTHON_SCRIPT" --instance-id "$instance_id" > "$log_file" 2>&1 &
  
  # Store the process ID
  local pid=$!
  echo "$pid" > "$LOG_DIR/crawler_${instance_id}.pid"
  echo "Crawler instance #$instance_id started with PID: $pid"
}

# Start all crawler instances
echo "Starting $NUM_INSTANCES crawler instances..."
for i in $(seq 1 $NUM_INSTANCES); do
  start_crawler $i
  sleep 1 # Small delay to prevent startup race conditions
done

echo "All $NUM_INSTANCES crawler instances started!"
echo "Each instance logs to a separate file in $LOG_DIR"
echo ""
echo "To monitor all logs in real-time, run: tail -f $LOG_DIR/crawler_*_$TIMESTAMP.log"
echo "To check running instances: ps aux | grep crawl_worker"
echo "To stop all instances: pkill -f crawl_worker.py"

# Create a simple status checking script
cat > check_crawlers.sh << 'EOF'
#!/bin/bash
echo "Currently running crawler instances:"
ps aux | grep "[c]rawl_worker.py" | wc -l
echo "-------------------------------------"
ps aux | grep "[c]rawl_worker.py"
EOF

chmod +x check_crawlers.sh
echo "Created check_crawlers.sh script to monitor running instances" 