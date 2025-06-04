#!/bin/bash

# Crypto One FT - Data Collection Start Script
# This single script handles all data collection services automatically
# Just run: ./start_data_collection.sh

set -e  # Exit on any error

# Colors for output (muted like Expo)
DIM='\033[2m'
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# Hide cursor for cleaner output
tput civis 2>/dev/null || true

# Function to show cursor on exit
show_cursor() {
    tput cnorm 2>/dev/null || true
}
trap show_cursor EXIT

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to show progress with elapsed time and spinner
show_progress() {
    local task="$1"
    local estimated_time="$2"
    local start_time=$(date +%s)
    
    # Expo-style spinner frames
    local spinner_frames=("⠋" "⠙" "⠹" "⠸" "⠼" "⠴" "⠦" "⠧" "⠇" "⠏")
    local frame_index=0
    
    while true; do
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        local minutes=$((elapsed / 60))
        local seconds=$((elapsed % 60))
        
        # Get current spinner frame
        local spinner="${spinner_frames[$frame_index]}"
        
        # Format time display
        local time_display=""
        if [ $minutes -gt 0 ]; then
            time_display="${minutes}m ${seconds}s"
        else
            time_display="${seconds}s"
        fi
        
        # Display with spinner (Expo style - muted colors)
        echo -ne "\r${CYAN}${spinner}${NC} ${task} ${DIM}(${time_display})${NC}                    "
        
        # Update spinner frame
        frame_index=$(( (frame_index + 1) % ${#spinner_frames[@]} ))
        
        # Small delay for smooth animation
        sleep 0.1
    done
}

# Function to complete a task
complete_task() {
    # Kill the progress indicator
    kill $1 2>/dev/null || true
    wait $1 2>/dev/null || true
    echo -ne "\r${GREEN}✓${NC} ${DIM}$2${NC}                                               \n"
}

# Function to fail a task
fail_task() {
    # Kill the progress indicator
    kill $1 2>/dev/null || true
    wait $1 2>/dev/null || true
    echo -ne "\r${RED}✗${NC} $2                                               \n"
}

# Clear screen for clean start
clear

# Minimal header (Expo style)
echo ""
echo -e "${BOLD}Crypto One FT - Data Collection${NC}"
echo -e "${DIM}Starting all data collection services...${NC}"
echo ""

# Check if Docker is running
if ! docker info &>/dev/null; then
    echo -e "${RED}✗${NC} Docker is not running"
    echo -e "${DIM}Please start Docker Desktop first${NC}"
    show_cursor
    exit 1
fi

# Check for docker-compose
if ! command_exists docker-compose; then
    # Try docker compose (newer syntax)
    if docker compose version &>/dev/null; then
        COMPOSE_CMD="docker compose"
    else
        echo -e "${RED}✗${NC} docker-compose not found"
        echo -e "${DIM}Install with: brew install docker-compose${NC}"
        show_cursor
        exit 1
    fi
else
    COMPOSE_CMD="docker-compose"
fi

# Stop ALL existing containers from both docker-compose files
show_progress "Stopping all existing services" "10s" &
progress_pid=$!

# Stop containers from main docker-compose.yml
$COMPOSE_CMD down &>/tmp/docker_down_main.log 2>&1

# Stop containers from docker/docker-compose.yml if they exist
if [ -f "docker/docker-compose.yml" ]; then
    $COMPOSE_CMD -f docker/docker-compose.yml down &>/tmp/docker_down_docker.log 2>&1
fi

# Also stop any orphaned containers with our naming patterns
docker ps -a --format "{{.Names}}" | grep -E "^(crypto_one_|docker-)" | xargs -r docker stop &>/dev/null 2>&1 || true
docker ps -a --format "{{.Names}}" | grep -E "^(crypto_one_|docker-)" | xargs -r docker rm &>/dev/null 2>&1 || true

complete_task $progress_pid "All existing services stopped"

# Build containers if needed
show_progress "Building containers" "1-2 min" &
progress_pid=$!

$COMPOSE_CMD build &>/tmp/docker_build.log
build_result=$?

if [ $build_result -eq 0 ]; then
    complete_task $progress_pid "Containers built"
else
    fail_task $progress_pid "Build failed"
    echo -e "${DIM}See /tmp/docker_build.log for details${NC}"
    show_cursor
    exit 1
fi

# Start all services
show_progress "Starting services" "30s" &
progress_pid=$!

$COMPOSE_CMD up -d &>/tmp/docker_up.log
up_result=$?

if [ $up_result -eq 0 ]; then
    complete_task $progress_pid "All services started"
else
    fail_task $progress_pid "Failed to start services"
    echo -e "${DIM}See /tmp/docker_up.log for details${NC}"
    show_cursor
    exit 1
fi

# Wait for services to be healthy
show_progress "Waiting for services to be ready" "15s" &
progress_pid=$!

# Wait for postgres to be healthy
max_attempts=30
attempt=0
while [ $attempt -lt $max_attempts ]; do
    if $COMPOSE_CMD ps | grep -q "healthy"; then
        break
    fi
    sleep 1
    attempt=$((attempt + 1))
done

complete_task $progress_pid "Services are ready"

# Show service status
echo ""
echo -e "${BOLD}Service Status:${NC}"
echo ""

# Get service status
services=("postgres" "collector" "dexscreener" "fast_metrics" "trade_matcher")
for service in "${services[@]}"; do
    if $COMPOSE_CMD ps | grep -q "crypto_one_$service.*Up"; then
        echo -e "  ${GREEN}✓${NC} ${service}"
    else
        echo -e "  ${RED}✗${NC} ${service}"
    fi
done

echo ""
echo -e "${DIM}─────────────────────────────────────────${NC}"
echo ""

# Clear for monitor start
clear

# Show cursor again for interactive mode
show_cursor

# Start the monitor
echo -e "${BOLD}Crypto One FT - Activity Monitor${NC}"
echo -e "${DIM}Press Ctrl+C to stop${NC}"
echo ""

# Run the monitor
docker exec -it crypto_one_monitor python monitor_activity.py

# When the user exits, show a friendly message
echo ""
echo -e "${GREEN}${BOLD}Data collection services are still running in the background!${NC}"
echo ""
echo -e "${CYAN}To check status:${NC} docker-compose ps"
echo -e "${CYAN}To view logs:${NC} docker-compose logs -f [service_name]"
echo -e "${CYAN}To stop all services:${NC} docker-compose down"
echo -e "${CYAN}To restart monitor:${NC} ./start_data_collection.sh"
echo "" 