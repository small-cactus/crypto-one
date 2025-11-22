#!/bin/bash

# Crypto One FT - Universal Start Script
# This single script handles EVERYTHING automatically
# Just run: ./start.sh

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

# Function to install Homebrew (macOS)
install_homebrew() {
    show_progress "Installing Homebrew" "2-3 minutes" &
    local progress_pid=$!
    
    # Install Homebrew silently
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" </dev/null &>/tmp/homebrew_install.log
    
    # Add Homebrew to PATH for this session
    if [[ -f "/opt/homebrew/bin/brew" ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)" 2>/dev/null
    elif [[ -f "/usr/local/bin/brew" ]]; then
        eval "$(/usr/local/bin/brew shellenv)" 2>/dev/null
    fi
    
    complete_task $progress_pid "Homebrew installed"
}

# Clear screen for clean start
clear

# Minimal header (Expo style)
echo ""
echo -e "${BOLD}Crypto One FT${NC}"
echo -e "${DIM}Setting up your environment...${NC}"
echo ""

# Check OS
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo -e "${RED}✗${NC} This script requires macOS"
    show_cursor
    exit 1
fi

# Check and install Homebrew if needed
if ! command_exists brew; then
    install_homebrew
fi

# Update Homebrew
if command_exists brew; then
    show_progress "Updating packages" "30s" &
    progress_pid=$!
    brew update &>/tmp/brew_update.log || true
    complete_task $progress_pid "Packages updated"
fi

# Check and install Docker if needed
if ! command_exists docker; then
    show_progress "Installing Docker Desktop" "3-5 min" &
    progress_pid=$!
    
    # Install Docker Desktop using Homebrew
    brew install --cask docker &>/tmp/docker_install.log
    
    complete_task $progress_pid "Docker Desktop installed"
    
    # Start Docker Desktop
    show_progress "Starting Docker" "1-2 min" &
    progress_pid=$!
    
    open -a Docker
    
    # Wait for Docker to start
    while ! docker info &>/dev/null; do
        sleep 2
    done
    
    complete_task $progress_pid "Docker started"
else
    # Check if Docker daemon is running
    if ! docker info &>/dev/null; then
        show_progress "Starting Docker" "30-60s" &
        progress_pid=$!
        
        open -a Docker
        
        # Wait for Docker to start
        while ! docker info &>/dev/null; do
            sleep 2
        done
        
        complete_task $progress_pid "Docker started"
    fi
fi

# Check for docker-compose
if ! command_exists docker-compose; then
    # Try docker compose (newer syntax)
    if docker compose version &>/dev/null; then
        COMPOSE_CMD="docker compose"
    else
        show_progress "Installing docker-compose" "30s" &
        progress_pid=$!
        brew install docker-compose &>/tmp/compose_install.log
        COMPOSE_CMD="docker-compose"
        complete_task $progress_pid "docker-compose installed"
    fi
else
    COMPOSE_CMD="docker-compose"
fi

# Check if model files exist
if [ ! -f "models/ft.pt" ]; then
    echo -e "${RED}✗${NC} Model file not found at ${DIM}models/ft.pt${NC}"
    show_cursor
    exit 1
fi

if [ ! -f "features/scalers.pkl" ]; then
    echo -e "${RED}✗${NC} Scaler file not found at ${DIM}features/scalers.pkl${NC}"
    show_cursor
    exit 1
fi

# Build the Docker image
show_progress "Building container" "2-4 min" &
progress_pid=$!

# Build quietly
$COMPOSE_CMD build inference &>/tmp/docker_build.log
build_result=$?

if [ $build_result -eq 0 ]; then
    complete_task $progress_pid "Container ready"
else
    fail_task $progress_pid "Build failed"
    echo -e "${DIM}See /tmp/docker_build.log for details${NC}"
    show_cursor
    exit 1
fi

# Clear for app start
clear

# Show cursor again for interactive mode
show_cursor

# Start the inference service (suppress Docker's output)
$COMPOSE_CMD run --rm -it inference 2>/dev/null

# When the user exits, show a friendly message
echo ""
echo -e "${GREEN}${BOLD}Thanks for using Crypto One FT!${NC}"
echo ""
echo -e "${CYAN}To run again, just use:${NC} ${BOLD}./start.sh${NC}"
echo "" 