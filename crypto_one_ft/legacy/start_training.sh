#!/bin/bash

# Crypto One FT - Training Start Script
# This script handles feature building and training with an interactive menu
# Just run: ./start_training.sh

# Don't exit on error for the feature building step
set +e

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

# Function to show cursor on exit and cleanup
cleanup() {
    tput cnorm 2>/dev/null || true
    # Clean up any temporary files
    rm -f .docker_check_result_* 2>/dev/null
    rm -f .training_image_build.log 2>/dev/null
    rm -f .postgres_start.log 2>/dev/null
    rm -f .feature_output.log 2>/dev/null
    rm -rf .crypto_one_ft_training_* 2>/dev/null
}
trap cleanup EXIT

# Clean up any leftover temp files from previous runs
rm -f .docker_check_result_* 2>/dev/null
rm -f .training_image_build.log 2>/dev/null
rm -f .postgres_start.log 2>/dev/null
rm -f .feature_output.log 2>/dev/null
rm -rf .crypto_one_ft_training_* 2>/dev/null

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to show simple spinner
show_simple_spinner() {
    local task="$1"
    local spinner_frames=("⠋" "⠙" "⠹" "⠸" "⠼" "⠴" "⠦" "⠧" "⠇" "⠏")
    local frame_index=0
    
    while true; do
        echo -ne "\r${CYAN}${spinner_frames[$frame_index]}${NC} ${task}..."
        frame_index=$(( (frame_index + 1) % ${#spinner_frames[@]} ))
        sleep 0.1
    done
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

# Function to show progress with live output
show_progress_with_output() {
    local task="$1"
    local log_file="$2"
    local start_time=$(date +%s)
    
    # Expo-style spinner frames
    local spinner_frames=("⠋" "⠙" "⠹" "⠸" "⠼" "⠴" "⠦" "⠧" "⠇" "⠏")
    local frame_index=0
    local last_line=""
    
    # Initial display
    echo -e "${CYAN}${spinner_frames[0]}${NC} ${task} ${DIM}(0s)${NC}"
    echo -e "${DIM}  └─ Starting...${NC}"
    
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
        
        # Get last line from log file if it exists
        if [ -f "$log_file" ]; then
            local new_last_line=$(tail -1 "$log_file" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-60)
            if [ -n "$new_last_line" ] && [ "$new_last_line" != "$last_line" ]; then
                last_line="$new_last_line"
            fi
        fi
        
        # Move cursor up and clear lines
        echo -ne "\033[2A\033[K"
        
        # Display progress
        echo -e "${CYAN}${spinner}${NC} ${task} ${DIM}(${time_display})${NC}"
        
        # Display current activity
        if [ -n "$last_line" ]; then
            echo -e "${DIM}  └─ ${last_line}...${NC}"
        else
            echo -e "${DIM}  └─ Working...${NC}"
        fi
        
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

# Function to complete a task with output
complete_task_with_output() {
    # Kill the progress indicator
    kill $1 2>/dev/null || true
    wait $1 2>/dev/null || true
    # Clear the progress lines
    echo -ne "\033[2A\033[K"
    echo -e "${GREEN}✓${NC} ${DIM}$2${NC}"
    echo -ne "\033[K"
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
echo -e "${BOLD}Crypto One FT - Model Training${NC}"
echo -e "${DIM}Preparing training environment...${NC}"
echo ""

# Check if Docker is running with timeout
show_simple_spinner "Checking Docker" &
spinner_pid=$!

# Run docker info with timeout in background
docker_check_result=""
TEMP_CHECK_FILE=".docker_check_result_$$"
(
    if timeout 5 docker info &>/dev/null 2>&1; then
        echo "success" > "$TEMP_CHECK_FILE"
    else
        echo "failed" > "$TEMP_CHECK_FILE"
    fi
) &

# Wait for the check to complete
wait $!

# Kill the spinner
kill $spinner_pid 2>/dev/null || true
wait $spinner_pid 2>/dev/null || true

# Read the result
if [ -f "$TEMP_CHECK_FILE" ]; then
    docker_check_result=$(cat "$TEMP_CHECK_FILE")
    rm -f "$TEMP_CHECK_FILE"
fi

if [ "$docker_check_result" = "success" ]; then
    echo -e "\r${GREEN}✓${NC} ${DIM}Docker is running${NC}                    "
else
    echo -e "\r${RED}✗${NC} Docker is not running                    "
    echo -e "${DIM}Please start Docker Desktop first${NC}"
    cleanup
    exit 1
fi

# Check for docker-compose
if ! command_exists docker-compose; then
    # Try docker compose (newer syntax)
    if docker compose version &>/dev/null 2>&1; then
        COMPOSE_CMD="docker compose"
    else
        echo -e "${RED}✗${NC} docker-compose not found"
        echo -e "${DIM}Install with: brew install docker-compose${NC}"
        cleanup
        exit 1
    fi
else
    COMPOSE_CMD="docker-compose"
fi

# Build or use cached training image
TRAINING_IMAGE="crypto_one_ft_training:latest"
USE_CACHED_IMAGE=false

# Check if training image exists
show_simple_spinner "Checking for cached training image" &
spinner_pid=$!

# Check image in background
image_exists=false
if docker image inspect $TRAINING_IMAGE &>/dev/null 2>&1; then
    image_exists=true
fi

# Kill spinner
kill $spinner_pid 2>/dev/null || true
wait $spinner_pid 2>/dev/null || true

if [ "$image_exists" = true ]; then
    echo -e "\r${GREEN}✓${NC} ${DIM}Using cached training image${NC}                    "
    USE_CACHED_IMAGE=true
else
    echo -e "\r${YELLOW}⚠${NC} ${DIM}Training image not found${NC}                    "
    
    # Start building in background
    show_progress_with_output "Building training image (one-time setup)" ".training_image_build.log" &
    progress_pid=$!
    
    # Create a Dockerfile for the training image in current directory
    cat > Dockerfile.training << 'EOF'
FROM python:3.9

WORKDIR /workspace

# Install all training dependencies
RUN pip install --no-cache-dir \
    torch pandas numpy scikit-learn matplotlib seaborn \
    asyncpg psycopg2-binary tqdm rich optuna imbalanced-learn

# Set Python to unbuffered mode
ENV PYTHONUNBUFFERED=1

CMD ["/bin/bash"]
EOF
    
    # Build the image
    docker build -t $TRAINING_IMAGE -f Dockerfile.training . &>.training_image_build.log 2>&1
    build_result=$?
    
    # Clean up
    rm -f Dockerfile.training
    
    if [ $build_result -eq 0 ]; then
        complete_task_with_output $progress_pid "Training image built and cached"
        USE_CACHED_IMAGE=true
    else
        complete_task_with_output $progress_pid "Failed to build training image - will install at runtime"
        TRAINING_IMAGE="python:3.9"
    fi
fi

# Check if features already exist
features_exist=false
feature_info=""
if [ -f "features/df.pkl" ] && [ -f "features/scalers.pkl" ]; then
    features_exist=true
    # Check how old the features are
    if [ "$(uname)" = "Darwin" ]; then
        # macOS
        feature_age=$(( ($(date +%s) - $(stat -f %m "features/df.pkl")) / 86400 ))
    else
        # Linux
        feature_age=$(( ($(date +%s) - $(stat -c %Y "features/df.pkl")) / 86400 ))
    fi
    
    # Try to detect what type of features these are from the last build log
    if [ -f ".feature_output.log" ]; then
        if grep -q "Using EXACT metrics only" .feature_output.log; then
            feature_info=" (exact metrics)"
        elif grep -q "Using tiered approach" .feature_output.log; then
            feature_info=" (tiered approach)"
        elif grep -q "exact_only=False, max_staleness_minutes=1" .feature_output.log; then
            feature_info=" (recent metrics)"
        fi
    fi
    
    echo -e "${GREEN}✓${NC} ${DIM}Features found (${feature_age} days old${feature_info})${NC}"
fi

# Check if postgres is running
postgres_running=false
if docker ps --format "{{.Names}}" | grep -q "crypto_one_postgres"; then
    postgres_running=true
fi

# Always ask about features
need_features=false
if [ "$features_exist" = false ]; then
    need_features=true
    echo -e "${YELLOW}⚠${NC} Features not found - need to build them"
else
    # Features exist - always ask if user wants to rebuild with different settings
    echo ""
    echo -e "${CYAN}Would you like to rebuild features?${NC}"
    echo -e "${DIM}Current features are ${feature_age} days old${feature_info}${NC}"
    echo ""
    echo -e "  ${BOLD}1)${NC} Yes, rebuild with different quality settings"
    echo -e "  ${BOLD}2)${NC} No, use existing features"
    echo ""
    
    tput cnorm 2>/dev/null || true
    read -p "Enter choice (1-2): " rebuild_choice
    tput civis 2>/dev/null || true
    
    if [ "$rebuild_choice" = "1" ]; then
        need_features=true
    fi
fi

# If we need features but postgres isn't running, handle it
if [ "$need_features" = true ] && [ "$postgres_running" = false ]; then
    echo ""
    echo -e "${YELLOW}⚠${NC} Database is not running (required for feature building)"
    echo ""
    echo -e "${CYAN}Would you like to:${NC}"
    echo -e "  ${BOLD}1)${NC} Start the database and build features"
    echo -e "  ${BOLD}2)${NC} Skip feature building"
    echo -e "  ${BOLD}3)${NC} Exit"
    echo ""
    
    tput cnorm 2>/dev/null || true
    read -p "Enter choice (1-3): " choice
    tput civis 2>/dev/null || true
    
    case $choice in
        1)
            echo ""
            show_progress "Starting database" "15s" &
            progress_pid=$!
            
            # Start just the postgres service
            $COMPOSE_CMD up -d postgres &>.postgres_start.log 2>&1
            
            # Wait for postgres to be healthy
            max_attempts=30
            attempt=0
            while [ $attempt -lt $max_attempts ]; do
                if docker ps --format "{{.Names}}" | grep -q "crypto_one_postgres" && \
                   docker exec crypto_one_postgres pg_isready -U crypto -d crypto_one &>/dev/null; then
                    postgres_running=true
                    break
                fi
                sleep 1
                attempt=$((attempt + 1))
            done
            
            if [ "$postgres_running" = true ]; then
                complete_task $progress_pid "Database started successfully"
            else
                fail_task $progress_pid "Failed to start database"
                echo -e "${DIM}See .postgres_start.log for details${NC}"
                need_features=false
            fi
            ;;
        2)
            echo -e "${YELLOW}⚠${NC} ${DIM}Skipping feature building${NC}"
            need_features=false
            ;;
        3)
            echo -e "${DIM}Exiting...${NC}"
            cleanup
            exit 0
            ;;
        *)
            echo -e "${RED}✗${NC} Invalid choice"
            need_features=false
            ;;
    esac
    echo ""
fi

# Stop any other data collection containers (but not postgres)
running_containers=$(docker ps --format "{{.Names}}" | grep -E "^(crypto_one_|docker-)" | grep -v postgres | wc -l)

if [ "$running_containers" -gt 0 ]; then
    show_progress "Stopping data collection services" "10s" &
    progress_pid=$!
    
    # Stop all data collection containers except postgres
    docker ps --format "{{.Names}}" | grep -E "^(crypto_one_|docker-)" | grep -v postgres | xargs -r docker stop &>/dev/null 2>&1 || true
    
    complete_task $progress_pid "Data collection services stopped"
    echo -e "${DIM}Note: Training requires significant resources${NC}"
    echo ""
fi

# Build features if needed
feature_build_arg=""
if [ "$need_features" = true ] && [ "$postgres_running" = true ]; then
    # Ask for feature quality preference
    echo ""
    echo -e "${BOLD}Select Feature Quality:${NC}"
    echo ""
    echo -e "  ${BOLD}1)${NC} Exact metrics only ${DIM}(±1 second, highest quality)${NC}"
    echo -e "  ${BOLD}2)${NC} Recent metrics ${DIM}(±1 minute, more data)${NC}"
    echo -e "  ${BOLD}3)${NC} Tiered approach ${DIM}(±5 minutes, maximum data with quality labels)${NC}"
    echo ""
    
    tput cnorm 2>/dev/null || true
    read -p "Enter choice (1-3) [default: 3]: " feature_choice
    tput civis 2>/dev/null || true
    
    case $feature_choice in
        1)
            feature_build_arg="exact"
            echo -e "${CYAN}→${NC} Using exact metrics only"
            ;;
        2)
            feature_build_arg="recent"
            echo -e "${CYAN}→${NC} Using recent metrics (±1 minute)"
            ;;
        3|"")
            feature_build_arg=""
            echo -e "${CYAN}→${NC} Using tiered approach with quality labels"
            ;;
        *)
            echo -e "${YELLOW}⚠${NC} Invalid choice, using default (tiered approach)"
            feature_build_arg=""
            ;;
    esac
    
    echo ""
    show_progress_with_output "Building features from database" ".feature_output.log" &
    progress_pid=$!
    
    # Database connection settings
    DB_HOST="crypto_one_postgres"
    DB_PORT="5432"
    NETWORK_ARG="--network crypto_one_ft_crypto_network"
    
    # Create a temporary directory and copy necessary files
    TEMP_DIR="$(pwd)/.crypto_one_ft_training_$$"
    mkdir -p "$TEMP_DIR"
    
    # Copy necessary directories for feature building
    cp -r features "$TEMP_DIR/" 2>/dev/null || mkdir -p "$TEMP_DIR/features"
    cp -r utils "$TEMP_DIR/" 2>/dev/null || mkdir -p "$TEMP_DIR/utils"
    cp -r data "$TEMP_DIR/" 2>/dev/null || mkdir -p "$TEMP_DIR/data"
    
    # Run feature building in Docker with the selected argument
    if [ "$USE_CACHED_IMAGE" = true ]; then
        # Use cached image with dependencies
        docker run --rm \
            $NETWORK_ARG \
            -e POSTGRES_USER=crypto \
            -e POSTGRES_PASSWORD=crypto \
            -e POSTGRES_DB=crypto_one \
            -e POSTGRES_HOST=$DB_HOST \
            -e POSTGRES_PORT=$DB_PORT \
            -v "$TEMP_DIR:/workspace" \
            -w /workspace \
            $TRAINING_IMAGE \
            python features/feature_builder.py $feature_build_arg &>.feature_output.log 2>&1
    else
        # Install dependencies first
        docker run --rm \
            $NETWORK_ARG \
            -e POSTGRES_USER=crypto \
            -e POSTGRES_PASSWORD=crypto \
            -e POSTGRES_DB=crypto_one \
            -e POSTGRES_HOST=$DB_HOST \
            -e POSTGRES_PORT=$DB_PORT \
            -v "$TEMP_DIR:/workspace" \
            -w /workspace \
            $TRAINING_IMAGE \
            bash -c "pip install -q pandas numpy scikit-learn asyncpg psycopg2-binary && python features/feature_builder.py $feature_build_arg" &>.feature_output.log 2>&1
    fi
    
    feature_result=$?
    
    if [ $feature_result -eq 0 ]; then
        complete_task_with_output $progress_pid "Features built successfully"
        # Copy feature files back
        cp -r "$TEMP_DIR/features/"*.pkl features/ 2>/dev/null || true
        cp -r "$TEMP_DIR/data/"* data/ 2>/dev/null || true
        
        # Show feature stats from log
        if [ -f .feature_output.log ]; then
            echo ""
            echo -e "${DIM}Feature statistics:${NC}"
            grep -E "(Loaded|exact:|recent:|stale:|Class|quality)" .feature_output.log | tail -10 | while IFS= read -r line; do
                echo -e "${DIM}  $line${NC}"
            done
        fi
    else
        complete_task_with_output $progress_pid "Feature building failed"
        if [ -f .feature_output.log ]; then
            echo -e "${DIM}Error details:${NC}"
            tail -10 .feature_output.log | while IFS= read -r line; do
                echo -e "${DIM}  $line${NC}"
            done
        fi
        echo -e "${YELLOW}Note:${NC} ${DIM}Training will use existing features if available${NC}"
    fi
    
    # Clean up temp dir from feature building
    rm -rf "$TEMP_DIR"
fi

# Wait a moment before showing menu
sleep 2

# Get list of training scripts
echo ""
echo -e "${BOLD}Select Training Configuration:${NC}"
echo ""

# Find all training scripts
training_scripts=(
    "models/train.py:Standard training with default parameters"
    "models/train_capped.py:Class-capped training (all classes equal size)"
    "models/train_optuna.py:Optuna-optimized hyperparameter training"
    "models/train_best.py:Train with best Optuna parameters (F1=0.5473)"
    "models/train_balanced.py:SMOTE + balanced training for severe imbalance"
    "models/train_finetune.py:Fine-tune balanced model with advanced techniques"
    "models/train_ensemble.py:5-fold ensemble training for stability"
    "models/train_focal.py:Focal loss training for imbalanced data"
    "models/train_sell.py:Sell timing model training"
)

# Display menu
selected=0
key=""

# Function to display menu
display_menu() {
    local i=0
    for script_info in "${training_scripts[@]}"; do
        IFS=':' read -r script_path description <<< "$script_info"
        script_name=$(basename "$script_path" .py)
        
        if [ $i -eq $selected ]; then
            echo -e "  ${CYAN}▸${NC} ${BOLD}$script_name${NC}"
            echo -e "    ${DIM}$description${NC}"
        else
            echo -e "    $script_name"
            echo -e "    ${DIM}$description${NC}"
        fi
        echo ""
        ((i++))
    done
}

# Show cursor for menu interaction
tput cnorm 2>/dev/null || true

# Interactive menu loop
while true; do
    # Clear and redraw
    clear
    echo ""
    echo -e "${BOLD}Crypto One FT - Model Training${NC}"
    echo -e "${DIM}Use arrow keys to select, Enter to confirm${NC}"
    echo ""
    
    display_menu
    
    # Read single keypress
    read -rsn1 key
    
    # Handle arrow keys (they send escape sequences)
    if [[ $key == $'\x1b' ]]; then
        read -rsn2 key
        case $key in
            '[A') # Up arrow
                ((selected--))
                if [ $selected -lt 0 ]; then
                    selected=$((${#training_scripts[@]} - 1))
                fi
                ;;
            '[B') # Down arrow
                ((selected++))
                if [ $selected -ge ${#training_scripts[@]} ]; then
                    selected=0
                fi
                ;;
        esac
    elif [[ $key == "" ]]; then # Enter key
        break
    fi
done

# Get selected script
IFS=':' read -r selected_script description <<< "${training_scripts[$selected]}"

# Clear for training
clear

# Hide cursor again
tput civis 2>/dev/null || true

echo ""
echo -e "${BOLD}Crypto One FT - Model Training${NC}"
echo -e "${DIM}Running: $(basename $selected_script .py)${NC}"
echo ""
echo -e "${DIM}─────────────────────────────────────────${NC}"
echo ""

# Show cursor for training output
tput cnorm 2>/dev/null || true

# Create a new temporary directory for training
TEMP_DIR="$(pwd)/.crypto_one_ft_training_$$"
mkdir -p "$TEMP_DIR"

# Copy necessary directories
echo "Preparing training files..."
cp -r models "$TEMP_DIR/" 2>/dev/null || echo "Warning: Could not copy models directory"
cp -r features "$TEMP_DIR/" 2>/dev/null || echo "Warning: Could not copy features directory"
cp -r data "$TEMP_DIR/" 2>/dev/null || mkdir -p "$TEMP_DIR/data"
cp -r utils "$TEMP_DIR/" 2>/dev/null || echo "Warning: Could not copy utils directory"

# Determine network settings for training
if [ "$postgres_running" = true ]; then
    NETWORK_ARG="--network crypto_one_ft_crypto_network"
    DB_HOST="crypto_one_postgres"
    DB_PORT="5432"
else
    NETWORK_ARG=""
    DB_HOST="host.docker.internal"
    DB_PORT="5434"
fi

# Run training
if [ "$USE_CACHED_IMAGE" = true ]; then
    # Use cached image - no dependency installation needed!
    docker run --rm -it \
        $NETWORK_ARG \
        -e POSTGRES_USER=crypto \
        -e POSTGRES_PASSWORD=crypto \
        -e POSTGRES_DB=crypto_one \
        -e POSTGRES_HOST=$DB_HOST \
        -e POSTGRES_PORT=$DB_PORT \
        -e PYTHONUNBUFFERED=1 \
        -v "$TEMP_DIR:/workspace" \
        -w /workspace \
        $TRAINING_IMAGE \
        python "$selected_script"
else
    # Create a wrapper script for better output
    cat > "$TEMP_DIR/run_training.sh" << 'EOF'
#!/bin/bash
echo -e "\033[0;36m⠋\033[0m Installing dependencies..."
echo -e "\033[2m  └─ Installing torch (this may take a minute)...\033[0m"
pip install torch --progress-bar off 2>&1 | grep -E "(Collecting|Downloading|Installing|Successfully)" | sed 's/^/     /'
echo -e "\033[2m  └─ Installing other packages...\033[0m"
pip install pandas numpy scikit-learn matplotlib seaborn asyncpg psycopg2-binary tqdm rich optuna imbalanced-learn --progress-bar off 2>&1 | grep -E "(Collecting|Downloading|Installing|Successfully)" | sed 's/^/     /'
echo -e "\033[0;32m✓\033[0m \033[2mDependencies installed\033[0m"
echo ""
echo "Starting training..."
EOF
    echo "python $selected_script" >> "$TEMP_DIR/run_training.sh"
    chmod +x "$TEMP_DIR/run_training.sh"
    
    # Install dependencies at runtime with better output
    docker run --rm -it \
        $NETWORK_ARG \
        -e POSTGRES_USER=crypto \
        -e POSTGRES_PASSWORD=crypto \
        -e POSTGRES_DB=crypto_one \
        -e POSTGRES_HOST=$DB_HOST \
        -e POSTGRES_PORT=$DB_PORT \
        -e PYTHONUNBUFFERED=1 \
        -v "$TEMP_DIR:/workspace" \
        -w /workspace \
        $TRAINING_IMAGE \
        bash /workspace/run_training.sh
fi

# Copy results back
echo ""
echo "Saving results..."
cp -r "$TEMP_DIR/models/"* models/ 2>/dev/null || true
cp -r "$TEMP_DIR/features/"*.pkl features/ 2>/dev/null || true
cp -r "$TEMP_DIR/data/"* data/ 2>/dev/null || true

# Clean up
rm -rf "$TEMP_DIR"

# Training complete message
echo ""
echo -e "${DIM}─────────────────────────────────────────${NC}"
echo ""
echo -e "${GREEN}${BOLD}Training completed!${NC}"
echo ""
echo -e "${CYAN}Model saved to:${NC} models/"
echo -e "${CYAN}To run inference:${NC} cd inference_deployment && ./start.sh"
echo -e "${CYAN}To train again:${NC} ./start_training.sh"
echo "" 