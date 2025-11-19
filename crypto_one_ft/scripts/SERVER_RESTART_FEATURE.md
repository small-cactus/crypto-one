# Automatic Server Restart Feature

## Overview
The token analyzer now includes automatic server restart functionality to handle inference server crashes gracefully without losing trading positions. Additionally, it implements a grace period for N/A predictions to avoid premature position exits.

## Key Features

### 1. Automatic Detection & Restart
- Monitors inference server health every refresh cycle
- Automatically detects when server is down
- Attempts to restart the server up to 3 times
- Shows visual status indicators in the UI

### 2. Position Preservation
- **Holding status is maintained** during server restarts
- Buy price, timestamp, and confidence are preserved
- Stop loss tracking continues uninterrupted
- Trade history remains intact

### 3. Safety Mechanisms
- If server fails to restart after 3 attempts while holding a position, the system will:
  - Force sell the position for safety
  - Log the reason as "Server failure - safety sell"
  - Continue monitoring without predictions

### 4. N/A Prediction Grace Period
- When predictions become unavailable (N/A) while holding a position:
  - Starts a 10-second grace period before selling
  - Shows countdown timer in the UI
  - If valid prediction returns within grace period, cancels the sell
  - Only sells if N/A persists for full 10 seconds
  - Prevents premature exits during temporary server issues

### 5. Visual Indicators
The UI shows server status in the feature table header:
- ✅ Server OK - Normal operation
- 🔄 Server Restarting... - Restart in progress
- ❌ Server Down - Server unavailable

Additionally, when in N/A grace period while holding:
- ⏳ N/A Grace Period: Xs remaining - Shows countdown timer

## How It Works

1. **Detection**: Every refresh cycle checks if the server is responding
2. **Restart Process**:
   - Kill any existing server process
   - Wait 1 second for port to be freed
   - Start new server instance with same model
   - Wait up to 15 seconds for server to become healthy
3. **Recovery**:
   - Reset restart counter on successful restart
   - Resume predictions immediately
   - Update UI to show healthy status

## Testing

Use the provided test script to verify functionality:
```bash
python crypto_one_ft/scripts/test_server_restart.py
```

This script will simulate server crashes and verify automatic recovery.

## Configuration

- **Max restart attempts**: 3 (hardcoded)
- **Server health timeout**: 15 seconds
- **Port cleanup delay**: 1 second
- **N/A prediction grace period**: 10 seconds

## Benefits

1. **Reliability**: No manual intervention needed for server crashes
2. **Safety**: Positions are protected with automatic sell if recovery fails
3. **Transparency**: Clear visual feedback about server status
4. **Continuity**: Trading logic continues uninterrupted during brief outages 