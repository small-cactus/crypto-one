#!/bin/bash
# Stop the running inference server

echo "Stopping inference server..."
SERVER_PID=$(ps -ef | grep 'python scripts/run_inference_server.py' | grep -v grep | awk '{print $2}')

if [ -z "$SERVER_PID" ]; then
    echo "No running inference server found."
    exit 0
fi

echo "Found inference server process with PID $SERVER_PID"
kill -TERM $SERVER_PID

# Wait a moment and check if it's still running
sleep 2
if ps -p $SERVER_PID > /dev/null; then
    echo "Server still running, forcing shutdown..."
    kill -9 $SERVER_PID
    
    # Check again
    sleep 1
    if ps -p $SERVER_PID > /dev/null; then
        echo "❌ Failed to stop server process."
        exit 1
    fi
fi

echo "✅ Inference server stopped successfully." 