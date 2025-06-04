#!/bin/bash

# Stop Crypto One FT Services

echo "🛑 Stopping Crypto One FT Services"
echo "=================================="

# Stop Docker containers
if command -v docker >/dev/null 2>&1; then
    echo "Stopping all Docker containers..."
    docker-compose down 2>/dev/null || docker compose down 2>/dev/null || true
    echo "✅ Services stopped"
else
    echo "Docker not found - nothing to stop"
fi

# Kill any processes on port 8000 just in case
if command -v lsof >/dev/null 2>&1; then
    if lsof -ti:8000 >/dev/null 2>&1; then
        echo "Cleaning up port 8000..."
        lsof -ti:8000 | xargs kill -9 2>/dev/null || true
    fi
fi

echo ""
echo "✅ All services stopped"
echo ""
echo "To start again, just run: ./start.sh" 