#!/bin/bash
echo "Stopping all distributed crawler components..."

# Stop crawlers first
echo "Stopping crawler instances..."
pkill -f crawl_worker.py

# Then stop coordinator
echo "Stopping coordinator..."
pkill -f crawl_coordinator.py

echo "All components stopped."
