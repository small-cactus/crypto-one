#!/bin/bash
# Start and monitor Crypto One FT services

echo "==================================="
echo "Starting Crypto One FT Services"
echo "==================================="

# Navigate to docker directory
cd crypto_one_ft/docker

# Stop any existing containers
echo "Stopping existing containers..."
docker compose down

# Start all services
echo "Starting services..."
docker compose up -d

# Wait for services to initialize
echo "Waiting for services to initialize..."
sleep 10

# Check service status
echo -e "\n==================================="
echo "Service Status"
echo "==================================="
docker compose ps

# Show logs for each service
echo -e "\n==================================="
echo "Recent Logs"
echo "==================================="

echo -e "\n--- Database ---"
docker compose logs db --tail 5

echo -e "\n--- Collector (Helius) ---"
docker compose logs collector --tail 10

echo -e "\n--- Fast Enricher ---"
docker compose logs fast-enricher --tail 10

echo -e "\n--- Slow Enricher (CoinGecko) ---"
docker compose logs enricher --tail 10

echo -e "\n--- Trade Matcher ---"
docker compose logs matcher --tail 10

# Run the debug script
echo -e "\n==================================="
echo "Running ML-Ready Trades Debug"
echo "==================================="
cd ../..
python crypto_one_ft/scripts/debug_ml_ready_trades.py

echo -e "\n==================================="
echo "Live Monitoring"
echo "==================================="
echo "You can now run the monitor in another terminal:"
echo "  python crypto_one_ft/monitor_activity.py"
echo ""
echo "To view logs:"
echo "  docker compose -f crypto_one_ft/docker/docker-compose.yml logs -f [service_name]"
echo ""
echo "To stop all services:"
echo "  docker compose -f crypto_one_ft/docker/docker-compose.yml down" 