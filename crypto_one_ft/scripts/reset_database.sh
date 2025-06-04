#!/bin/bash
# Reset the Crypto One FT database to start fresh

echo "🚨 WARNING: This will delete ALL data in the crypto_one database!"
echo "Press Ctrl+C to cancel, or Enter to continue..."
read

echo "Stopping all services..."
docker compose -f crypto_one_ft/docker/docker-compose.yml down

echo "Clearing all data from tables..."
docker compose -f crypto_one_ft/docker/docker-compose.yml run --rm db psql -U crypto -d crypto_one -c "
TRUNCATE TABLE raw_swaps CASCADE;
TRUNCATE TABLE matched_trades CASCADE;
TRUNCATE TABLE token_metrics CASCADE;
"

echo "Resetting sequences..."
docker compose -f crypto_one_ft/docker/docker-compose.yml run --rm db psql -U crypto -d crypto_one -c "
ALTER SEQUENCE matched_trades_id_seq RESTART WITH 1;
"

echo "✅ Database reset complete!"
echo ""
echo "To start fresh data collection:"
echo "1. Start the system: docker compose -f crypto_one_ft/docker/docker-compose.yml up -d"
echo "2. Monitor activity: python crypto_one_ft/monitor_activity.py"
echo ""
echo "The enricher will start collecting token metrics after swaps begin flowing."
echo "The matcher will only match trades within the same wallet now." 