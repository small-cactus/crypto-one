#!/usr/bin/env bash
# Initialize the database schema

echo "Waiting for PostgreSQL to be ready..."
sleep 5

echo "Initializing database schema..."
docker compose -f docker/docker-compose.yml exec -T db psql -U crypto -d crypto_one -c "SELECT 1;" 2>/dev/null || {
    echo "Creating database..."
    docker compose -f docker/docker-compose.yml exec -T db psql -U crypto -c "CREATE DATABASE crypto_one;"
}

echo "Creating tables..."
docker compose -f docker/docker-compose.yml exec -T collector python utils/db.py

echo "Database initialization complete!" 