#!/bin/bash
set -e

# Wait for PostgreSQL to be ready
echo "Waiting for PostgreSQL..."
while ! pg_isready -h ${POSTGRES_HOST:-db} -p ${POSTGRES_PORT:-5432} -U ${POSTGRES_USER:-crypto}; do
  sleep 1
done
echo "PostgreSQL is ready!"

# Initialize database if this is the first run
echo "Initializing database..."
python scripts/init_database.py || echo "Database initialization had warnings (this is normal)"

# Execute the command passed to the container
echo "Starting service: $@"
exec "$@" 