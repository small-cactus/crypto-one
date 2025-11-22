FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    postgresql-client \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire crypto_one_ft directory
COPY . .

# Create logs directory
RUN mkdir -p logs

# Make entrypoint script executable
RUN chmod +x scripts/docker_entrypoint.sh

# Set Python path
ENV PYTHONPATH=/app

# Use the entrypoint script
ENTRYPOINT ["/app/scripts/docker_entrypoint.sh"]

# The command will be specified in docker-compose.yml 