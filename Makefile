# Makefile for the Crypto Pipeline project
# Ensure DB_URL is set in your environment or .env file
# e.g., export $(cat .env | xargs)

# Default target when `make` is run
default: dev

# --- Environment Setup ---
# Note: Activating venv and exporting .env variables are typically done MANUALLY by the user in their shell.
# Makefile targets usually assume the environment (venv, env vars) is already set up.
# However, we can provide a helper, but it won't persist env for subsequent make targets in the same `make` call.
setup_env:
	@echo "Setting up environment (manual steps recommended)..."
	@echo "1. Create virtual environment if not exists: python3 -m venv venv"
	@echo "2. Activate virtual environment: source venv/bin/activate"
	@echo "3. Install dependencies: pip install -r requirements.txt"
	@echo "4. Ensure .env file exists and DB_URL, HELIUS_API_KEY are set."
	@echo "5. Export .env variables: export $$(grep -v '^#' .env | xargs)"
	@echo "----------------------------------------------------"

# Target to export environment variables automatically
export_env:
	@export $$(shell cat crypto_pipeline/.env | xargs) && echo "Environment exported"

# --- Main Development Workflow Target ---
dev: export_env migrate seed workers train serve
	@echo "Development environment started. Migrated, seeded, workers running, model trained, service serving."

# --- Database Operations ---
migrate:
	@echo "Applying database schema from collector/sql/schema.sql..."
	@if [ -z "$$DB_URL" ]; then \
		echo "Error: DB_URL is not set. Please set it in your .env file and export it."; \
		exit 1; \
	fi
	psql $$DB_URL -f crypto_pipeline/collector/sql/schema.sql
	@echo "Database schema applied."

seed:
	@echo "Seeding wallet_queue from collector/sql/seed_wallets.sql..."
	@if [ -z "$$DB_URL" ]; then \
		echo "Error: DB_URL is not set. Please set it in your .env file and export it."; \
		exit 1; \
	fi
	psql $$DB_URL -f crypto_pipeline/collector/sql/seed_wallets.sql
	@echo "Database seeded with initial wallets."

# --- Worker Processes (Run in Background) ---
# These are started in the background. To stop them, you'll need to find their PIDs and kill them.
# Example: pkill -f collector.crawl_worker or pkill -f collector.price_worker
workers:
	@echo "Starting crawler and price workers in the background..."
	@echo "Output will be logged by the scripts themselves."
	@echo "To stop workers, find their PIDs (e.g., pgrep -f crawl_worker) and use kill."
	python -m crypto_pipeline.collector.crawl_worker & \
	python -m crypto_pipeline.collector.price_worker &
	@echo "Workers started. Check logs for activity."

stop_workers: # Added a helper to stop workers
	@echo "Attempting to stop worker processes..."
	@pkill -f crypto_pipeline.collector.crawl_worker && echo "Stopped crawl_worker." || echo "crawl_worker not found or already stopped."
	@pkill -f crypto_pipeline.collector.price_worker && echo "Stopped price_worker." || echo "price_worker not found or already stopped."
	@echo "Finished attempting to stop workers."

# --- Model Training Workflow ---
train:
	@echo "Building features..."
	python -m crypto_pipeline.features.build_features
	@echo "Features built. Starting model training..."
	python -m crypto_pipeline.model.train
	@echo "Model training completed."

# --- Inference Service ---
serve:
	@echo "Starting FastAPI inference service on port 8000 (uvicorn)..."
	@echo "Access at http://localhost:8000. Press CTRL+C to stop."
	uvicorn crypto_pipeline.model.infer_service:app --host 0.0.0.0 --port 8000 --reload

# --- Docker Helper (as per checklist) ---
docker_postgres_run:
	@echo "Starting PostgreSQL 16 in Docker on port 5432..."
	@echo "DB Name: postgres (default), User: postgres, Pass: postgres"
	docker run --name crypto-postgres -d -p 5432:5432 -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres postgres:16
	docker_postgres_logs:
	@echo "Tailing logs for docker container crypto-postgres..."
	docker logs -f crypto-postgres

docker_postgres_stop:
	@echo "Stopping and removing PostgreSQL Docker container crypto-postgres..."
	docker stop crypto-postgres && docker rm crypto-postgres

# --- Cleanup (Optional) ---
clean_pycache:
	@echo "Cleaning up __pycache__ directories and .pyc files..."
	find . | grep -E "(__pycache__)|(\\.pyc$)" | xargs rm -rf
	@echo "Cleanup complete."

# --- ML Pipeline Operations ---
# Test ML pipeline components
test_ml:
	@echo "Running ML pipeline tests..."
	python3 test_ml_pipeline.py
	@echo "ML pipeline tests complete."

# Build features from database for ML pipeline
ml_features:
	@echo "Building ML features from database..."
	@echo "This requires DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD to be set."
	python3 scripts/feature_builder.py
	@echo "Feature building complete. Output saved to data/features.csv"

# Train the ML model
ml_train:
	@echo "Training ML model..."
	@echo "This requires features to be built first (run 'make ml_features')"
	python3 scripts/train_model.py
	@echo "Model training complete. Best model saved to models/best_model.pth"

# Run inference on new trades
ml_predict:
	@echo "Running inference on new trades..."
	@echo "This requires a trained model (run 'make ml_train' first)"
	python3 scripts/inference.py
	@echo "Inference complete. Predictions saved to predictions/"

# Complete ML pipeline (features -> train -> predict)
ml_pipeline: ml_features ml_train ml_predict
	@echo "Complete ML pipeline executed successfully!"

# Train on sample data (for testing without database)
ml_train_sample:
	@echo "Training on sample data..."
	@echo "First, creating sample data..."
	@python3 test_ml_pipeline.py > /dev/null 2>&1 || true
	@echo "Updating config to use sample data..."
	@cp config.yaml config.yaml.bak
	@python3 update_config_for_sample.py
	@echo "Training model on sample data..."
	python3 scripts/train_model.py
	@echo "Restoring original config..."
	@mv config.yaml.bak config.yaml
	@echo "Sample training complete!"

# View training history
ml_history:
	@if [ -f "models/training_history.json" ]; then \
		echo "Training History:"; \
		python3 -c "import json; h=json.load(open('models/training_history.json')); \
		print(f'Best epoch: {h[\"best_epoch\"]} with metric: {h[\"best_metric\"]:.4f}'); \
		print(f'Total epochs: {h[\"total_epochs\"]}')"; \
	else \
		echo "No training history found. Run 'make ml_train' first."; \
	fi

# Clean ML pipeline artifacts
ml_clean:
	@echo "Cleaning ML pipeline artifacts..."
	@rm -rf data/features.csv data/sample_features.csv
	@rm -rf models/*.pth models/*.pkl models/*.json
	@rm -rf predictions/*.csv predictions/*.json
	@echo "ML pipeline artifacts cleaned."

.PHONY: default dev setup_env export_env migrate seed workers stop_workers train serve docker_postgres_run docker_postgres_stop docker_postgres_logs clean_pycache test_ml ml_features ml_train ml_predict ml_pipeline ml_train_sample ml_history ml_clean 