# Crypto One FT

A machine learning project for cryptocurrency trading confidence prediction using real-time data from Helius API.

## Quick Start

### 1. Data Collection

Start all data collection services (PostgreSQL, collectors, enrichers, matchers):

```bash
cd crypto_one_ft
./start_data_collection.sh
```

This will:
- Stop any existing services
- Build and start all Docker containers
- Launch the activity monitor automatically

### 2. Model Training

Build features and train models with an interactive menu:

```bash
cd crypto_one_ft
./start_training.sh
```

This will:
- Check dependencies
- Build features from the database
- Show an interactive menu to select training configuration
- Run the selected training script

### 3. Inference

Run the inference server:

```bash
cd crypto_one_ft/inference_deployment
./start.sh
```

## Services

### Data Collection Services
- **PostgreSQL**: Database for storing all data
- **Collector**: Helius stream collector for real-time swap data
- **DexScreener**: Real-time price fetcher
- **Fast Metrics**: Fast token metrics updater
- **Trade Matcher**: Matches buy/sell pairs for ROI calculation
- **Monitor**: Real-time activity monitor

### Docker Commands

Check service status:
```bash
docker-compose ps
```

View logs:
```bash
docker-compose logs -f [service_name]
```

Stop all services:
```bash
docker-compose down
```

## Project Structure

```
crypto_one_ft/
├── collectors/          # Data collection scripts
├── enrichers/          # Data enrichment scripts
├── matchers/           # Trade matching logic
├── models/             # ML models and training scripts
├── features/           # Feature engineering
├── inference_deployment/ # Inference server deployment
├── utils/              # Utility functions
├── docker-compose.yml  # Main Docker configuration
├── start_data_collection.sh  # Unified data collection starter
└── start_training.sh   # Unified training starter
```

## Requirements

- Docker & Docker Compose
- Python 3.8+
- PostgreSQL (via Docker)
- Helius API key (in .env file)

## Overview

This system:
- Streams real-time swap data from Solana DEXs via Helius WebSocket API
- Enriches swaps with token metrics from DexScreener and Birdeye APIs
- Matches buy/sell pairs to calculate ROI outcomes
- Trains an FT-Transformer model to predict trade outcomes (loss/neutral/profit)
- Serves predictions via FastAPI for real-time trading decisions

## Architecture

```
WebSocket Stream (Helius) → Raw Swaps → Token Metrics → Matched Trades → Features → Model → API
```

### Components

1. **Collector** (`collectors/helius_stream_collector.py`)
   - Subscribes to Helius WebSocket for Jupiter, Raydium, and Orca swaps
   - Parses swap data and stores in PostgreSQL

2. **Enricher** (`enrichers/token_metrics_updater.py`)
   - Polls DexScreener (60 req/min) and Birdeye (75 req/min) APIs
   - Calculates technical indicators (RSI, MACD, trends)
   - Updates token metrics every 5 minutes

3. **Matcher** (`matchers/trade_matcher.py`)
   - Pairs buy/sell transactions to calculate ROI
   - Classifies outcomes: loss (<0%), neutral (0-3%), profit (>3%)

4. **Feature Builder** (`features/feature_builder.py`)
   - Joins trades with metrics at buy time
   - Scales features and saves scaler
   - Outputs 15 numeric features + 1 categorical (token hash)

5. **Model** (`models/`)
   - FT-Transformer: 4-layer transformer with attention
   - Student MLP: Distilled 3-layer network for fast inference
   - Training with class-weighted cross-entropy

6. **API** (`models/inference_server.py`)
   - FastAPI server for real-time predictions
   - <1ms inference time on M3 Pro

## Setup

### Prerequisites
- Docker and Docker Compose
- Helius API key
- PostgreSQL (via Docker)

### Environment Variables
Create `.env` file:
```bash
POSTGRES_USER=crypto
POSTGRES_PASSWORD=crypto
POSTGRES_DB=crypto_one
HELIUS_API_KEY=your_helius_key_here
```

## API Usage

### Prediction Endpoint

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "token_mint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
    "price": 0.00123,
    "liquidity": 50000,
    "volume_m5": 10000,
    "macd_fast": 0.0012,
    "macd_slow": 0.0011,
    "macd_hist": 0.0001,
    "buys_per_min": 5.2,
    "buyers_total_log": 3.4,
    "buyer_sell_gap": 15,
    "pair_age_log": 4.5
  }'
```

Response:
```json
{
  "cls": 1,
  "conf": 0.72,
  "class_name": "neutral",
  "probabilities": {
    "loss": 0.18,
    "neutral": 0.72,
    "profit": 0.10
  }
}
```

## Data Flow

1. **Collection**: ~35 swaps/sec average, peaks at 150-200/sec
2. **Enrichment**: 300 tokens polled every 5 min (DexScreener), every 10 min (Birdeye)
3. **Matching**: ~200k labeled trades/day
4. **Training**: Runs after 180s startup delay, needs ~400k samples for convergence

## Model Performance

- **FT-Transformer**: ~85% accuracy, 500k parameters
- **Student MLP**: ~82% accuracy, 50k parameters (10x compression)
- **Inference**: <1ms on CPU

## Rate Limits

- **Helius**: No explicit limit (based on plan)
- **DexScreener**: 60 requests/minute (free tier)
- **Birdeye**: 75 requests/minute (free tier)

## Development

### Manual Commands

```bash
# Run collector only
./scripts/collect.sh

# Train model
./scripts/train.sh

# Start API server
./scripts/serve.sh
```

### Adding Features

1. Add column to `token_metrics` table in `utils/db.py`
2. Calculate feature in `enrichers/token_metrics_updater.py`
3. Add to `NUM_COLS` in feature builder and model files
4. Retrain model

## Monitoring

- Logs: `docker compose logs -f [service_name]`
- Database: Connect to `localhost:5432` with credentials from `.env`
- API docs: http://localhost:8000/docs

## Troubleshooting

### No swaps collected
- Check Helius API key is valid
- Verify WebSocket connection in collector logs

### No metrics updated
- Check rate limits aren't exceeded
- Verify tokens exist in DexScreener

### Model not training
- Ensure enough data collected (check `matched_trades` table)
- Verify feature builder ran successfully

## License

MIT 