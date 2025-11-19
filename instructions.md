Prompt for Cursor

Rebuild Crypto One in a fresh repo called crypto_one_ft using the dataflow and FT‐Transformer design described below.
Assume you do not know any previous chat context. All essential specs, API payloads, limits and code scaffolds are included here.

⸻

1. Folder layout

crypto_one_ft/
├── collectors/
│   └── helius_stream_collector.py
├── enrichers/
│   ├── token_metrics_updater.py
│   └── macd_cache.py                # helper for EMA rolls
├── matchers/
│   └── trade_matcher.py
├── features/
│   ├── feature_builder.py
│   └── scalers.pkl                  # auto‑generated
├── models/
│   ├── ft_transformer.py
│   ├── train.py
│   ├── distill.py
│   └── inference_server.py
├── utils/
│   └── db.py
├── docker/
│   ├── Dockerfile
│   └── docker‑compose.yml
├── scripts/
│   ├── dev_start.sh
│   ├── collect.sh
│   ├── train.sh
│   └── serve.sh
└── .cursor/
    └── rules/
        └── core.mdc

All new code must live inside this tree.

⸻

2. Environment variables (.env)

POSTGRES_USER=crypto
POSTGRES_PASSWORD=crypto
POSTGRES_DB=crypto_one
HELIUS_API_KEY=your_helius_key

DexScreener and Birdeye are public on the free tier.

NOTE: You cannot see the .env file for security reasons, but using commands you can read it and write it.

⸻

3. Database helper (utils/db.py)
	•	AsyncPG pool.
	•	create_tables defines raw_swaps, matched_trades, token_metrics.
	•	Run python utils/db.py once inside container to init schema.

⸻

4. Real‑time swap collector (collectors/helius_stream_collector.py)
	•	Opens wss://rpc.helius.xyz/?api-key=<HELIUS_API_KEY>.
	•	Subscribes with:

{
  "id": 1,
  "jsonrpc": "2.0",
  "method": "logsSubscribe",
  "params": [
      {"mentions": ["Jupiter", "Raydium", "Orca"]},
      {"commitment": "finalized"}
  ]
}

	•	parse_swap() extracts:

signature, block_time, slot, wallet, program,
token_mint, token_delta, sol_delta,
price_in_sol = abs(sol_delta)/abs(token_delta),
side = "buy" if sol_delta < 0 else "sell"

	•	Inserts into raw_swaps via prepared statement.
	•	Helius pushes up to ~35 swaps s average, peaks 150–200 s.

⸻

5. Token metrics poller (enrichers/token_metrics_updater.py)

API 1 – DexScreener
	•	GET https://api.dexscreener.com/latest/dex/pairs/solana/<token_mint>
	•	Free limit 60 requests per minute.  ￼
	•	Fields used:

priceNative
liquidity.usd
volume.m5
txns.total.buys
txns.total.sells
buyers
sellers
pairCreatedAt    (ms epoch)

API 2 – Birdeye
	•	GET https://public-api.birdeye.so/defi/token_info?address=<mint>
	•	Free limit 5 rps, 75 rpm.  ￼
	•	Fields:

holders
top_holders_percent

Polling cadence
	•	Maintain an async queue of distinct mints seen in raw_swaps.
	•	Each mint polled every five min on DexScreener and every ten min on Birdeye.
	•	300 tracked tokens → 60 req min exactly at DexScreener cap, 30 req min Birdeye (2× slack).

Derived metrics per poll

age_min          = (now - pairCreatedAt)/60_000
buys_per_min     = buys_total / age_min
buyers_total_log = log1p(buyers)
buyer_sell_gap   = buyers - sellers
holders_log      = log1p(holders)
top10_share      = top_holders_percent
pair_age_log     = log1p(age_min)

	•	MACD trio computed in macd_cache.py with rolling EMAs cached in Redis or an in‑memory dict.

Insert one row into token_metrics with all raw and derived fields.

⸻

6. Trade matcher (matchers/trade_matcher.py)
	•	Runs every minute.
	•	Orders raw_swaps by wallet+mint+time, matches FIFO buy–sell pairs.
	•	If no sell within same wallet, augment using nearest sell inside 5 min for same token.
	•	Calculates ROI, assigns class:

roi_class = 0 if roi<0
            1 if 0<=roi<3
            2 if roi>=3

	•	Writes to matched_trades.

⸻

7. Feature builder (features/feature_builder.py)

Numeric list (15):

price, liquidity, volume_m5,
rsi14, trend5m, trend15m,
macd_fast, macd_slow, macd_hist,
buys_per_min, buyers_total_log, buyer_sell_gap,
holders_log, top10_share, pair_age_log

	•	Joins each matched_trades.buy_time to the most recent token_metrics for that mint at or before buy_time.
	•	StandardScaler on all 15 columns → save scalers.pkl.
	•	Categorical: hash(token_mint) % 32768.

⸻

8. Model code (models/ft_transformer.py)
	•	Linear proj of 15‑vector to 32‑d numeric token.
	•	32 768‑row embedding → 32‑d categorical token.
	•	Prepend CLS.
	•	4‑layer Transformer encoder (d=32, nhead=4, ff=64).
	•	Head: 32 -> 64 -> 3 logits.
	•	Cross‑entropy with class weights [1.0, 0.8, 2.0].
	•	Training in models/train.py, batch 512, 20 epochs.
	•	Distill into 3‑layer MLP in models/distill.py.

⸻

9. Inference server (models/inference_server.py)
	•	FastAPI.
	•	On POST JSON:

{
  token_mint,
  price, liquidity, volume_m5,
  rsi14, trend5m, trend15m,
  macd_fast, macd_slow, macd_hist,
  buys_per_min, buyers_total_log, buyer_sell_gap,
  holders_log, top10_share, pair_age_log
}

	•	Scales numerics with scalers.pkl.
	•	Hashes mint.
	•	Runs FT‑Transformer (or distilled MLP).
	•	Returns {"cls": int, "conf": float}.

Average forward time on M3 Pro: <1 ms.

⸻

10. Docker

docker/Dockerfile

FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "models.inference_server:app", "--host", "0.0.0.0", "--port", "8000"]

docker/requirements.txt

asyncpg
websockets
httpx
fastapi
uvicorn[standard]
torch==2.2.0
pandas
scikit-learn
joblib

docker/docker-compose.yml

version: "3.9"
services:
  db:
    image: postgres:15
    env_file: .env
    volumes:
      - pgdata:/var/lib/postgresql/data
  collector:
    build: .
    command: python collectors/helius_stream_collector.py
    depends_on: [db]
    env_file: .env
  enricher:
    build: .
    command: python enrichers/token_metrics_updater.py
    depends_on: [db]
    env_file: .env
  matcher:
    build: .
    command: bash -c "while true; do python matchers/trade_matcher.py; sleep 60; done"
    depends_on: [db]
    env_file: .env
  trainer:
    build: .
    command: bash -c "sleep 180 && python models/train.py"
    depends_on: [db]
    env_file: .env
  api:
    build: .
    command: python models/inference_server.py
    ports: ["8000:8000"]
    depends_on: [db]
    env_file: .env
volumes:
  pgdata:


⸻

11. Shell helpers (scripts/)

dev_start.sh → docker compose -f docker/docker-compose.yml up --build
collect.sh, train.sh, serve.sh mirror container exec commands.

Give all scripts chmod +x.

⸻


12. API rate and data‑rate recap
	•	Helius: push ~35 swaps s average, peak 150 s. No cost beyond your plan.
	•	DexScreener: 60 req min, free. Our poller hits the cap with 300 tokens every 5 min.
	•	Birdeye token_info: 75 req min on free, we use 30 req min.
	•	Net data captured: ~0.4–0.6 M swaps per day for 300 tokens.
	•	Labelled pairs after matcher filter: ≈200 k/day (many swaps never form a matched ROI).
	•	Training target: 400 k rows weekly gives stable convergence.

⸻

Cursor, create the missing functions (EMA in macd_cache, parse_swap, RSI/trend calculators), flesh out error handling, and ensure the docker stack starts cleanly all using the provided code.md file.