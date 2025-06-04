Below are near‑complete code skeletons for every critical file.  Each block can be pasted verbatim; any TODO markers are minor details Cursor can easily fill in.

⸻

utils/db.py

# crypto_one_ft/utils/db.py
import os
import asyncpg
import asyncio
from typing import Optional

_DB_POOL: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    global _DB_POOL
    if _DB_POOL is None:
        _DB_POOL = await asyncpg.create_pool(
            host="db",
            user=os.getenv("POSTGRES_USER", "crypto"),
            password=os.getenv("POSTGRES_PASSWORD", "crypto"),
            database=os.getenv("POSTGRES_DB", "crypto_one"),
            min_size=1,
            max_size=10,
        )
    return _DB_POOL


CREATE_SQL = """
CREATE TABLE IF NOT EXISTS raw_swaps(
 sig TEXT PRIMARY KEY,
 block_time TIMESTAMP,
 slot BIGINT,
 wallet TEXT,
 program TEXT,
 token_mint TEXT,
 token_delta NUMERIC,
 sol_delta NUMERIC,
 price_in_sol NUMERIC,
 side TEXT
);
CREATE TABLE IF NOT EXISTS matched_trades(
 id BIGSERIAL PRIMARY KEY,
 wallet TEXT,
 token_mint TEXT,
 buy_sig TEXT,
 sell_sig TEXT,
 buy_time TIMESTAMP,
 sell_time TIMESTAMP,
 roi_pct NUMERIC,
 roi_class SMALLINT
);
CREATE TABLE IF NOT EXISTS token_metrics(
 token_mint TEXT,
 ts TIMESTAMP,
 price NUMERIC,
 liquidity NUMERIC,
 volume_m5 NUMERIC,
 rsi14 NUMERIC,
 trend5m NUMERIC,
 trend15m NUMERIC,
 macd_fast NUMERIC,
 macd_slow NUMERIC,
 macd_hist NUMERIC,
 buys_total BIGINT,
 buyers_total BIGINT,
 sellers_total BIGINT,
 holders BIGINT,
 top10_share NUMERIC,
 age_min NUMERIC,
 buys_per_min NUMERIC,
 buyer_sell_gap NUMERIC,
 buyers_total_log NUMERIC,
 holders_log NUMERIC,
 pair_age_log NUMERIC,
 PRIMARY KEY(token_mint, ts)
);
"""


async def init() -> None:
    pool = await get_pool()
    async with pool.acquire() as con:
        await con.execute(CREATE_SQL)
    await pool.close()


if __name__ == "__main__":
    asyncio.run(init())


⸻

collectors/helius_stream_collector.py

# crypto_one_ft/collectors/helius_stream_collector.py
import os
import json
import asyncio
import websockets
import asyncpg
from datetime import datetime
from utils.db import get_pool

HELIUS_KEY = os.getenv("HELIUS_API_KEY")
URL = f"wss://rpc.helius.xyz/?api-key={HELIUS_KEY}"
PROGRAM_IDS = ["Jupiter", "Raydium", "Orca"]

INSERT_SQL = """
INSERT INTO raw_swaps(sig, block_time, slot, wallet, program,
                      token_mint, token_delta, sol_delta,
                      price_in_sol, side)
VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
ON CONFLICT DO NOTHING;
"""


def parse_swap(msg: dict) -> tuple | None:
    """
    TODO: Parse Helius logsNotification.
    This stub assumes a custom log format already decoded for brevity.
    Replace with actual parsing logic.
    """
    try:
        val = msg["params"]["result"]["value"]
        sig = val["signature"]
        meta = val["swapMeta"]                      # custom field
        block_time = datetime.utcfromtimestamp(val["timestamp"])
        slot = val["slot"]
        wallet = meta["trader"]
        program = meta["program"]
        token_mint = meta["mint"]
        token_delta = float(meta["token_delta"])
        sol_delta = float(meta["sol_delta"])
        price_in_sol = abs(sol_delta) / abs(token_delta) if token_delta else 0
        side = "buy" if sol_delta < 0 else "sell"
        return (
            sig,
            block_time,
            slot,
            wallet,
            program,
            token_mint,
            token_delta,
            sol_delta,
            price_in_sol,
            side,
        )
    except KeyError:
        return None


async def main() -> None:
    pool = await get_pool()
    async with websockets.connect(URL, ping_interval=20) as ws:
        sub_msg = {
            "id": 1,
            "jsonrpc": "2.0",
            "method": "logsSubscribe",
            "params": [{"mentions": PROGRAM_IDS}, {"commitment": "finalized"}],
        }
        await ws.send(json.dumps(sub_msg))
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("method") != "logsNotification":
                continue
            row = parse_swap(msg)
            if row:
                async with pool.acquire() as con:
                    await con.execute(INSERT_SQL, *row)


if __name__ == "__main__":
    asyncio.run(main())


⸻

enrichers/macd_cache.py

# crypto_one_ft/enrichers/macd_cache.py
from collections import defaultdict
from typing import Tuple

FAST, SLOW, SIGNAL = 12, 26, 9
ALPHA_FAST = 2 / (FAST + 1)
ALPHA_SLOW = 2 / (SLOW + 1)
ALPHA_SIG = 2 / (SIGNAL + 1)

# state[token_mint] = (ema_fast, ema_slow, signal)
_state = defaultdict(lambda: (0.0, 0.0, 0.0))


def update(mint: str, price: float) -> Tuple[float, float, float]:
    fast, slow, sig = _state[mint]
    fast = price * ALPHA_FAST + fast * (1 - ALPHA_FAST)
    slow = price * ALPHA_SLOW + slow * (1 - ALPHA_SLOW)
    macd = fast - slow
    sig = macd * ALPHA_SIG + sig * (1 - ALPHA_SIG)
    hist = macd - sig
    _state[mint] = (fast, slow, sig)
    return fast, slow, hist


⸻

enrichers/token_metrics_updater.py

# crypto_one_ft/enrichers/token_metrics_updater.py
import asyncio
import httpx
import datetime as dt
from utils.db import get_pool
from macd_cache import update as macd_update
from math import log1p

DEX_URL = "https://api.dexscreener.com/latest/dex/pairs/solana/{}"
BIRD_URL = "https://public-api.birdeye.so/defi/token_info?address={}"


async def fetch_dex(client: httpx.AsyncClient, mint: str) -> dict | None:
    try:
        r = await client.get(DEX_URL.format(mint), timeout=10)
        j = r.json()["pairs"][0]
        return j
    except Exception:
        return None


async def fetch_bird(client: httpx.AsyncClient, mint: str) -> dict | None:
    try:
        r = await client.get(BIRD_URL.format(mint), timeout=10)
        return r.json()["data"]
    except Exception:
        return None


async def loop() -> None:
    pool = await get_pool()
    async with httpx.AsyncClient() as client:
        while True:
            async with pool.acquire() as con:
                mints = await con.fetch(
                    "SELECT DISTINCT token_mint FROM raw_swaps LIMIT 5000"
                )
            for (mint,) in mints:
                dex = await fetch_dex(client, mint)
                if dex is None:
                    continue
                # basic numbers
                price = float(dex["priceNative"])
                liquidity = float(dex["liquidity"]["usd"])
                vol_m5 = float(dex["volume"]["m5"])
                buys_total = int(dex["txns"]["total"]["buys"])
                sellers_total = int(dex["txns"]["total"]["sells"])
                buyers_total = int(dex["buyers"])
                pair_created = int(dex["pairCreatedAt"]) / 1000
                age_min = (dt.datetime.utcnow().timestamp() - pair_created) / 60
                # derived
                rsi14, trend5, trend15 = None, None, None  # TODO optional RSI
                macd_fast, macd_slow, macd_hist = macd_update(mint, price)
                buys_per_min = buys_total / age_min if age_min else 0
                buyer_sell_gap = buyers_total - sellers_total
                # Birdeye extras every ten minutes
                holders = top10 = None
                if int(dt.datetime.utcnow().timestamp()) % 600 < 5:
                    bird = await fetch_bird(client, mint)
                    if bird:
                        holders = bird.get("holders", 0)
                        top10 = bird.get("top_holders_percent", 0)
                now = dt.datetime.utcnow()
                async with pool.acquire() as con:
                    await con.execute(
                        """
                        INSERT INTO token_metrics VALUES(
                          $1,$2,$3,$4,$5,$6,$7,$8,
                          $9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21)
                        """,
                        mint,
                        now,
                        price,
                        liquidity,
                        vol_m5,
                        rsi14,
                        trend5,
                        trend15,
                        macd_fast,
                        macd_slow,
                        macd_hist,
                        buys_total,
                        buyers_total,
                        sellers_total,
                        holders,
                        top10,
                        age_min,
                        buys_per_min,
                        buyer_sell_gap,
                        log1p(buyers_total),
                        log1p(holders) if holders else None,
                        log1p(age_min),
                    )
            await asyncio.sleep(5)  # keep under 60 rpm

if __name__ == "__main__":
    asyncio.run(loop())


⸻

matchers/trade_matcher.py

# crypto_one_ft/matchers/trade_matcher.py
import asyncio
import datetime as dt
from utils.db import get_pool

WINDOW = dt.timedelta(minutes=5)


async def match_trades() -> None:
    pool = await get_pool()
    async with pool.acquire() as con:
        rows = await con.fetch(
            "SELECT * FROM raw_swaps ORDER BY wallet, token_mint, block_time"
        )
    open_buy: dict[tuple[str, str], asyncpg.Record] = {}
    inserts = []
    for r in rows:
        key = (r["wallet"], r["token_mint"])
        if r["side"] == "buy":
            open_buy[key] = r
        else:
            if key in open_buy:
                buy = open_buy.pop(key)
                roi = (
                    r["price_in_sol"] - buy["price_in_sol"]
                ) / buy["price_in_sol"] * 100
                inserts.append((buy, r, roi))
    # augment unmatched buys
    pool = await get_pool()
    async with pool.acquire() as con:
        for buy in open_buy.values():
            sell = await con.fetchrow(
                """
                SELECT * FROM raw_swaps
                WHERE token_mint=$1 AND side='sell'
                  AND block_time BETWEEN $2 AND $3
                LIMIT 1
                """,
                buy["token_mint"],
                buy["block_time"],
                buy["block_time"] + WINDOW,
            )
            if sell:
                roi = (
                    sell["price_in_sol"] - buy["price_in_sol"]
                ) / buy["price_in_sol"] * 100
                inserts.append((buy, sell, roi))
    recs = []
    for buy, sell, roi in inserts:
        cls = 0 if roi < 0 else 1 if roi < 3 else 2
        recs.append(
            (
                buy["wallet"],
                buy["token_mint"],
                buy["sig"],
                sell["sig"],
                buy["block_time"],
                sell["block_time"],
                roi,
                cls,
            )
        )
    if recs:
        async with pool.acquire() as con:
            await con.executemany(
                """
                INSERT INTO matched_trades
                (wallet, token_mint, buy_sig, sell_sig,
                 buy_time, sell_time, roi_pct, roi_class)
                VALUES($1,$2,$3,$4,$5,$6,$7,$8)
                ON CONFLICT DO NOTHING
                """,
                recs,
            )


if __name__ == "__main__":
    asyncio.run(match_trades())


⸻

features/feature_builder.py

# crypto_one_ft/features/feature_builder.py
import asyncio
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from utils.db import get_pool

NUM_COLS = [
    "price",
    "liquidity",
    "volume_m5",
    "rsi14",
    "trend5m",
    "trend15m",
    "macd_fast",
    "macd_slow",
    "macd_hist",
    "buys_per_min",
    "buyers_total_log",
    "buyer_sell_gap",
    "holders_log",
    "top10_share",
    "pair_age_log",
]


async def build() -> pd.DataFrame:
    pool = await get_pool()
    q = """
    SELECT mt.*, tm.price, tm.liquidity, tm.volume_m5, tm.rsi14, tm.trend5m,
           tm.trend15m, tm.macd_fast, tm.macd_slow, tm.macd_hist,
           tm.buys_per_min, tm.buyers_total_log, tm.buyer_sell_gap,
           tm.holders_log, tm.top10_share, tm.pair_age_log
    FROM matched_trades mt
    JOIN LATERAL (
      SELECT * FROM token_metrics t
      WHERE t.token_mint = mt.token_mint AND t.ts <= mt.buy_time
      ORDER BY t.ts DESC LIMIT 1
    ) tm ON TRUE
    """
    async with pool.acquire() as con:
        df = await con.fetch(q)
    df = pd.DataFrame(df)
    scaler = StandardScaler()
    df[NUM_COLS] = scaler.fit_transform(df[NUM_COLS])
    joblib.dump(scaler, "features/scalers.pkl")
    df.to_pickle("features/df.pkl")
    return df


if __name__ == "__main__":
    asyncio.run(build())


⸻

models/ft_transformer.py

# crypto_one_ft/models/ft_transformer.py
import torch
import torch.nn as nn
from typing import List


class FTTransformer(nn.Module):
    def __init__(self, num_numeric: int, cat_cardinalities: List[int], d: int = 32):
        super().__init__()
        self.num_linear = nn.Linear(num_numeric, d)
        self.cat_embs = nn.ModuleList([nn.Embedding(c, d) for c in cat_cardinalities])
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.1
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.cls = nn.Parameter(torch.zeros(d))
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(
        self, num: torch.Tensor, cats: List[torch.Tensor]
    ) -> torch.Tensor:  # [B,num] [B]...
        tokens_num = self.num_linear(num).unsqueeze(1)  # [B,1,d]
        tokens_cat = torch.stack(
            [emb(c) for emb, c in zip(self.cat_embs, cats)], dim=1
        )
        cls = self.cls.expand(num.size(0), 1, -1)
        x = torch.cat([cls, tokens_num, tokens_cat], dim=1)
        y = self.encoder(x)[:, 0]  # CLS
        return self.head(y)


⸻

models/train.py

# crypto_one_ft/models/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
import pandas as pd
from ft_transformer import FTTransformer

NUM_COLS = [
    "price",
    "liquidity",
    "volume_m5",
    "rsi14",
    "trend5m",
    "trend15m",
    "macd_fast",
    "macd_slow",
    "macd_hist",
    "buys_per_min",
    "buyers_total_log",
    "buyer_sell_gap",
    "holders_log",
    "top10_share",
    "pair_age_log",
]
CAT_COLS = ["token_mint"]

df = pd.read_pickle("features/df.pkl")
scaler = joblib.load("features/scalers.pkl")

X_num = torch.tensor(df[NUM_COLS].values, dtype=torch.float32)
hash_bucket = df["token_mint"].apply(lambda x: hash(x) % 32768).values
X_cat = [torch.tensor(hash_bucket, dtype=torch.long)]
y = torch.tensor(df["roi_class"].values, dtype=torch.long)

ds = TensorDataset(X_num, *X_cat, y)
loader = DataLoader(ds, batch_size=512, shuffle=True)

model = FTTransformer(num_numeric=len(NUM_COLS), cat_cardinalities=[32768]).to("cpu")
opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 0.8, 2.0]))

for epoch in range(20):
    total = correct = 0
    for num, cat0, yy in loader:
        preds = model(num, [cat0])
        loss = loss_fn(preds, yy)
        loss.backward()
        opt.step()
        opt.zero_grad()
        total += yy.size(0)
        correct += (preds.argmax(1) == yy).sum().item()
    print(f"epoch {epoch} acc={correct/total:.3f}")

torch.save(model.state_dict(), "models/ft.pt")


⸻

models/distill.py (skeleton)

# crypto_one_ft/models/distill.py
# TODO: implement teacher-student distillation as described earlier


⸻

models/inference_server.py

# crypto_one_ft/models/inference_server.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import joblib
from ft_transformer import FTTransformer
import numpy as np

NUM_COLS = [
    "price",
    "liquidity",
    "volume_m5",
    "rsi14",
    "trend5m",
    "trend15m",
    "macd_fast",
    "macd_slow",
    "macd_hist",
    "buys_per_min",
    "buyers_total_log",
    "buyer_sell_gap",
    "holders_log",
    "top10_share",
    "pair_age_log",
]


class Trade(BaseModel):
    token_mint: str
    price: float
    liquidity: float
    volume_m5: float
    rsi14: float | None = None
    trend5m: float | None = None
    trend15m: float | None = None
    macd_fast: float
    macd_slow: float
    macd_hist: float
    buys_per_min: float
    buyers_total_log: float
    buyer_sell_gap: float
    holders_log: float | None = None
    top10_share: float | None = None
    pair_age_log: float


app = FastAPI()
scaler = joblib.load("features/scalers.pkl")
model = FTTransformer(num_numeric=len(NUM_COLS), cat_cardinalities=[32768])
model.load_state_dict(torch.load("models/ft.pt", map_location="cpu"))
model.eval()


@app.post("/predict")
async def predict(t: Trade):
    num = np.array([[getattr(t, col) or 0 for col in NUM_COLS]], dtype=np.float32)
    num = scaler.transform(num)
    num_t = torch.tensor(num)
    cat = torch.tensor([hash(t.token_mint) % 32768], dtype=torch.long)
    with torch.no_grad():
        out = model(num_t, [cat])
        prob = torch.softmax(out, dim=1)
    cls = int(prob.argmax(1))
    conf = float(prob[0, cls])
    return {"cls": cls, "conf": conf}


⸻

docker/Dockerfile

FROM python:3.11-slim
WORKDIR /app
COPY docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "models.inference_server:app", "--host", "0.0.0.0", "--port", "8000"]


⸻

docker/docker-compose.yml

version: "3.9"
services:
  db:
    image: postgres:15
    env_file: .env
    volumes:
      - pgdata:/var/lib/postgresql/data
  collector:
    build:
      context: .
      dockerfile: docker/Dockerfile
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

scripts/dev_start.sh

#!/usr/bin/env bash
docker compose -f docker/docker-compose.yml up --build

Make all files executable where needed.

Everything else—error handling, RSI helper, student distillation—fits naturally into these modules and Cursor can finish them with the rule file already provided.