-- Create fast metrics table for price-driven indicators
CREATE TABLE IF NOT EXISTS token_metrics_fast (
    token_mint VARCHAR(64) NOT NULL,
    ts TIMESTAMP NOT NULL,
    price DOUBLE PRECISION,
    volume_m5 DOUBLE PRECISION,
    trend5m DOUBLE PRECISION,
    trend15m DOUBLE PRECISION,
    rsi14 DOUBLE PRECISION,
    macd_fast DOUBLE PRECISION,
    macd_slow DOUBLE PRECISION,
    macd_hist DOUBLE PRECISION,
    buys_per_min DOUBLE PRECISION,
    buyer_sell_gap INTEGER,
    PRIMARY KEY (token_mint, ts)
);

-- Create index for efficient lookups
CREATE INDEX IF NOT EXISTS idx_token_metrics_fast_lookup 
ON token_metrics_fast(token_mint, ts DESC);

-- Create slow metrics table for fundamentals
CREATE TABLE IF NOT EXISTS token_metrics_slow (
    token_mint VARCHAR(64) NOT NULL,
    ts TIMESTAMP NOT NULL,
    liquidity DOUBLE PRECISION,
    buyers_total INTEGER,
    sellers_total INTEGER,
    holders INTEGER,
    top10_share DOUBLE PRECISION,
    pair_age_min DOUBLE PRECISION,
    buyers_total_log DOUBLE PRECISION,
    sellers_total_log DOUBLE PRECISION,
    holders_log DOUBLE PRECISION,
    pair_age_log DOUBLE PRECISION,
    PRIMARY KEY (token_mint, ts)
);

-- Create index for efficient lookups
CREATE INDEX IF NOT EXISTS idx_token_metrics_slow_lookup 
ON token_metrics_slow(token_mint, ts DESC);

-- Sanity check query to detect any future data leakage
-- This should return 0 rows when run after data collection
SELECT COUNT(*) as leakage_count
FROM matched_trades mt
JOIN token_metrics_fast f ON f.token_mint = mt.token_mint
WHERE f.ts > mt.buy_time; 