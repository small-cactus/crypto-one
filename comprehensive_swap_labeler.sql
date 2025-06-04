-- Comprehensive Swap Labeling System
-- Labels ALL 871,935 swaps with available data for ML training

-- 1. Create wallet statistics table
DROP TABLE IF EXISTS wallet_stats CASCADE;
CREATE TABLE wallet_stats AS
WITH wallet_metrics AS (
    SELECT 
        wallet_pk,
        COUNT(*) as total_trades,
        COUNT(DISTINCT mint_out) as unique_tokens,
        COUNT(CASE WHEN roi_24h > 0.03 THEN 1 END) as winning_trades,
        COUNT(CASE WHEN roi_24h < -0.03 THEN 1 END) as losing_trades,
        COUNT(CASE WHEN roi_24h BETWEEN -0.03 AND 0.03 THEN 1 END) as neutral_trades,
        AVG(roi_24h) FILTER (WHERE roi_24h != 0) as avg_roi,
        MIN(block_time) as first_trade,
        MAX(block_time) as last_trade,
        AVG(price_out_usd_at_trade) FILTER (WHERE price_out_usd_at_trade IS NOT NULL) as avg_trade_size
    FROM raw_swaps
    GROUP BY wallet_pk
)
SELECT 
    *,
    CASE 
        WHEN total_trades >= 100 THEN 'high_frequency'
        WHEN total_trades >= 20 THEN 'active'
        WHEN total_trades >= 5 THEN 'regular'
        ELSE 'casual'
    END as trader_type,
    CASE 
        WHEN winning_trades + losing_trades > 0 
        THEN winning_trades::float / (winning_trades + losing_trades)
        ELSE NULL
    END as win_rate,
    EXTRACT(EPOCH FROM (last_trade - first_trade)) / 86400 as trading_days,
    total_trades::float / GREATEST(EXTRACT(EPOCH FROM (last_trade - first_trade)) / 86400, 1) as trades_per_day
FROM wallet_metrics;

CREATE INDEX idx_wallet_stats_pk ON wallet_stats(wallet_pk);

-- 2. Add comprehensive columns to raw_swaps if not exists
ALTER TABLE raw_swaps
    -- ROI and pricing
    ADD COLUMN IF NOT EXISTS roi_label VARCHAR(20),
    ADD COLUMN IF NOT EXISTS roi_confidence FLOAT DEFAULT 0,
    
    -- Wallet features
    ADD COLUMN IF NOT EXISTS wallet_total_trades INT,
    ADD COLUMN IF NOT EXISTS wallet_win_rate FLOAT,
    ADD COLUMN IF NOT EXISTS wallet_trader_type VARCHAR(20),
    ADD COLUMN IF NOT EXISTS wallet_unique_tokens INT,
    ADD COLUMN IF NOT EXISTS wallet_trades_per_day FLOAT,
    
    -- Token features (from token_context)
    ADD COLUMN IF NOT EXISTS token_liquidity_usd DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS token_volume_24h_usd DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS token_fdv_usd DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS token_age_days FLOAT,
    
    -- Time features
    ADD COLUMN IF NOT EXISTS hour_of_day INT,
    ADD COLUMN IF NOT EXISTS day_of_week INT,
    ADD COLUMN IF NOT EXISTS is_weekend BOOLEAN,
    
    -- Trade features
    ADD COLUMN IF NOT EXISTS trade_size_usd DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS trade_size_category VARCHAR(20);

-- 3. Update ROI labels based on data quality
UPDATE raw_swaps
SET 
    roi_label = CASE
        -- Real ROI from historical data
        WHEN roi_24h != 0 AND roi_24h IS NOT NULL THEN 
            CASE 
                WHEN roi_24h > 0.10 THEN 'strong_gain'
                WHEN roi_24h > 0.03 THEN 'gain'
                WHEN roi_24h > 0 THEN 'small_gain'
                WHEN roi_24h > -0.03 THEN 'small_loss'
                WHEN roi_24h > -0.10 THEN 'loss'
                ELSE 'strong_loss'
            END
        -- Recent trades - mark for future calculation
        WHEN block_time > NOW() - INTERVAL '24 hours' THEN 'pending_24h'
        -- Old trades with price - use as proxy
        WHEN price_out_usd_at_trade IS NOT NULL THEN 'estimated'
        ELSE 'no_price_data'
    END,
    roi_confidence = CASE
        WHEN roi_24h != 0 AND roi_24h IS NOT NULL THEN 1.0  -- Real historical data
        WHEN block_time > NOW() - INTERVAL '7 days' AND price_out_usd_at_trade IS NOT NULL THEN 0.7
        WHEN price_out_usd_at_trade IS NOT NULL THEN 0.5
        ELSE 0.0
    END;

-- 4. Update wallet features for ALL swaps
UPDATE raw_swaps s
SET 
    wallet_total_trades = w.total_trades,
    wallet_win_rate = w.win_rate,
    wallet_trader_type = w.trader_type,
    wallet_unique_tokens = w.unique_tokens,
    wallet_trades_per_day = w.trades_per_day
FROM wallet_stats w
WHERE s.wallet_pk = w.wallet_pk;

-- 5. Update token features from token_context
UPDATE raw_swaps s
SET 
    token_liquidity_usd = tc.liquidity_24h,
    token_volume_24h_usd = tc.volume_24h,
    token_fdv_usd = tc.fdv,
    token_age_days = EXTRACT(EPOCH FROM (s.block_time - to_timestamp(tc.first_seen_slot))) / 86400
FROM token_context tc
WHERE s.mint_out = tc.mint;

-- 6. Update time-based features
UPDATE raw_swaps
SET 
    hour_of_day = EXTRACT(HOUR FROM block_time),
    day_of_week = EXTRACT(DOW FROM block_time),
    is_weekend = EXTRACT(DOW FROM block_time) IN (0, 6);

-- 7. Calculate trade size categories
UPDATE raw_swaps
SET 
    trade_size_usd = price_out_usd_at_trade * qty_out,
    trade_size_category = CASE
        WHEN price_out_usd_at_trade * qty_out >= 10000 THEN 'whale'
        WHEN price_out_usd_at_trade * qty_out >= 1000 THEN 'large'
        WHEN price_out_usd_at_trade * qty_out >= 100 THEN 'medium'
        WHEN price_out_usd_at_trade * qty_out >= 10 THEN 'small'
        ELSE 'micro'
    END
WHERE price_out_usd_at_trade IS NOT NULL;

-- 8. Create ML-ready view with all features
CREATE OR REPLACE VIEW ml_training_data AS
SELECT 
    -- Identifiers
    s.id,
    s.wallet_pk,
    s.mint_out,
    s.block_time,
    
    -- Target variables
    s.roi_24h,
    s.label_3cls,
    s.roi_label,
    s.roi_confidence,
    
    -- Wallet features
    s.wallet_total_trades,
    s.wallet_win_rate,
    s.wallet_trader_type,
    s.wallet_unique_tokens,
    s.wallet_trades_per_day,
    
    -- Token features
    s.token_liquidity_usd,
    s.token_volume_24h_usd,
    s.token_fdv_usd,
    s.token_age_days,
    
    -- Time features
    s.hour_of_day,
    s.day_of_week,
    s.is_weekend,
    
    -- Trade features
    s.qty_in,
    s.qty_out,
    s.trade_size_usd,
    s.trade_size_category,
    
    -- Price data
    s.price_out_usd_at_trade,
    s.price_out_usd_tplus24h
    
FROM raw_swaps s
WHERE s.roi_confidence > 0;  -- Only include swaps with some price data

-- 9. Summary statistics
SELECT 
    'Total Swaps' as metric,
    COUNT(*) as value
FROM raw_swaps
UNION ALL
SELECT 
    'Swaps with ROI Labels',
    COUNT(*)
FROM raw_swaps
WHERE roi_label NOT IN ('no_price_data', 'pending_24h')
UNION ALL
SELECT 
    'Swaps with Wallet Stats',
    COUNT(*)
FROM raw_swaps
WHERE wallet_total_trades IS NOT NULL
UNION ALL
SELECT 
    'Swaps with Token Context',
    COUNT(*)
FROM raw_swaps
WHERE token_liquidity_usd IS NOT NULL
UNION ALL
SELECT 
    'ML-Ready Swaps',
    COUNT(*)
FROM ml_training_data; 