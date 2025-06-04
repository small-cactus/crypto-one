CREATE TABLE IF NOT EXISTS wallet_queue (wallet_pk TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS token_queue (mint TEXT PRIMARY KEY);

-- Indexes for raw_swaps optimization
CREATE INDEX IF NOT EXISTS idx_swaps_side_time
    ON raw_swaps (side, block_time);

CREATE INDEX IF NOT EXISTS idx_swaps_token_side_time
    ON raw_swaps (token_mint, side, block_time);

-- Add unique constraint for matched_trades
ALTER TABLE IF EXISTS matched_trades
    ADD CONSTRAINT unique_buy_sell_sig UNIQUE (buy_sig, sell_sig);

SELECT 'wallet rows' as type, count(*) FROM wallet_queue UNION ALL SELECT 'token rows', count(*) FROM token_queue;
