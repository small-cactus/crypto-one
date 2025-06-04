-- 1. Add new columns to raw_swaps for price worker v2
ALTER TABLE raw_swaps
  ADD COLUMN IF NOT EXISTS price_out_usd_at_trade  DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS price_out_usd_tplus24h  DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS roi_24h                 DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS label_3cls             SMALLINT;  -- -1,0,+1 (NULL = neutral)

-- 2. Create index for efficient querying of unlabeled swaps
CREATE INDEX IF NOT EXISTS idx_swaps_price_null
  ON raw_swaps (mint_out)
  WHERE price_out_usd_at_trade IS NULL;

-- 3. Create token context table for caching token metrics
CREATE TABLE IF NOT EXISTS token_context (
  mint               TEXT PRIMARY KEY,
  liquidity_24h      DOUBLE PRECISION,
  volume_24h         DOUBLE PRECISION,
  fdv                DOUBLE PRECISION,
  first_seen_slot    BIGINT,
  fetched_at         TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Add index on fetched_at to efficiently find stale token context
CREATE INDEX IF NOT EXISTS idx_token_context_fetched_at
  ON token_context (fetched_at); 