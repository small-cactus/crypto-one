create table wallets (
  wallet_pk text primary key,
  score real default 0
);

create table tokens (
  mint text primary key,
  symbol text
);

create table raw_swaps (
  id bigserial primary key,
  block_time timestamptz,
  wallet_pk text references wallets,
  mint_in text references tokens,
  mint_out text references tokens,
  qty_in numeric,
  qty_out numeric,
  price_in_usd numeric,
  price_out_usd numeric,
  roi_24h numeric,
  label smallint,          -- 1=pos, 0=neg
  processed boolean default false,
  tx_sig text unique
);

create index on raw_swaps (wallet_pk);
create index on raw_swaps (label);
create index on raw_swaps (tx_sig);

-- Added wallet_queue table as it is used by crawl_worker.py and seed_wallets.sql
CREATE TABLE IF NOT EXISTS wallet_queue (
  wallet_pk TEXT PRIMARY KEY,
  -- Optional: could add priority for ordering or timestamps for queue management
  -- priority INTEGER DEFAULT 0,
  -- added_at TIMESTAMPTZ DEFAULT NOW()
); 