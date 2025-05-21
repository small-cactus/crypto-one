insert into wallet_queue(wallet_pk) values
-- Smart wallets with documented multi‑million PnL
('7uGJYhLqd5Y5SdcsoLGQzkHmdLmr9tBq3wt9Q1PjzGzE'), -- random active wallet
-- ('6kbwsSY4hL6WVadLRLnWV2irkMN2AvFZVAS8McKJmAtJ'), -- 52 % win rate, +$1.3 M
-- ('BKVaB3eNrGUVRCj3M4LiodKypBTzrpatoo7VBhmdv3eY'), -- AI coins expert, 68 % win rate
-- ('3xqUaVuAWsppb8yaSPJ2hvdvfjteMq2EbdCc3CLguaTE'), -- new token sniper, +$3.3 M
-- ('9UWZFoiCHeYRLmzmDJhdMrP7wgrTw7DMSpPiT2eHgJHe'), -- gaming wallet, +$4.3 M
-- ('5CcLBq4j7iQbhfocd63VafV2XBpEcWeF8383Ux6Lbxbt'), -- 99 % win scalp bot
-- -- Rich‑list traders (occasionally trade but huge liquidity)
-- ('MJKqp326RZCHnAAbew9MDdui3iCKWco7fsK9sVuZTX2'), -- top holder #1
-- ('52C9T2T7JRojtxumYnYZhyUmrN7kqzvCLc4Ksvjk7TxD'), -- top holder #2
-- ('8BseXT9EtoEhBTKFFYkwTnjKSUZwhtmdKY2Jrj8j45Rt'), -- top holder #3
-- ('9QgXqrgdbVU8KcpfskqJpAXKzbaYQJecgMAruSWoXDkM'), -- top holder #5
-- ('53nHsQXkzZUp5MF1BK6Qoa48ud3aXfDFJBbe1oECPucC'); -- top holder #8

-- Note: The table 'wallet_queue' is assumed to exist based on this seed file and crawl_worker.py.
-- If it's not part of the main schema.sql, it needs to be created. e.g.:
-- CREATE TABLE IF NOT EXISTS wallet_queue (
--   wallet_pk TEXT PRIMARY KEY,
--   -- Optional: priority INTEGER DEFAULT 0,
--   -- Optional: added_at TIMESTAMPTZ DEFAULT NOW()
-- ); 