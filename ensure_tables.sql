CREATE TABLE IF NOT EXISTS wallet_queue (wallet_pk TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS token_queue (mint TEXT PRIMARY KEY);
SELECT 'wallet rows' as type, count(*) FROM wallet_queue UNION ALL SELECT 'token rows', count(*) FROM token_queue;
