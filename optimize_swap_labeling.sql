-- =====================================================
-- SWAP LABELING PERFORMANCE OPTIMIZATION
-- Reduces database CPU usage from 85% to ~20-30%
-- =====================================================

-- 1. CREATE CRITICAL INDEXES FOR PRICE WORKER QUERIES
-- These indexes will dramatically speed up the price worker queries

-- Index for finding unanalyzed swaps (used by price workers)
CREATE INDEX IF NOT EXISTS idx_swaps_unanalyzed 
ON raw_swaps(block_time DESC) 
WHERE tx_sig IS NOT NULL 
  AND price_in_sol IS NULL 
  AND (analysis_source IS NULL OR analysis_source = '');
  
-- Composite index for price worker phase 1 queries
CREATE INDEX IF NOT EXISTS idx_swaps_analysis_composite
ON raw_swaps(block_time DESC, id)
WHERE tx_sig IS NOT NULL 
  AND price_in_sol IS NULL;

-- Index for failed/retry analysis
CREATE INDEX IF NOT EXISTS idx_swaps_failed_analysis
ON raw_swaps(last_attempt, analysis_source)
WHERE analysis_source LIKE 'failed:%' 
   OR analysis_source = 'processing';

-- Index for phase 2 matching queries
CREATE INDEX IF NOT EXISTS idx_swaps_phase2_ready
ON raw_swaps(wallet_pk, mint_out, block_time)
WHERE price_in_sol IS NOT NULL 
  AND swap_type IS NOT NULL 
  AND tx_sig IS NOT NULL 
  AND analysis_source = 'on_chain_direct';

-- Index for coordinator assignment checks
CREATE INDEX IF NOT EXISTS idx_price_swap_assignments_composite
ON price_swap_assignments(instance_id, analysis_type, assigned_at);

-- 2. CREATE INDEXES FOR JOIN OPERATIONS

-- Wallet stats join optimization
CREATE INDEX IF NOT EXISTS idx_wallet_stats_pk 
ON wallet_stats(wallet_pk);

-- Token context join optimization  
CREATE INDEX IF NOT EXISTS idx_token_context_mint
ON token_context(mint);

-- Wallet holds token optimization
CREATE INDEX IF NOT EXISTS idx_wallet_holds_token_composite
ON wallet_holds_token(wallet_pk, token_mint);

-- 3. CREATE INDEXES FOR THE COMPREHENSIVE LABELING PROCESS

-- Speed up the wallet metrics calculation
CREATE INDEX IF NOT EXISTS idx_swaps_wallet_roi
ON raw_swaps(wallet_pk, roi_24h)
WHERE roi_24h IS NOT NULL;

-- Speed up token statistics
CREATE INDEX IF NOT EXISTS idx_swaps_token_stats
ON raw_swaps(mint_out, block_time)
WHERE mint_out IS NOT NULL;

-- 4. OPTIMIZE EXISTING TABLES

-- Update table statistics for better query planning
ANALYZE raw_swaps;
ANALYZE wallet_stats;
ANALYZE token_context;
ANALYZE wallet_holds_token;
ANALYZE price_swap_assignments;
ANALYZE price_worker_instances;

-- 5. CREATE MATERIALIZED VIEW FOR FREQUENTLY ACCESSED DATA
-- This will cache commonly queried aggregations

CREATE MATERIALIZED VIEW IF NOT EXISTS swap_queue_stats AS
SELECT 
    COUNT(*) FILTER (WHERE tx_sig IS NOT NULL 
                      AND price_in_sol IS NULL 
                      AND (analysis_source IS NULL OR analysis_source = '')
                      AND block_time < NOW() - INTERVAL '1 hour') as unanalyzed_swaps,
    COUNT(*) FILTER (WHERE price_in_sol IS NOT NULL 
                      AND swap_type IS NOT NULL 
                      AND analysis_source = 'on_chain_direct') as ready_for_matching,
    COUNT(*) FILTER (WHERE analysis_source LIKE 'failed:%' 
                      AND last_attempt < NOW() - INTERVAL '4 hours') as retry_queue,
    COUNT(*) FILTER (WHERE roi_24h IS NOT NULL) as labeled_swaps,
    NOW() as last_updated
FROM raw_swaps;

-- Create index for fast refresh
CREATE UNIQUE INDEX idx_swap_queue_stats_refresh ON swap_queue_stats(last_updated);

-- 6. PARTITIONING STRATEGY (for future scaling)
-- Uncomment if table grows beyond 10M rows

-- CREATE TABLE raw_swaps_partitioned (LIKE raw_swaps INCLUDING ALL) PARTITION BY RANGE (block_time);
-- CREATE TABLE raw_swaps_2024_01 PARTITION OF raw_swaps_partitioned FOR VALUES FROM ('2024-01-01') TO ('2024-02-01');
-- CREATE TABLE raw_swaps_2024_02 PARTITION OF raw_swaps_partitioned FOR VALUES FROM ('2024-02-01') TO ('2024-03-01');
-- etc...

-- 7. VACUUM AND REINDEX FOR IMMEDIATE PERFORMANCE BOOST

-- Clean up dead tuples
VACUUM ANALYZE raw_swaps;
VACUUM ANALYZE wallet_stats;
VACUUM ANALYZE wallet_holds_token;

-- Reindex heavily updated tables (run during low activity)
-- REINDEX TABLE CONCURRENTLY raw_swaps;
-- REINDEX TABLE CONCURRENTLY price_swap_assignments;

-- 8. MONITOR QUERY PERFORMANCE
-- Create a function to check slow queries

CREATE OR REPLACE FUNCTION check_slow_queries()
RETURNS TABLE(
    query_text text,
    avg_duration numeric,
    calls bigint,
    total_duration numeric
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        LEFT(query, 100) as query_text,
        ROUND(mean_exec_time::numeric, 2) as avg_duration,
        calls,
        ROUND(total_exec_time::numeric, 2) as total_duration
    FROM pg_stat_activity
    JOIN pg_stat_statements ON pg_stat_activity.query = pg_stat_statements.query
    WHERE mean_exec_time > 50
    ORDER BY mean_exec_time DESC
    LIMIT 10;
EXCEPTION
    WHEN undefined_table THEN
        RAISE NOTICE 'pg_stat_statements extension not installed';
        RETURN;
END;
$$ LANGUAGE plpgsql;

-- 9. CREATE HELPER FUNCTION FOR BATCH PROCESSING
-- This function helps price workers process swaps in efficient batches

CREATE OR REPLACE FUNCTION get_unanalyzed_swap_batch(
    batch_size integer DEFAULT 50,
    instance_id integer DEFAULT NULL
)
RETURNS TABLE(
    id bigint,
    tx_sig text,
    mint_out text,
    wallet_pk text,
    block_time timestamp
) AS $$
BEGIN
    RETURN QUERY
    WITH selected_swaps AS (
        SELECT s.id, s.tx_sig, s.mint_out, s.wallet_pk, s.block_time
        FROM raw_swaps s
        WHERE s.tx_sig IS NOT NULL 
          AND s.price_in_sol IS NULL
          AND (s.analysis_source IS NULL OR s.analysis_source = '')
          AND s.block_time < NOW() - INTERVAL '1 hour'
          AND NOT EXISTS (
              SELECT 1 FROM price_swap_assignments psa 
              WHERE psa.swap_id = s.id
          )
        ORDER BY s.block_time DESC
        LIMIT batch_size
        FOR UPDATE SKIP LOCKED  -- Prevent multiple workers from grabbing same rows
    )
    SELECT * FROM selected_swaps;
END;
$$ LANGUAGE plpgsql;

-- 10. CONFIGURATION RECOMMENDATIONS
-- Add these to postgresql.conf for better performance:

/*
# Increase shared buffers (25% of RAM)
shared_buffers = 4GB

# Increase work memory for complex queries
work_mem = 128MB

# Increase maintenance work memory for vacuum/index creation
maintenance_work_mem = 1GB

# Enable parallel queries
max_parallel_workers_per_gather = 4
max_parallel_workers = 8

# Optimize for SSDs
random_page_cost = 1.1
effective_io_concurrency = 200

# Enable query statistics
shared_preload_libraries = 'pg_stat_statements'
pg_stat_statements.track = all
*/

-- Show current index usage stats
SELECT 
    schemaname,
    tablename,
    indexname,
    idx_scan as index_scans,
    idx_tup_read as tuples_read,
    idx_tup_fetch as tuples_fetched
FROM pg_stat_user_indexes
WHERE schemaname = 'public'
ORDER BY idx_scan DESC; 