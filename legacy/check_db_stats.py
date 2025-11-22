import asyncpg
import asyncio
import os

async def check_db_stats():
    """Check database statistics to identify performance bottlenecks"""
    db_url = os.getenv('DB_URL')
    if not db_url:
        print('DB_URL not set')
        return
    
    conn = await asyncpg.connect(db_url)
    
    # Check table sizes
    print('=== TABLE SIZES ===')
    sizes = await conn.fetch('''
        SELECT 
            relname as table_name,
            pg_size_pretty(pg_total_relation_size(oid)) AS size,
            reltuples::bigint as row_count
        FROM pg_class
        WHERE relkind = 'r'
        AND relnamespace = (SELECT oid FROM pg_namespace WHERE nspname = 'public')
        ORDER BY pg_total_relation_size(oid) DESC
        LIMIT 10
    ''')
    for row in sizes:
        print(f'{row["table_name"]}: {row["size"]} ({row["row_count"]:,} rows)')
    
    print('\n=== ACTIVE QUERIES ===')
    queries = await conn.fetch('''
        SELECT 
            pid,
            age(clock_timestamp(), query_start) AS duration,
            state,
            query
        FROM pg_stat_activity
        WHERE state != 'idle' 
        AND query NOT LIKE '%pg_stat_activity%'
        ORDER BY duration DESC NULLS LAST
        LIMIT 5
    ''')
    for row in queries:
        if row["duration"] is not None:
            print(f'PID: {row["pid"]}, Duration: {row["duration"]}, State: {row["state"]}')
            print(f'Query: {row["query"][:200]}...\n')
    
    print('=== MISSING INDEXES ON LARGE TABLES ===')
    # Check for tables without indexes (except primary keys)
    missing_indexes = await conn.fetch('''
        WITH table_sizes AS (
            SELECT 
                c.relname as table_name,
                pg_total_relation_size(c.oid) as size_bytes,
                c.reltuples as row_count
            FROM pg_class c
            WHERE c.relkind = 'r'
            AND c.relnamespace = (SELECT oid FROM pg_namespace WHERE nspname = 'public')
        ),
        index_counts AS (
            SELECT 
                tablename,
                COUNT(*) FILTER (WHERE indexname NOT LIKE '%pkey%') as non_pk_indexes
            FROM pg_indexes
            WHERE schemaname = 'public'
            GROUP BY tablename
        )
        SELECT 
            ts.table_name,
            pg_size_pretty(ts.size_bytes) as size,
            ts.row_count::bigint as rows,
            COALESCE(ic.non_pk_indexes, 0) as index_count
        FROM table_sizes ts
        LEFT JOIN index_counts ic ON ts.table_name = ic.tablename
        WHERE ts.row_count > 10000  -- Only tables with more than 10k rows
        AND COALESCE(ic.non_pk_indexes, 0) < 2  -- Less than 2 non-PK indexes
        ORDER BY ts.size_bytes DESC
        LIMIT 10
    ''')
    if missing_indexes:
        print('Tables that might need more indexes:')
        for row in missing_indexes:
            print(f'  {row["table_name"]}: {row["size"]} ({row["rows"]:,} rows, {row["index_count"]} indexes)')
    
    print('\n=== EXPENSIVE QUERIES (FROM LOGS) ===')
    # Check for queries that might be causing high CPU
    expensive_queries = await conn.fetch('''
        SELECT 
            query,
            calls,
            total_exec_time as total_time_ms,
            mean_exec_time as mean_time_ms,
            stddev_exec_time as stddev_time_ms,
            rows
        FROM pg_stat_statements
        WHERE mean_exec_time > 50  -- queries taking more than 50ms on average
        AND query NOT LIKE '%pg_%'  -- exclude system queries
        ORDER BY mean_exec_time DESC
        LIMIT 10
    ''')
    if expensive_queries:
        print('Queries with high execution time:')
        for row in expensive_queries:
            print(f'Avg time: {row["mean_time_ms"]:.2f}ms, Calls: {row["calls"]}, Rows: {row["rows"]}')
            print(f'Query: {row["query"][:300]}...\n')
    else:
        # Try simpler approach if pg_stat_statements is not available
        print('(pg_stat_statements extension might not be enabled)')
        print('Checking current activity instead...')
        current_queries = await conn.fetch('''
            SELECT 
                pid,
                usename,
                application_name,
                client_addr,
                query_start,
                state,
                query
            FROM pg_stat_activity
            WHERE state = 'active'
            AND query NOT LIKE '%pg_stat_activity%'
            ORDER BY query_start
            LIMIT 10
        ''')
        for row in current_queries:
            print(f'User: {row["usename"]}, App: {row["application_name"]}, State: {row["state"]}')
            print(f'Query: {row["query"][:300]}...\n')
    
    print('=== VACUUM AND ANALYZE STATUS ===')
    vacuum_stats = await conn.fetch('''
        SELECT 
            schemaname,
            tablename,
            last_vacuum,
            last_autovacuum,
            last_analyze,
            last_autoanalyze,
            n_dead_tup,
            n_live_tup
        FROM pg_stat_user_tables
        WHERE n_dead_tup > 1000
        ORDER BY n_dead_tup DESC
        LIMIT 10
    ''')
    if vacuum_stats:
        print('Tables with many dead tuples (need vacuum):')
        for row in vacuum_stats:
            print(f'  {row["tablename"]}: {row["n_dead_tup"]:,} dead tuples, last vacuum: {row["last_autovacuum"]}')
    
    await conn.close()

if __name__ == "__main__":
    asyncio.run(check_db_stats()) 