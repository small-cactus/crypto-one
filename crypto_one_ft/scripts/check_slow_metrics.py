#!/usr/bin/env python3
import asyncio
import asyncpg
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

async def check():
    conn = await asyncpg.connect(
        host='localhost',
        port=5433,
        user=os.getenv('POSTGRES_USER', 'crypto'),
        password=os.getenv('POSTGRES_PASSWORD', 'crypto'),
        database=os.getenv('POSTGRES_DB', 'crypto_one')
    )
    
    # Check recent slow metrics
    recent = await conn.fetch('''
        SELECT token_mint, ts, liquidity 
        FROM token_metrics_slow 
        ORDER BY ts DESC 
        LIMIT 5
    ''')
    
    print('Recent slow metrics:')
    for r in recent:
        print(f'  {r["token_mint"][:16]}... at {r["ts"]} - liquidity: {r["liquidity"]}')
    
    # Check if we have metrics from last 5 minutes
    recent_count = await conn.fetchval('''
        SELECT COUNT(*) 
        FROM token_metrics_slow 
        WHERE ts > NOW() - INTERVAL '5 minutes'
    ''')
    print(f'\nSlow metrics in last 5 minutes: {recent_count}')
    
    # Check metrics older than 5 minutes
    old_count = await conn.fetchval('''
        SELECT COUNT(*) 
        FROM token_metrics_slow 
        WHERE ts <= NOW() - INTERVAL '5 minutes'
    ''')
    print(f'Slow metrics older than 5 minutes: {old_count}')
    
    # Check total count
    total = await conn.fetchval('SELECT COUNT(*) FROM token_metrics_slow')
    print(f'Total slow metrics: {total}')
    
    # Clear old metrics to allow fresh updates
    if old_count > 0:
        print(f'\nClearing {old_count} old slow metrics to allow fresh updates...')
        await conn.execute('''
            DELETE FROM token_metrics_slow 
            WHERE ts <= NOW() - INTERVAL '5 minutes'
        ''')
        print('Old metrics cleared!')
    
    await conn.close()

asyncio.run(check()) 