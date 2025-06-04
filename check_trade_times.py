import asyncio
import asyncpg
import os
from datetime import datetime
from dotenv import load_dotenv

async def check_trades():
    load_dotenv()
    print("[DEBUG] Connecting to DB:", os.getenv('POSTGRES_DB', 'crypto_one'))
    conn = await asyncpg.connect(
        host='localhost',
        port=5433,
        user=os.getenv('POSTGRES_USER', 'crypto'),
        password=os.getenv('POSTGRES_PASSWORD', 'crypto'),
        database=os.getenv('POSTGRES_DB', 'crypto_one')
    )
    
    # Check recent matched trades
    print('Recent matched trades:')
    trades = await conn.fetch('''
        SELECT 
            wallet,
            token_mint,
            buy_time,
            sell_time,
            sell_time - buy_time as hold_duration,
            roi_pct,
            roi_class
        FROM matched_trades 
        ORDER BY buy_time DESC 
        LIMIT 10
    ''')
    
    for trade in trades:
        print(f'Buy: {trade["buy_time"]}')
        print(f'Sell: {trade["sell_time"]}')
        print(f'Duration: {trade["hold_duration"]}')
        print(f'ROI: {trade["roi_pct"]}%')
        print('---')
    
    await conn.close()

if __name__ == "__main__":
    asyncio.run(check_trades()) 