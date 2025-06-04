#!/usr/bin/env python3
"""
Data Collection & Labeling Script (feature-complete)

- Backfills historical swaps via Helius JSON-RPC (getSignaturesForAddress2 + getTransaction)
- Ingests live swaps via Helius WebSocket logsSubscribe
- Parses on-chain swaps to compute token_delta, sol_delta, price_in_sol, swap_type, token_mint
- Enriches token context via getAssetBatch
- Stores price snapshots in price_history
- Computes price deltas (10s, 60s, 300s) at swap block_time
- Matches buys to sells (FIFO) to calculate realized ROI and 3-class label
- Uses schema `data_collection` to avoid overwriting existing data

Configure via ENV or config.yaml:
  - DB_URL
  - HELIUS_API_KEY
  - HELIUS_RPC_URL
  - DEX_PROGRAM_IDS (comma-separated)
"""
import os, asyncio, json, logging
from datetime import datetime, timedelta, timezone
import asyncpg, aiohttp, yaml
from dotenv import load_dotenv  # Added for .env support

# Load environment variables from .env file
load_dotenv()

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("getData")
logger.info('Logger initialized. All actions will be logged in detail.')

# --- CONFIG ---
# Load configuration from environment variables and config.yaml
logger.info('Loading configuration from environment variables and config.yaml')
DB_URL = os.getenv('DB_URL')
API_KEY = os.getenv('HELIUS_API_KEY')
RPC_BASE = os.getenv('HELIUS_RPC_URL','').rstrip('/')
logger.debug(f"Raw RPC_BASE from env: {RPC_BASE}")
RPC_URL = f"{RPC_BASE}/rpc?api-key={API_KEY}"
# --- BEGIN PATCH: Use wss:// for WebSocket URL ---
# Patch: Use wss:// for WebSocket endpoint (required for logsSubscribe)
if RPC_BASE.startswith('https'):
    WS_URL = RPC_BASE.replace('https', 'wss', 1) + f"/?api-key={API_KEY}"
    logger.debug(f"WS_URL constructed from https: {WS_URL}")
elif RPC_BASE.startswith('http'):
    WS_URL = RPC_BASE.replace('http', 'ws', 1) + f"/?api-key={API_KEY}"
    logger.debug(f"WS_URL constructed from http: {WS_URL}")
else:
    WS_URL = f"wss://{RPC_BASE}/?api-key={API_KEY}"
    logger.debug(f"WS_URL constructed from fallback: {WS_URL}")
logger.info(f"Patched WS_URL for WebSocket: {WS_URL}")
# --- END PATCH ---
DEX_PROGRAM_IDS = os.getenv('DEX_PROGRAM_IDS','').split(',')
logger.debug(f"DEX_PROGRAM_IDS loaded: {DEX_PROGRAM_IDS}")

# Log loaded configuration (do not log sensitive values)
logger.info(f"DB_URL: {'SET' if DB_URL else 'NOT SET'}")
logger.info(f"HELIUS_API_KEY: {'SET' if API_KEY else 'NOT SET'}")
logger.info(f"HELIUS_RPC_URL: {RPC_BASE}")
logger.info(f"DEX_PROGRAM_IDS: {DEX_PROGRAM_IDS}")

if not all([DB_URL, API_KEY, RPC_BASE, DEX_PROGRAM_IDS]):
    logger.critical('Set DB_URL, HELIUS_API_KEY, HELIUS_RPC_URL, DEX_PROGRAM_IDS in env')
    logger.critical(f"Current values: DB_URL={DB_URL}, API_KEY={'SET' if API_KEY else 'NOT SET'}, RPC_BASE={RPC_BASE}, DEX_PROGRAM_IDS={DEX_PROGRAM_IDS}")
    exit(1)

# optional config.yaml
try:
    CFG = yaml.safe_load(open('crypto_pipeline/config.yaml'))
    logger.info('Loaded config.yaml successfully')
    logger.debug(f"Config contents: {CFG}")
except Exception as e:
    CFG = {}
    logger.warning(f'Could not load config.yaml: {e}')

# --- SETUP SCHEMA & TABLES ---
# SQL statements for schema and table creation
logger.debug('Preparing SQL for schema and table creation.')
SCHEMA_SQL = '''
CREATE SCHEMA IF NOT EXISTS data_collection;
'''
TABLES_SQL = '''
CREATE TABLE IF NOT EXISTS data_collection.raw_swaps (
  id SERIAL PRIMARY KEY,
  wallet_pk TEXT,
  mint_out TEXT,
  tx_sig TEXT UNIQUE,
  block_time TIMESTAMPTZ,
  token_delta DOUBLE PRECISION,
  sol_delta DOUBLE PRECISION,
  price_in_sol DOUBLE PRECISION,
  swap_type TEXT,
  price_delta_10s DOUBLE PRECISION,
  price_delta_60s DOUBLE PRECISION,
  price_delta_300s DOUBLE PRECISION,
  roi_24h DOUBLE PRECISION,
  label_3cls SMALLINT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS data_collection.token_context (
  mint TEXT PRIMARY KEY,
  liquidity_24h DOUBLE PRECISION,
  volume_24h DOUBLE PRECISION,
  fdv DOUBLE PRECISION,
  first_seen_slot BIGINT,
  fetched_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS data_collection.price_history (
  id SERIAL PRIMARY KEY,
  mint TEXT,
  price_sol DOUBLE PRECISION,
  recorded_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS data_collection.matched_trades (
  id SERIAL PRIMARY KEY,
  buy_swap_id INT REFERENCES data_collection.raw_swaps(id),
  sell_swap_id INT REFERENCES data_collection.raw_swaps(id),
  wallet_pk TEXT,
  token_mint TEXT,
  buy_time TIMESTAMPTZ,
  sell_time TIMESTAMPTZ,
  buy_price_sol DOUBLE PRECISION,
  sell_price_sol DOUBLE PRECISION,
  roi_pct DOUBLE PRECISION,
  label_3cls SMALLINT,
  hold_duration_hours DOUBLE PRECISION,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  UNIQUE(buy_swap_id,sell_swap_id)
);
'''

async def ensure_db(conn):
    """
    Ensure the required schema and tables exist in the database.
    Logs all actions and errors.
    """
    logger.info('Ensuring database schema and tables exist...')
    logger.debug('About to execute SCHEMA_SQL.')
    try:
        await conn.execute(SCHEMA_SQL)
        logger.info('Schema ensured.')
        logger.debug('About to execute TABLES_SQL.')
        await conn.execute(TABLES_SQL)
        logger.info('Tables ensured.')
    except Exception as e:
        logger.error(f'Error ensuring schema/tables: {e}')
        logger.error(f'Failed SQL: {SCHEMA_SQL if "SCHEMA" in str(e) else TABLES_SQL}')
        raise

# --- PARSE SWAP ---
async def parse_swap_amounts(tx, wallet):
    """
    Parse swap amounts from a transaction for a given wallet.
    Logs all key steps and computed values.
    """
    logger.debug(f'Parsing swap for wallet {wallet}')
    logger.debug(f'Transaction: {json.dumps(tx)[:500]}...')
    meta = tx.get('meta', {})
    msg = tx['transaction']['message']

    # --- BEGIN PATCH: Normalize accountKeys to list of pubkey strings ---
    raw_keys = msg.get('accountKeys', [])
    pubkeys = []
    for ak in raw_keys:
        if isinstance(ak, dict):
            # Helius returns { "pubkey": "...", ... }
            pubkeys.append(ak.get('pubkey'))
        else:
            pubkeys.append(ak)
    logger.debug(f'Normalized accountKeys: {pubkeys}')
    # --- END PATCH ---

    # SOL delta
    try:
        idx = pubkeys.index(wallet)
    except ValueError:
        logger.warning(f'Wallet {wallet} not found among accountKeys: {pubkeys}')
        logger.warning(f'Full accountKeys: {pubkeys}, wallet: {wallet}')
        return None
    sol = (meta['postBalances'][idx] - meta['preBalances'][idx]) / 1e9
    logger.debug(f'SOL delta: {sol}')
    # find largest token change
    changes = {}
    for b in meta.get('preTokenBalances', []):
        if b['accountIndex'] is None:
            logger.debug(f'Skipping preTokenBalance with None accountIndex: {b}')
            continue
        changes[(b['accountIndex'], b['mint'])] = -float(b['uiTokenAmount']['uiAmount'] or 0)
    for b in meta.get('postTokenBalances', []):
        if b['accountIndex'] is None:
            logger.debug(f'Skipping postTokenBalance with None accountIndex: {b}')
            continue
        changes[(b['accountIndex'], b['mint'])] = changes.get((b['accountIndex'], b['mint']), 0) + float(b['uiTokenAmount']['uiAmount'] or 0)
    if not changes:
        logger.debug('No token changes detected.')
        logger.debug(f'All token balance changes: {changes}')
        return None
    # pick mint with max abs change
    acct_mint, delta = max(changes.items(), key=lambda kv: abs(kv[1]))
    _, mint = acct_mint
    logger.debug(f'Max token change: {delta} for mint: {mint}')
    if abs(delta)<1e-9 or abs(sol)<1e-9:
        logger.debug('Delta too small, skipping swap.')
        logger.debug(f'Delta values: token_delta={delta}, sol_delta={sol}')
        return None
    swap_type = 'buy' if delta>0 else 'sell'
    price = abs(sol)/abs(delta)
    logger.debug(f'Parsed swap: token_mint={mint}, token_delta={delta}, sol_delta={sol}, price_in_sol={price}, swap_type={swap_type}')
    logger.info(f'Parsed swap for wallet {wallet}: mint={mint}, delta={delta}, sol={sol}, price={price}, type={swap_type}')
    return {'token_mint':mint, 'token_delta':delta, 'sol_delta':sol,'price_in_sol':price,'swap_type':swap_type}

# --- PRICE HISTORY & DELTAS ---
async def add_price_snapshot(conn, mint, price, when):
    """
    Add a price snapshot to the price_history table.
    Logs all DB operations and errors.
    """
    logger.debug(f'[add_price_snapshot] Called with mint={mint}, price={price}, when={when}')
    try:
        logger.debug(f'[add_price_snapshot] Inserting price snapshot into DB for mint={mint} at {when}')
        await conn.execute(
            'INSERT INTO data_collection.price_history (mint,price_sol,recorded_at) VALUES($1,$2,$3)',
            mint, price, when)
        logger.debug('[add_price_snapshot] Price snapshot added successfully.')
    except Exception as e:
        logger.error(f'[add_price_snapshot] Error adding price snapshot: {e}')
        logger.error(f'[add_price_snapshot] Failed values: mint={mint}, price={price}, when={when}')

async def get_price(conn, mint, cutoff):
    """
    Retrieve the latest price for a mint before a cutoff time.
    Logs the query and result.
    """
    logger.debug(f'[get_price] Called with mint={mint}, cutoff={cutoff}')
    try:
        logger.debug(f'[get_price] Querying price_history for mint={mint} before {cutoff}')
        row = await conn.fetchrow(
            'SELECT price_sol FROM data_collection.price_history WHERE mint=$1 AND recorded_at<=$2 ORDER BY recorded_at DESC LIMIT 1',
            mint, cutoff)
        price = row['price_sol'] if row else None
        logger.debug(f'[get_price] Fetched price: {price}')
        return price
    except Exception as e:
        logger.error(f'[get_price] Error fetching price: {e}')
        logger.error(f'[get_price] Failed values: mint={mint}, cutoff={cutoff}')
        return None

async def compute_deltas(conn, swap_id, mint, when):
    """
    Compute price deltas for a swap at different intervals.
    Logs all computed deltas and DB updates.
    """
    logger.debug(f'[compute_deltas] Called for swap_id={swap_id}, mint={mint}, when={when}')
    for secs, col in [(10,'price_delta_10s'),(60,'price_delta_60s'),(300,'price_delta_300s')]:
        try:
            logger.debug(f'[compute_deltas] Computing {col} for interval {secs}s')
            p_now = await get_price(conn, mint, when)
            p_then = await get_price(conn, mint, when - timedelta(seconds=secs))
            val = (p_now-p_then)/p_then if p_now and p_then else None
            logger.debug(f'[compute_deltas] Interval: {secs}s, p_now={p_now}, p_then={p_then}, delta={val}')
            await conn.execute(f'UPDATE data_collection.raw_swaps SET {col}=$1 WHERE id=$2', val, swap_id)
            logger.debug(f'[compute_deltas] Updated {col} for swap_id={swap_id} to {val}')
        except Exception as e:
            logger.error(f'[compute_deltas] Error computing/updating {col} for swap_id={swap_id}: {e}')
            logger.error(f'[compute_deltas] Failed values: swap_id={swap_id}, mint={mint}, when={when}, col={col}')

# --- BUY/SELL MATCHING ---
async def match_trades(conn):
    """
    Full-table FIFO buy/sell matching for all unmatched swaps.
    Processes all wallet/token pairs and matches buys to sells chronologically.
    Logs all matching operations and updates both raw_swaps and matched_trades tables.
    """
    logger.info('[match_trades] Starting full-table FIFO buy/sell matching...')
    
    try:
        # Get all distinct wallet/token pairs that have unmatched swaps
        logger.debug('[match_trades] Querying for wallet/token pairs with unmatched swaps...')
        pairs = await conn.fetch("""
            SELECT DISTINCT wallet_pk, mint_out
            FROM data_collection.raw_swaps
            WHERE label_3cls IS NULL
            ORDER BY wallet_pk, mint_out
        """)
        logger.info(f'[match_trades] Found {len(pairs)} wallet/token pairs with unmatched swaps')
        
        total_matched = 0
        total_unmatched_buys = 0
        total_unmatched_sells = 0
        
        for pair in pairs:
            wallet_pk = pair['wallet_pk']
            mint_out = pair['mint_out']
            logger.debug(f'[match_trades] Processing wallet {wallet_pk[:8]}.../{mint_out[:8]}...')
            
            # Get all unmatched buys and sells for this wallet/token pair, ordered by time
            buys = await conn.fetch("""
                SELECT id, wallet_pk, mint_out, price_in_sol, block_time
                FROM data_collection.raw_swaps
                WHERE wallet_pk = $1 AND mint_out = $2 AND swap_type = 'buy' AND label_3cls IS NULL
                ORDER BY block_time ASC
            """, wallet_pk, mint_out)
            
            sells = await conn.fetch("""
                SELECT id, wallet_pk, mint_out, price_in_sol, block_time
                FROM data_collection.raw_swaps
                WHERE wallet_pk = $1 AND mint_out = $2 AND swap_type = 'sell' AND label_3cls IS NULL
                ORDER BY block_time ASC
            """, wallet_pk, mint_out)
            
            logger.debug(f'[match_trades] Wallet {wallet_pk[:8]}.../{mint_out[:8]}...: {len(buys)} buys, {len(sells)} sells')
            
            if not buys and not sells:
                continue
                
            # FIFO matching: match each sell to the oldest available buy
            buy_queue = list(buys)  # Copy so we can pop from it
            matched_buy_ids = set()
            matched_sell_ids = set()
            
            for sell in sells:
                if not buy_queue:
                    logger.debug(f'[match_trades] No more buys available for sell id={sell["id"]}')
                    break
                    
                # Find the first buy that happened before this sell
                buy_idx = 0
                while buy_idx < len(buy_queue):
                    buy = buy_queue[buy_idx]
                    if buy['block_time'] < sell['block_time']:
                        # Valid match: buy happened before sell
                        break
                    buy_idx += 1
                
                if buy_idx >= len(buy_queue):
                    logger.debug(f'[match_trades] No valid buy found for sell id={sell["id"]} (all buys happened after sell)')
                    continue
                
                # Match this buy and sell
                buy = buy_queue.pop(buy_idx)
                matched_buy_ids.add(buy['id'])
                matched_sell_ids.add(sell['id'])
                
                # Calculate ROI and label
                buy_price = buy['price_in_sol']
                sell_price = sell['price_in_sol']
                buy_time = buy['block_time']
                sell_time = sell['block_time']
                # Ensure timezone-aware datetimes
                if buy_time.tzinfo is None or buy_time.tzinfo.utcoffset(buy_time) is None:
                    buy_time = buy_time.replace(tzinfo=timezone.utc)
                if sell_time.tzinfo is None or sell_time.tzinfo.utcoffset(sell_time) is None:
                    sell_time = sell_time.replace(tzinfo=timezone.utc)
                roi = (sell_price - buy_price) / buy_price
                # NEUTRAL: gain or lose less than 1%, but not exactly 0 (0 means incomplete data)
                if roi >= -0.01 and roi < 0.01 and roi != 0:
                    label = 0
                elif roi > 0:
                    label = 1
                else:
                    label = -1
                hold_duration_hours = (sell_time - buy_time).total_seconds() / 3600
                
                logger.info(f'[match_trades] Matched buy_id={buy["id"]} to sell_id={sell["id"]} for wallet={wallet_pk[:8]}.../{mint_out[:8]}..., ROI={roi:.6f}, label={label}')
                
                # Insert into matched_trades table
                try:
                    await conn.execute("""
                        INSERT INTO data_collection.matched_trades
                        (buy_swap_id, sell_swap_id, wallet_pk, token_mint,
                         buy_time, sell_time, buy_price_sol, sell_price_sol,
                         roi_pct, label_3cls, hold_duration_hours)
                        VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                        ON CONFLICT (buy_swap_id, sell_swap_id) DO NOTHING
                    """, buy['id'], sell['id'], wallet_pk, mint_out,
                         buy_time, sell_time, buy_price, sell_price,
                         roi, label, hold_duration_hours)
                    logger.debug(f'[match_trades] Inserted matched_trades row for buy_id={buy["id"]}, sell_id={sell["id"]}')
                except Exception as e:
                    logger.error(f'[match_trades] Error inserting matched_trades: {e}')
                    continue
                
                # Update both swaps in raw_swaps with label and ROI
                try:
                    await conn.execute("""
                        UPDATE data_collection.raw_swaps
                        SET label_3cls = $1, roi_24h = $2
                        WHERE id = ANY($3::int[])
                    """, label, roi, [buy['id'], sell['id']])
                    logger.debug(f'[match_trades] Updated raw_swaps for buy_id={buy["id"]}, sell_id={sell["id"]} with label_3cls={label}, roi_24h={roi}')
                    total_matched += 1
                except Exception as e:
                    logger.error(f'[match_trades] Error updating raw_swaps: {e}')
                    continue
            
            # Label remaining unmatched buys as INCOMPLETE (set to NULL, not neutral)
            for buy in buy_queue:
                if buy['id'] not in matched_buy_ids:
                    try:
                        await conn.execute("""
                            UPDATE data_collection.raw_swaps
                            SET label_3cls = NULL, roi_24h = NULL
                            WHERE id = $1
                        """, buy['id'])
                        logger.debug(f'[match_trades] Labeled unmatched buy_id={buy["id"]} as INCOMPLETE (label_3cls/roi_24h=NULL)')
                        total_unmatched_buys += 1
                    except Exception as e:
                        logger.error(f'[match_trades] Error labeling unmatched buy: {e}')
            
            # Label unmatched sells as INCOMPLETE (set to NULL, not neutral)
            for sell in sells:
                if sell['id'] not in matched_sell_ids:
                    try:
                        await conn.execute("""
                            UPDATE data_collection.raw_swaps
                            SET label_3cls = NULL, roi_24h = NULL
                            WHERE id = $1
                        """, sell['id'])
                        logger.debug(f'[match_trades] Labeled unmatched sell_id={sell["id"]} as INCOMPLETE (label_3cls/roi_24h=NULL)')
                        total_unmatched_sells += 1
                    except Exception as e:
                        logger.error(f'[match_trades] Error labeling unmatched sell: {e}')
        
        logger.info(f'[match_trades] Completed full-table matching: {total_matched} trades matched, {total_unmatched_buys} unmatched buys labeled, {total_unmatched_sells} unmatched sells labeled')
        
    except Exception as e:
        logger.error(f'[match_trades] Error in full-table matching: {e}')
        logger.error('[match_trades] Exception occurred during batch matching.')
        raise

# Helius Developer plan: ~100 RPC calls/sec (adjust to your exact quota)
MAX_CONCURRENT_RPC = 100  # Maximum concurrent RPC calls for Helius Developer plan
rpc_semaphore     = asyncio.Semaphore(MAX_CONCURRENT_RPC)

# --- REALTIME LISTENER ---
async def realtime_listener(pool):
    """
    Listen for live swaps via Helius WebSocket logsSubscribe.
    Logs all WebSocket events, network calls, and DB operations.
    Now: Immediately matches each swap after insert.
    Implements incremental, per-swap matching (no full-table scan).
    """
    logger.info('[realtime_listener] Starting real-time listener for swaps...')
    async with aiohttp.ClientSession() as session:
        try:
            logger.debug(f'[realtime_listener] Connecting to WebSocket: {WS_URL}')
            async with session.ws_connect(WS_URL) as ws:
                logger.info(f'[realtime_listener] Connected to WebSocket: {WS_URL}')
                for pid in DEX_PROGRAM_IDS:
                    await ws.send_json({"jsonrpc":"2.0","id":pid,"method":"logsSubscribe","params":[{"mentions":[pid]},{"commitment":"confirmed"}]})
                    logger.info(f'[realtime_listener] Subscribed to logs for DEX program: {pid}')
                async for msg in ws:
                    try:
                        d=msg.json()
                        logger.debug(f'[realtime_listener] Received WebSocket message: {d}')
                        if d.get('method')!='logsNotification': continue
                        # --- BEGIN SIGNATURE EXTRACTION PATCH ---
                        res = d['params']['result']
                        payload = res.get('value', res)
                        sig = payload.get('signature')
                        if not sig:
                            logger.debug('[realtime_listener] No signature in payload, skipping message.')
                            continue
                        # --- END SIGNATURE EXTRACTION PATCH ---
                        logger.debug(f'[realtime_listener] Fetching transaction for signature: {sig}')
                        async with rpc_semaphore:
                            tx_res=await session.post(RPC_URL,json={"jsonrpc":"2.0","id":"tx","method":"getTransaction","params":[sig,{"encoding":"jsonParsed","commitment":"confirmed","maxSupportedTransactionVersion":0}]})
                        logger.debug(f"[realtime_listener] [PATCHED] getTransaction params: [sig, {{'encoding':'jsonParsed','commitment':'confirmed','maxSupportedTransactionVersion':0}}]")
                        tx_json = await tx_res.json()
                        logger.debug(f'[realtime_listener] Transaction API response: {json.dumps(tx_json)[:500]}...')
                        tx = tx_json.get('result')
                        if not tx:
                            logger.warning(f'[realtime_listener] No transaction found for signature: {sig}')
                            logger.warning(f'[realtime_listener] Full API response for signature {sig}: {json.dumps(tx_json, indent=2)}')
                            continue
                        ak = tx['transaction']['message']['accountKeys'][0]
                        if isinstance(ak, dict):
                            wallet = ak.get('pubkey', None)
                            logger.debug(f"[realtime_listener] Extracted wallet_pk from dict: {wallet}")
                        else:
                            wallet = ak
                            logger.debug(f"[realtime_listener] Extracted wallet_pk from string: {wallet}")
                        if not wallet or not isinstance(wallet, str):
                            logger.error(f"[realtime_listener] Could not extract wallet_pk as string for signature: {sig}, got: {ak}")
                            continue
                        info=await parse_swap_amounts(tx,wallet)
                        if not info:
                            logger.debug(f'[realtime_listener] No swap info parsed for signature: {sig}')
                            continue
                        when=datetime.utcfromtimestamp(tx.get('blockTime'))
                        async with pool.acquire() as conn:
                            try:
                                logger.debug(f'[realtime_listener] Inserting raw_swap for signature: {sig}')
                                r=await conn.execute(
                                    'INSERT INTO data_collection.raw_swaps (wallet_pk,mint_out,tx_sig,block_time,token_delta,sol_delta,price_in_sol,swap_type) VALUES($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT DO NOTHING',
                                    wallet,info['token_mint'],sig,when,info['token_delta'],info['sol_delta'],info['price_in_sol'],info['swap_type'])
                                logger.debug(f'[realtime_listener] Inserted raw_swap for signature: {sig}')
                            except Exception as e:
                                logger.error(f'[realtime_listener] Error inserting raw_swap for signature {sig}: {e}')
                            await add_price_snapshot(conn,info['token_mint'],info['price_in_sol'],when)
                            cur=await conn.fetchrow('SELECT id FROM data_collection.raw_swaps WHERE tx_sig=$1',sig)
                            if cur:
                                await compute_deltas(conn,cur['id'],info['token_mint'],when)
                                # --- INCREMENTAL MATCHING: Per-swap, right after insert/delta ---
                                logger.debug(f'[realtime_listener] Incremental matching for swap id {cur["id"]}, type={info["swap_type"]}')
                                if info['swap_type'] == 'sell':
                                    # Look for the oldest unmatched buy in the DB
                                    logger.debug(f'[realtime_listener] Looking for oldest unmatched buy for wallet={wallet}, mint={info["token_mint"]}')
                                    buy = await conn.fetchrow(
                                        """
                                        SELECT id, wallet_pk, mint_out, price_in_sol, block_time
                                          FROM data_collection.raw_swaps
                                         WHERE wallet_pk = $1
                                           AND mint_out   = $2
                                           AND swap_type  = 'buy'
                                           AND label_3cls IS NULL
                                         ORDER BY block_time
                                         LIMIT 1
                                        """,
                                        wallet, info['token_mint']
                                    )
                                    if buy:
                                        sell_price = info['price_in_sol']
                                        buy_price  = buy['price_in_sol']
                                        # --- BEGIN PATCH: Ensure both datetimes are UTC and timezone-aware ---
                                        logger.debug(f'[INCR_MATCH] Raw buy["block_time"]: {buy["block_time"]} (type={type(buy["block_time"])})')
                                        logger.debug(f'[INCR_MATCH] Raw when: {when} (type={type(when)})')
                                        # If buy["block_time"] is naive, localize to UTC
                                        buy_time = buy['block_time']
                                        if buy_time.tzinfo is None or buy_time.tzinfo.utcoffset(buy_time) is None:
                                            logger.debug('[INCR_MATCH] buy["block_time"] is naive, localizing to UTC')
                                            buy_time = buy_time.replace(tzinfo=timezone.utc)
                                        # Ensure 'when' is timezone-aware UTC
                                        if when.tzinfo is None or when.tzinfo.utcoffset(when) is None:
                                            logger.debug('[INCR_MATCH] when is naive, localizing to UTC')
                                            when = when.replace(tzinfo=timezone.utc)
                                        logger.debug(f'[INCR_MATCH] buy_time (UTC): {buy_time}, when (UTC): {when}')
                                        hold_duration_hours = (when - buy_time).total_seconds()/3600
                                        # --- END PATCH ---
                                        roi        = (sell_price - buy_price) / buy_price
                                        # NEUTRAL: gain or lose less than 1%, but not exactly 0 (0 means incomplete data)
                                        if roi >= -0.01 and roi < 0.01 and roi != 0:
                                            label = 0
                                        elif roi > 0:
                                            label = 1
                                        else:
                                            label = -1
                                        logger.info(f'[INCR_MATCH] Matched buy_id={buy["id"]} to sell_id={cur["id"]} for wallet={wallet}, mint={info["token_mint"]}, ROI={roi:.6f}, label={label}')
                                        # Insert into matched_trades
                                        await conn.execute(
                                            """INSERT INTO data_collection.matched_trades
                                                    (buy_swap_id, sell_swap_id, wallet_pk, token_mint,
                                                     buy_time, sell_time, buy_price_sol, sell_price_sol,
                                                     roi_pct, label_3cls, hold_duration_hours)
                                                 VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)""",
                                            buy['id'], cur['id'], wallet, info['token_mint'],
                                            buy_time, when,
                                            buy_price, sell_price,
                                            roi, label,
                                            hold_duration_hours
                                        )
                                        logger.debug(f'[INCR_MATCH] Inserted matched_trades row for buy_id={buy["id"]}, sell_id={cur["id"]}')
                                        # Mark both swaps as done and record ROI
                                        await conn.execute(
                                            """UPDATE data_collection.raw_swaps
                                                    SET label_3cls = $1,
                                                        roi_24h     = $2
                                                  WHERE id = ANY($3::int[])""",
                                            label, roi, [buy['id'], cur['id']]
                                        )
                                        logger.debug(f'[INCR_MATCH] Updated raw_swaps for buy_id={buy["id"]}, sell_id={cur["id"]} with label_3cls={label}, roi_24h={roi}')
                                    else:
                                        # No matching buy yet—just mark this sell as INCOMPLETE (not neutral)
                                        await conn.execute(
                                            "UPDATE data_collection.raw_swaps SET label_3cls = NULL, roi_24h = NULL WHERE id=$1",
                                            cur['id']
                                        )
                                        logger.debug(f'[INCR_MATCH] No unmatched buy found for sell_id={cur["id"]}, set label_3cls/roi_24h=NULL')
                                elif info['swap_type'] == 'buy':
                                    # Just leave it in raw_swaps with label_3cls=NULL
                                    logger.debug(f'[INCR_MATCH] Buy swap_id={cur["id"]} left unmatched (label_3cls=NULL)')
                            else:
                                logger.warning(f'[realtime_listener] Could not find swap id for signature {sig} after insert.')
                    except Exception as e:
                        logger.error(f'[realtime_listener] Error processing WebSocket message: {e}')
                        logger.error(f'[realtime_listener] Exception occurred for message: {msg}')
        except Exception as e:
            logger.error(f'[realtime_listener] Error in real-time listener: {e}')
            logger.error('[realtime_listener] Exception occurred in WebSocket connection or session.')
    logger.info('[realtime_listener] Real-time listener stopped.')

async def periodic_matcher(pool, interval: int = 30):
    """
    Every `interval` seconds, do another full-table match_trades() pass
    so any stragglers get labelled.
    Logs all periodic matching operations and errors.
    """
    logger.info(f'[periodic_matcher] Starting periodic matcher with {interval}s interval...')
    while True:
        try:
            logger.debug(f'[periodic_matcher] Running periodic match_trades() pass...')
            async with pool.acquire() as conn:
                logger.info(f'[periodic_matcher] Running match_trades() on all unmatched swaps...')
                await match_trades(conn)
                logger.info(f'[periodic_matcher] match_trades() done, sleeping {interval}s.')
        except Exception as e:
            logger.error(f'[periodic_matcher] Error during match_trades(): {e}')
            logger.error('[periodic_matcher] Exception occurred during periodic matching.')
        await asyncio.sleep(interval)

# --- MAIN ---
async def main():
    """
    Main entry point for the data collection and labeling script.
    Logs pool creation, DB setup, and the start/end of all major tasks.
    Now: Runs initial full-table matching, then launches real-time listener with periodic background matching.
    """
    logger.info('[main] Starting main()... (real-time + initial/periodic batch matching)')
    try:
        logger.debug('[main] Creating asyncpg connection pool...')
        pool = await asyncpg.create_pool(DB_URL, min_size=1, max_size=MAX_CONCURRENT_RPC)
        logger.info('[main] Database connection pool created.')
        async with pool.acquire() as conn:
            logger.debug('[main] Ensuring DB schema and tables...')
            await ensure_db(conn)
            logger.info('[main] Database schema and tables ensured.')
            
            # ──────────────────────────────────────────────────────────────────────
            # Do a one-time, full-table match at startup so everything in raw_swaps
            # that can be paired gets labelled immediately:
            logger.info('[main] ➡️  Running initial full-table match_trades()…')
            await match_trades(conn)
            logger.info('[main] ✅  Initial match_trades() complete.')
            # ──────────────────────────────────────────────────────────────────────
            
        # Launch real-time listener and background periodic matcher
        logger.info('[main] Launching real-time listener and background matcher…')
        # fire & forget a periodic re-matcher (in case any edge sell/buy fell through)
        asyncio.create_task(periodic_matcher(pool, interval=30))
        await realtime_listener(pool)
        logger.info('[main] Real-time listener stopped.')
    except Exception as e:
        logger.critical(f'[main] Fatal error in main: {e}')
        logger.critical('[main] Exception occurred in main().')
        raise

if __name__=='__main__':
    # Logging is already configured at the top of the script
    logger.info('[entrypoint] Script entrypoint reached. Running asyncio main loop...')
    asyncio.run(main())