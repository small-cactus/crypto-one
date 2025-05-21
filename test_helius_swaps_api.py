import os
import asyncio
import aiohttp
import json
import sys

# Seed wallets (from crawl_worker.py)
SEED_WALLETS = [
    '7uGJYhLqd5Y5SdcsoLGQzkHmdLmr9tBq3wt9Q1PjzGzE',
    '9s3pXP8oY2ksa4hgxC1F6uQm5QdK3kqjUTU4qP5z5rrv',
    'FMsYRTZsEr9qYPKRvPDuTNxcdv6thjSD5pnmRDPNkWde',
    'CNEc5oRKr1yQuwF6z1MaFyAF3DZ3zKnP5cyd63SySU8E',
    '78yHJ7PKhf97Rk9t6qNgBKmZ8k5bcxpf6EQzYFWksf1d'
]

# Helius API config
API_KEY = os.getenv("HELIUS_API_KEY")
REST_BASE = os.getenv("HELIUS_REST_URL", "https://api.helius.xyz/v0").rstrip("/")

if not API_KEY:
    print("HELIUS_API_KEY environment variable not set!")
    exit(1)

# Wrapped SOL mint address (used to identify SOL swaps)
WSOL = "So11111111111111111111111111111111111111112"

async def fetch_all(session, wallet):
    """
    Fetch all transactions for a wallet, paginating backwards until all are retrieved.
    Logs every step and returns the full transaction list.
    """
    before = None
    out = []
    print(f"[INFO] Fetching ALL transactions for wallet: {wallet} (paginated)")
    while True:
        q = f"{REST_BASE}/addresses/{wallet}/transactions" \
            f"?api-key={API_KEY}&limit=100" + (f"&before={before}" if before else "")
        print(f"[DEBUG] Paginated request URL: {q}")
        try:
            async with session.get(q, timeout=20) as r:
                chunk = await r.json()
            if not chunk:
                print(f"[INFO] No more transactions to fetch for wallet: {wallet}")
                break
            out.extend(chunk)
            print(f"[INFO] Fetched {len(chunk)} transactions (total so far: {len(out)}) for wallet: {wallet}")
            before = chunk[-1]["signature"]
            if len(chunk) < 100:
                print(f"[INFO] Last page reached for wallet: {wallet}")
                break
        except Exception as e:
            print(f"[ERROR] Error during paginated fetch for wallet {wallet}: {e}")
            break
    print(f"[INFO] Total transactions fetched for wallet {wallet}: {len(out)}")
    return out

async def main():
    async with aiohttp.ClientSession() as session:
        # Fetch all transactions for each wallet in parallel
        tasks = [fetch_all(session, w) for w in SEED_WALLETS]
        results = await asyncio.gather(*tasks)
        # For each wallet, print the number of transactions and how many contain 'swap'
        for wallet, txs in zip(SEED_WALLETS, results):
            swap_count = sum(1 for tx in txs if 'swap' in str(tx).lower())
            print(f"[RESULT] {wallet}: {len(txs)} txs, {swap_count} containing 'swap'")
            # Extra: log all txs with 'swap' in their data for inspection
            for tx in txs:
                if 'swap' in str(tx).lower():
                    print(f"[SWAP-TX] Wallet: {wallet}, Signature: {tx.get('signature', 'N/A')}")
                    print(json.dumps(tx, indent=2))

if __name__ == "__main__":
    asyncio.run(main()) 