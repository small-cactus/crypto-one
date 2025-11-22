# Helius Historical Data APIs Guide

## Available Helius APIs for Token Data

### 1. **Enhanced Transactions API** (Already partially used)
```python
# Get all transactions for a token mint address
url = f"https://api.helius.xyz/v0/addresses/{token_mint}/transactions"
params = {
    "api-key": HELIUS_API_KEY,
    "limit": 100,  # Max 100 per request
    "before": signature,  # For pagination
}
```

**Features:**
- Gets parsed transaction history for any address (including token mints)
- Returns structured data with transaction type, token transfers, etc.
- Can paginate through entire history
- **Much richer data than basic RPC**

### 2. **Enhanced Websocket API** 
```python
# Subscribe to real-time updates for a token
ws_url = f"wss://atlas-mainnet.helius-rpc.com?api-key={API_KEY}"
subscription = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "transactionSubscribe",
    "params": [
        {"accountInclude": [token_mint]},
        {"commitment": "confirmed", "encoding": "jsonParsed"}
    ]
}
```

### 3. **DAS (Digital Asset Standard) API**
```python
# Get token metadata and current price (but not historical)
payload = {
    "jsonrpc": "2.0",
    "id": "getAsset",
    "method": "getAsset",
    "params": {"id": token_mint}
}
```

### 4. **Compressed NFT/Token History**
```python
# Get complete history of token/NFT changes
payload = {
    "jsonrpc": "2.0",
    "id": "getAssetHistory",
    "method": "getAssetHistory",
    "params": {
        "id": token_mint,
        "page": 1,
        "limit": 100
    }
}
```

## Recommended Approach for Historical Data

### Option 1: Fetch More Transaction History
```python
async def fetch_comprehensive_token_history(token_mint: str, hours: int = 24):
    """Fetch comprehensive transaction history for a token."""
    
    all_transactions = []
    before = None
    start_time = datetime.now(timezone.utc) - timedelta(hours=hours)
    
    while True:
        # Use enhanced transactions API
        url = f"https://api.helius.xyz/v0/addresses/{token_mint}/transactions"
        params = {
            "api-key": HELIUS_API_KEY,
            "limit": 100,
        }
        if before:
            params["before"] = before
            
        response = await session.get(url, params=params)
        transactions = await response.json()
        
        if not transactions:
            break
            
        # Filter transactions by time
        for tx in transactions:
            tx_time = datetime.fromtimestamp(tx['timestamp'], tz=timezone.utc)
            if tx_time < start_time:
                return all_transactions  # We've gone far enough back
            all_transactions.append(tx)
        
        # Pagination
        before = transactions[-1]['signature']
        
        # Rate limiting
        await asyncio.sleep(0.1)
    
    return all_transactions
```

### Option 2: Use Transaction Webhooks for Future Data
```python
async def setup_token_webhook(token_mint: str):
    """Set up webhook for real-time token updates."""
    
    webhook_url = "https://api.helius.xyz/v0/webhooks"
    
    payload = {
        "webhookURL": "https://your-server.com/webhook",
        "transactionTypes": ["ANY"],
        "accountAddresses": [token_mint],
        "webhookType": "enhanced"
    }
    
    headers = {"Authorization": f"Bearer {HELIUS_API_KEY}"}
    response = await session.post(webhook_url, json=payload, headers=headers)
```

### Option 3: Parse Historical Swaps for Price Data
```python
async def extract_historical_prices(transactions: List[Dict]) -> pd.DataFrame:
    """Extract price points from historical swap transactions."""
    
    price_points = []
    
    for tx in transactions:
        # Look for swap instructions
        for instruction in tx.get('instructions', []):
            if instruction.get('programId') in DEX_PROGRAM_IDS:
                # Parse token transfers to calculate price
                token_transfers = tx.get('tokenTransfers', [])
                native_transfers = tx.get('nativeTransfers', [])
                
                # Calculate price from transfers
                for transfer in token_transfers:
                    if transfer['mint'] == token_mint:
                        token_amount = transfer['tokenAmount']
                        
                        # Find corresponding SOL transfer
                        for native in native_transfers:
                            if native['fromUserAccount'] == transfer['toUserAccount']:
                                sol_amount = native['amount'] / 1e9
                                price = sol_amount / token_amount
                                
                                price_points.append({
                                    'timestamp': tx['timestamp'],
                                    'price': price,
                                    'volume': sol_amount,
                                    'tx_sig': tx['signature']
                                })
    
    return pd.DataFrame(price_points)
```

## Integration with Token Investment Analyzer

### Update the `fetch_token_transactions` method:
```python
async def fetch_token_transactions_enhanced(self, token_mint: str, hours: int = 24) -> List[Dict]:
    """Fetch enhanced transaction data with better coverage."""
    
    # Calculate how many transactions we need
    # Assuming ~10 swaps per hour average, we want hours * 10 * 2 for safety
    estimated_needed = hours * 20
    
    all_transactions = []
    before = None
    start_time = datetime.now(timezone.utc) - timedelta(hours=hours)
    
    async with self.session.get(
        f"https://api.helius.xyz/v0/addresses/{token_mint}/transactions",
        params={
            "api-key": HELIUS_API_KEY,
            "limit": 100,
            "before": before
        }
    ) as response:
        # ... pagination logic
```

## External APIs for Historical Prices

Since Helius doesn't provide historical price data directly, consider:

1. **Jupiter Price API**
   ```python
   # Get historical prices from Jupiter
   url = f"https://price.jup.ag/v4/price?ids={token_mint}"
   ```

2. **DexScreener API**
   ```python
   # Get OHLCV data
   url = f"https://api.dexscreener.com/latest/dex/tokens/{token_mint}"
   ```

3. **Build Your Own Price History**
   - Run continuous price collection
   - Store in database
   - Query your own historical data

## Best Practice Implementation

For the token investment analyzer, the best approach would be:

1. **Increase transaction fetch limit** to get more historical swaps
2. **Extract prices from actual swaps** rather than relying on price APIs
3. **Cache aggressively** to avoid hitting rate limits
4. **Use enhanced transactions API** for richer data

This gives you real market prices from actual trades rather than external price feeds. 