#!/usr/bin/env python3
"""
CoinMarketCap Historical Price Integration

This script integrates with CoinMarketCap API to fetch historical price data
for calculating real ROI on our swaps data.

Key Features:
- Fetches historical quotes from CoinMarketCap API
- Maps Solana token symbols to CMC IDs
- Calculates real ROI using historical prices
- Updates raw_swaps table with accurate ROI data
- Extensive logging and error handling

Requirements:
- COINMARKETCAP_API_KEY environment variable
- CoinMarketCap API subscription (Basic or higher for historical data)
"""

import asyncio
import asyncpg
import aiohttp
import os
import json
import datetime
from typing import Dict, Optional, Tuple, List
import logging
from dataclasses import dataclass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment configuration
DB_URL = os.getenv("DB_URL", "postgresql://postgres:postgres@localhost:5432/solana")
CMC_API_KEY = os.getenv("COINMARKETCAP_API_KEY")

if not CMC_API_KEY:
    logger.error("COINMARKETCAP_API_KEY environment variable is required!")
    exit(1)

# CoinMarketCap API configuration
CMC_BASE_URL = "https://pro-api.coinmarketcap.com"
CMC_HEADERS = {
    "X-CMC_PRO_API_KEY": CMC_API_KEY,
    "Accept": "application/json",
    "Accept-Encoding": "deflate, gzip"
}

@dataclass
class HistoricalPrice:
    """Data class for historical price information"""
    timestamp: datetime.datetime
    price: float
    volume: float
    market_cap: float
    confidence: float = 1.0

class CoinMarketCapClient:
    """CoinMarketCap API client for historical price data"""
    
    def __init__(self, session: aiohttp.ClientSession):
        self.session = session
        self._symbol_to_id_cache: Dict[str, int] = {}
        
    async def get_cryptocurrency_map(self) -> Dict[str, int]:
        """
        Fetch cryptocurrency ID mapping from symbols to CMC IDs
        
        Returns:
            Dictionary mapping symbols to CoinMarketCap IDs
        """
        logger.info("Fetching CoinMarketCap cryptocurrency map...")
        
        try:
            url = f"{CMC_BASE_URL}/v1/cryptocurrency/map"
            params = {
                "listing_status": "active",
                "limit": 5000  # Get top 5000 cryptocurrencies
            }
            
            async with self.session.get(url, headers=CMC_HEADERS, params=params) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"CMC map API error {response.status}: {error_text}")
                    return {}
                
                data = await response.json()
                
                if data.get("status", {}).get("error_code") != 0:
                    logger.error(f"CMC API error: {data.get('status', {}).get('error_message')}")
                    return {}
                
                # Build symbol to ID mapping
                symbol_map = {}
                for crypto in data.get("data", []):
                    symbol = crypto.get("symbol", "").upper()
                    cmc_id = crypto.get("id")
                    if symbol and cmc_id:
                        symbol_map[symbol] = cmc_id
                        
                        # Also store name-based mapping for better coverage
                        name = crypto.get("name", "").upper()
                        if name and name not in symbol_map:
                            symbol_map[name] = cmc_id
                
                logger.info(f"Loaded {len(symbol_map)} cryptocurrency mappings from CMC")
                self._symbol_to_id_cache = symbol_map
                return symbol_map
                
        except Exception as e:
            logger.error(f"Error fetching CMC cryptocurrency map: {e}")
            return {}
    
    async def get_historical_quotes(
        self, 
        symbol: str, 
        start_date: datetime.datetime, 
        end_date: datetime.datetime
    ) -> List[HistoricalPrice]:
        """
        Fetch historical quotes for a cryptocurrency symbol
        
        Args:
            symbol: Cryptocurrency symbol (e.g., 'SOL', 'BTC')
            start_date: Start date for historical data
            end_date: End date for historical data
            
        Returns:
            List of HistoricalPrice objects
        """
        
        # Get CMC ID for symbol
        if not self._symbol_to_id_cache:
            await self.get_cryptocurrency_map()
            
        cmc_id = self._symbol_to_id_cache.get(symbol.upper())
        if not cmc_id:
            logger.warning(f"No CoinMarketCap ID found for symbol: {symbol}")
            return []
        
        try:
            # Format dates for CMC API (YYYY-MM-DD format)
            start_str = start_date.strftime("%Y-%m-%d")
            end_str = end_date.strftime("%Y-%m-%d")
            
            url = f"{CMC_BASE_URL}/v1/cryptocurrency/quotes/historical"
            params = {
                "id": cmc_id,
                "time_start": start_str,
                "time_end": end_str,
                "interval": "daily",  # Daily intervals for historical data
                "convert": "USD"
            }
            
            logger.info(f"Fetching historical quotes for {symbol} (ID: {cmc_id}) from {start_str} to {end_str}")
            
            async with self.session.get(url, headers=CMC_HEADERS, params=params) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"CMC historical quotes API error {response.status}: {error_text}")
                    return []
                
                data = await response.json()
                
                if data.get("status", {}).get("error_code") != 0:
                    error_msg = data.get("status", {}).get("error_message", "Unknown error")
                    logger.error(f"CMC API error for {symbol}: {error_msg}")
                    return []
                
                # Parse historical data
                quotes_data = data.get("data", {}).get("quotes", [])
                historical_prices = []
                
                for quote in quotes_data:
                    try:
                        timestamp_str = quote.get("timestamp")
                        quote_data = quote.get("quote", {}).get("USD", {})
                        
                        if not timestamp_str or not quote_data:
                            continue
                            
                        timestamp = datetime.datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                        price = float(quote_data.get("price", 0))
                        volume = float(quote_data.get("volume_24h", 0))
                        market_cap = float(quote_data.get("market_cap", 0))
                        
                        if price > 0:
                            historical_prices.append(HistoricalPrice(
                                timestamp=timestamp,
                                price=price,
                                volume=volume,
                                market_cap=market_cap,
                                confidence=1.0
                            ))
                            
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Error parsing quote data for {symbol}: {e}")
                        continue
                
                logger.info(f"Retrieved {len(historical_prices)} historical price points for {symbol}")
                return historical_prices
                
        except Exception as e:
            logger.error(f"Error fetching historical quotes for {symbol}: {e}")
            return []
    
    async def get_price_at_time(
        self, 
        symbol: str, 
        target_time: datetime.datetime,
        tolerance_hours: int = 24
    ) -> Optional[HistoricalPrice]:
        """
        Get price for a symbol at a specific time
        
        Args:
            symbol: Cryptocurrency symbol
            target_time: Target datetime
            tolerance_hours: How many hours +/- to search
            
        Returns:
            HistoricalPrice object or None if not found
        """
        start_time = target_time - datetime.timedelta(hours=tolerance_hours)
        end_time = target_time + datetime.timedelta(hours=tolerance_hours)
        
        historical_prices = await self.get_historical_quotes(symbol, start_time, end_time)
        
        if not historical_prices:
            return None
        
        # Find closest price to target time
        closest_price = None
        min_time_diff = float('inf')
        
        for price in historical_prices:
            time_diff = abs((price.timestamp - target_time).total_seconds())
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_price = price
        
        if closest_price:
            # Adjust confidence based on time distance
            time_diff_hours = min_time_diff / 3600
            confidence_penalty = min(time_diff_hours / tolerance_hours, 1.0)
            closest_price.confidence = 1.0 - (0.5 * confidence_penalty)
            
            logger.info(f"Found price for {symbol} at {closest_price.timestamp}: ${closest_price.price:.6f} "
                       f"(diff: {time_diff_hours:.1f}h, confidence: {closest_price.confidence:.2%})")
        
        return closest_price

async def map_solana_tokens_to_symbols() -> Dict[str, str]:
    """
    Map Solana token mint addresses to CoinMarketCap symbols
    
    This is a challenge since CMC uses symbols/names while we have mint addresses.
    For now, we'll focus on major tokens we can reliably map.
    
    Returns:
        Dictionary mapping mint addresses to CMC symbols
    """
    
    # Well-known Solana token mappings
    # Based on actual tokens found in our database
    token_mapping = {
        # Major Solana tokens that are listed on CMC (full addresses)
        "So11111111111111111111111111111111111111112": "SOL",  # Wrapped SOL
        "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",  # USD Coin
        "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": "USDT",  # Tether
        "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263": "BONK",  # Bonk
        "7GCihgDB8fe6KNjn2MYtkzZcRjQy3t9GHdC8uHYmW2hr": "POPCAT",  # Popcat
        "CKaKtYvz6dKPyMvYq9Rh3UBrnNqYAtNYBu1L8BpFn4h4": "NOS",  # Nosana
        
        # Addresses as they actually appear in our database  
        "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",  # USD Coin (actual address)
    }
    
    logger.info(f"Loaded {len(token_mapping)} Solana token to CMC symbol mappings")
    return token_mapping

async def calculate_roi_with_cmc_data():
    """
    Main function to calculate ROI using CoinMarketCap historical data
    """
    logger.info("🚀 Starting CoinMarketCap historical price ROI calculation")
    
    # Connect to database
    conn = await asyncpg.connect(DB_URL)
    
    try:
        # Get token mapping
        token_mapping = await map_solana_tokens_to_symbols()
        
        # Get ALL USDC swaps that need ROI calculation
        swaps = await conn.fetch("""
            SELECT id, mint_out, block_time, price_out_usd_at_trade
            FROM raw_swaps 
            WHERE price_out_usd_at_trade IS NOT NULL
            AND (roi_24h = 0.0 OR roi_24h IS NULL)
            AND mint_out = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v'
            ORDER BY block_time DESC
            LIMIT 500  -- Process ALL USDC swaps (up to 500)
        """)
        
        if not swaps:
            logger.info("No swaps found that need ROI calculation")
            return
        
        logger.info(f"Found {len(swaps)} swaps to process for ROI calculation")
        
        processed_count = 0
        roi_calculated_count = 0
        
        async with aiohttp.ClientSession() as session:
            cmc_client = CoinMarketCapClient(session)
            
            for swap in swaps:
                swap_id = swap['id']
                mint = swap['mint_out']
                block_time = swap['block_time']
                current_price = swap['price_out_usd_at_trade']
                
                # Check if we have a mapping for this token
                symbol = token_mapping.get(mint)
                logger.info(f"Processing mint: {mint} -> symbol: {symbol}")
                if not symbol:
                    logger.warning(f"No CMC symbol mapping for mint {mint}")
                    processed_count += 1
                    continue
                
                try:
                    # Get historical price 24 hours before the swap
                    historical_time = block_time - datetime.timedelta(hours=24)
                    historical_price = await cmc_client.get_price_at_time(
                        symbol, 
                        historical_time, 
                        tolerance_hours=12
                    )
                    
                    if not historical_price or historical_price.price <= 0:
                        logger.debug(f"No historical price found for {symbol} at {historical_time}")
                        processed_count += 1
                        continue
                    
                    # Calculate ROI
                    roi_24h = (current_price - historical_price.price) / historical_price.price
                    
                    # Determine label based on ROI thresholds
                    if roi_24h >= 0.03:
                        label = 1  # Positive
                    elif roi_24h <= -0.03:
                        label = -1  # Negative
                    else:
                        label = 0  # Neutral
                    
                    # Update database
                    await conn.execute("""
                        UPDATE raw_swaps
                        SET roi_24h = $1,
                            label_3cls = $2,
                            price_out_usd_tplus24h = $3
                        WHERE id = $4
                    """, roi_24h, label, current_price, swap_id)
                    
                    logger.info(f"✅ Updated swap {swap_id} ({symbol}): "
                              f"historical=${historical_price.price:.6f}, "
                              f"current=${current_price:.6f}, "
                              f"ROI={roi_24h:.4%}")
                    
                    roi_calculated_count += 1
                    
                    # Small delay to respect API rate limits
                    await asyncio.sleep(0.1)
                    
                except Exception as e:
                    logger.error(f"Error processing swap {swap_id}: {e}")
                
                processed_count += 1
                
                if processed_count % 10 == 0:
                    logger.info(f"Progress: {processed_count}/{len(swaps)} swaps processed, "
                              f"{roi_calculated_count} ROIs calculated")
        
        # Show final statistics
        stats = await conn.fetchrow("""
            SELECT 
                COUNT(*) as total_with_prices,
                COUNT(CASE WHEN roi_24h = 0.0 THEN 1 END) as zero_roi_count,
                COUNT(CASE WHEN roi_24h > 0 THEN 1 END) as positive_roi_count,
                COUNT(CASE WHEN roi_24h < 0 THEN 1 END) as negative_roi_count,
                AVG(roi_24h) as avg_roi,
                MAX(roi_24h) as max_roi,
                MIN(roi_24h) as min_roi
            FROM raw_swaps 
            WHERE price_out_usd_at_trade IS NOT NULL
        """)
        
        logger.info("📊 FINAL STATISTICS:")
        logger.info(f"   Total processed: {processed_count}")
        logger.info(f"   ROIs calculated: {roi_calculated_count}")
        logger.info(f"   Success rate: {(roi_calculated_count/processed_count*100):.1f}%")
        logger.info(f"   Database totals:")
        logger.info(f"     - Total swaps with prices: {stats['total_with_prices']:,}")
        logger.info(f"     - Zero ROI: {stats['zero_roi_count']:,}")
        logger.info(f"     - Positive ROI: {stats['positive_roi_count']:,}")
        logger.info(f"     - Negative ROI: {stats['negative_roi_count']:,}")
        logger.info(f"     - Average ROI: {stats['avg_roi']*100:.2f}%")
        
    finally:
        await conn.close()

async def test_cmc_api():
    """Test function to verify CoinMarketCap API connectivity"""
    logger.info("🧪 Testing CoinMarketCap API connectivity...")
    
    async with aiohttp.ClientSession() as session:
        cmc_client = CoinMarketCapClient(session)
        
        # Test getting cryptocurrency map
        symbol_map = await cmc_client.get_cryptocurrency_map()
        if symbol_map:
            logger.info(f"✅ Successfully loaded {len(symbol_map)} symbols from CMC")
            
            # Test known symbols
            test_symbols = ["SOL", "BTC", "ETH", "USDC"]
            for symbol in test_symbols:
                if symbol in symbol_map:
                    logger.info(f"✅ Found {symbol} -> ID {symbol_map[symbol]}")
                else:
                    logger.warning(f"❌ {symbol} not found in CMC mapping")
        else:
            logger.error("❌ Failed to load CMC cryptocurrency map")
            return
        
        # Test historical price fetching for SOL
        logger.info("Testing historical price fetch for SOL...")
        target_time = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=7)
        historical_price = await cmc_client.get_price_at_time("SOL", target_time)
        
        if historical_price:
            logger.info(f"✅ SOL price 7 days ago: ${historical_price.price:.4f} "
                       f"(confidence: {historical_price.confidence:.2%})")
        else:
            logger.warning("❌ Failed to fetch historical SOL price")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Run API test
        asyncio.run(test_cmc_api())
    else:
        # Run main ROI calculation
        asyncio.run(calculate_roi_with_cmc_data()) 