import os
from typing import Dict, Any

# CoinGecko API configuration
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")
USE_FREE_TIER = os.getenv("COINGECKO_FREE_TIER", "true").lower() == "true"

# Rate limits based on tier
COINGECKO_RATE_LIMITS = {
    "free": 30,      # 30 requests per minute
    "paid": 500      # 500 requests per minute (adjust based on your plan)
}

def get_coingecko_rate_limit() -> int:
    """Get the current CoinGecko rate limit based on tier"""
    return COINGECKO_RATE_LIMITS["free"] if USE_FREE_TIER else COINGECKO_RATE_LIMITS["paid"]

def get_max_tokens_per_minute() -> int:
    """Get maximum tokens we can process per minute based on CoinGecko limit"""
    # We need to leave some buffer for other operations
    # Use 90% of the rate limit for token processing
    return int(get_coingecko_rate_limit() * 0.9)

# Shared configuration
CONFIG = {
    "coingecko_api_key": COINGECKO_API_KEY,
    "use_free_tier": USE_FREE_TIER,
    "rate_limit": get_coingecko_rate_limit(),
    "max_tokens_per_minute": get_max_tokens_per_minute(),
}

print(f"[SHARED_CONFIG] CoinGecko tier: {'free' if USE_FREE_TIER else 'paid'}")
print(f"[SHARED_CONFIG] Rate limit: {CONFIG['rate_limit']} req/min")
print(f"[SHARED_CONFIG] Max tokens/min: {CONFIG['max_tokens_per_minute']}") 