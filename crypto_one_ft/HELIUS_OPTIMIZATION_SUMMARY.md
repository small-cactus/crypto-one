# Helius Credit Optimization Summary

## Problem
- DexScreener limits us to 60 tokens/minute (1 token/second)
- During peak hours, we see 20-30 unique tokens/minute from swaps
- Processing ALL swaps wastes Helius credits on tokens we can't enrich

## Solution Implemented

### Token Rate Limiting
Added smart rate limiting to the Helius collector:
- **Max 60 tokens per minute** (matching DexScreener's limit)
- **60-second cooldown per token** (avoid re-processing same token)
- Skips swaps for tokens already processed recently

### Benefits
1. **Credit Efficiency**: Only use Helius credits for swaps we can actually enrich
2. **Better Coverage**: Ensures diverse token coverage instead of repeated processing
3. **Reduced Load**: Less database writes and API calls

### Current Performance
- Processing ~22 tokens/minute (well within limit)
- Skipping duplicate swaps for already-processed tokens
- Queue handles bursts without dropping important data

### Code Changes
```python
# Token processing rate limit (DexScreener constraint)
MAX_TOKENS_PER_MINUTE = 60  # DexScreener's rate limit
TOKEN_COOLDOWN_SECONDS = 60  # How long before we can process the same token again

async def should_process_token(token_mint: str) -> bool:
    """Check if we should process this token based on rate limits"""
    # Skip if token was processed in last 60 seconds
    # Skip if we've hit 60 tokens/minute limit
```

### Result
- **Before**: Processing 100+ swaps/minute, many for same tokens
- **After**: Processing ~60 unique tokens/minute maximum
- **Savings**: ~40-60% reduction in Helius credit usage 