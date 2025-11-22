#!/usr/bin/env python3
"""
Check environment configuration for Crypto One FT
"""
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("=" * 60)
print("CRYPTO ONE FT - ENVIRONMENT CONFIGURATION CHECK")
print("=" * 60)

# Database configuration
print("\n📊 DATABASE CONFIGURATION:")
print(f"   POSTGRES_HOST: {os.getenv('POSTGRES_HOST', 'localhost')}")
print(f"   POSTGRES_PORT: {os.getenv('POSTGRES_PORT', '5433')}")
print(f"   POSTGRES_USER: {os.getenv('POSTGRES_USER', 'crypto')}")
print(f"   POSTGRES_PASSWORD: {'*' * len(os.getenv('POSTGRES_PASSWORD', 'crypto'))}")
print(f"   POSTGRES_DB: {os.getenv('POSTGRES_DB', 'crypto_one')}")

# API Keys
print("\n🔑 API KEYS:")
helius_key = os.getenv('HELIUS_API_KEY')
if helius_key:
    print(f"   HELIUS_API_KEY: {helius_key[:8]}...{helius_key[-4:]}")
else:
    print("   HELIUS_API_KEY: ❌ NOT SET")

coingecko_key = os.getenv('COINGECKO_API_KEY')
if coingecko_key:
    print(f"   COINGECKO_API_KEY: {coingecko_key[:8]}...{coingecko_key[-4:]}")
else:
    print("   COINGECKO_API_KEY: ⚠️  NOT SET (using demo/free tier)")

# CoinGecko Configuration
print("\n💰 COINGECKO CONFIGURATION:")
free_tier = os.getenv('COINGECKO_FREE_TIER', 'true').lower() == 'true'
print(f"   COINGECKO_FREE_TIER: {free_tier}")
print(f"   Rate Limit: {30 if free_tier else 500} requests/minute")
print(f"   Max Tokens/min: {27 if free_tier else 450} (90% of rate limit)")

# Check if required directories exist
print("\n📁 DIRECTORY STRUCTURE:")
dirs_to_check = [
    'crypto_one_ft',
    'crypto_one_ft/collectors',
    'crypto_one_ft/enrichers',
    'crypto_one_ft/matchers',
    'crypto_one_ft/models',
    'crypto_one_ft/utils',
    'crypto_one_ft/docker',
    'crypto_one_ft/scripts',
    'crypto_one_ft/logs'
]

for dir_path in dirs_to_check:
    if os.path.exists(dir_path):
        print(f"   ✓ {dir_path}")
    else:
        print(f"   ✗ {dir_path} - MISSING")

print("\n" + "=" * 60)
print("RECOMMENDATIONS:")
print("=" * 60)

if not helius_key:
    print("❌ Set HELIUS_API_KEY in .env file for swap collection")

if not coingecko_key and free_tier:
    print("⚠️  Consider getting a free CoinGecko API key for better rate limits")
    print("   Visit: https://www.coingecko.com/en/api/pricing")

if not free_tier and not coingecko_key:
    print("❌ COINGECKO_FREE_TIER is set to false but no API key provided!")

print("\nTo set environment variables, add them to your .env file:")
print("   HELIUS_API_KEY=your_key_here")
print("   COINGECKO_API_KEY=your_key_here")
print("   COINGECKO_FREE_TIER=true  # or false for paid tier") 