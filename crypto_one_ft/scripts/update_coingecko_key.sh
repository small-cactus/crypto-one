#!/bin/bash
# Script to update CoinGecko API key

echo "🔑 CoinGecko API Key Update"
echo "=========================="
echo ""

# Check if API key placeholder exists
if grep -q "COINGECKO_API_KEY=YOUR_API_KEY_HERE" ../.env; then
    echo "⚠️  Found placeholder API key. Please update it!"
    echo ""
    echo "To update your API key, run:"
    echo ""
    echo "  sed -i.bak 's/YOUR_API_KEY_HERE/YOUR_ACTUAL_API_KEY/' ../.env"
    echo ""
    echo "Replace YOUR_ACTUAL_API_KEY with your real CoinGecko API key."
    echo ""
else
    # Check if API key exists
    if grep -q "COINGECKO_API_KEY=" ../.env; then
        echo "✅ CoinGecko API key is configured!"
        KEY_VALUE=$(grep "COINGECKO_API_KEY=" ../.env | cut -d= -f2)
        if [ -z "$KEY_VALUE" ]; then
            echo "⚠️  But the key appears to be empty. Please add your API key."
        else
            echo "Key starts with: ${KEY_VALUE:0:10}..."
        fi
    else
        echo "❌ CoinGecko API key not found in .env file"
    fi
fi

echo ""
echo "After updating, restart the enricher with:"
echo "  cd docker && docker compose restart enricher" 