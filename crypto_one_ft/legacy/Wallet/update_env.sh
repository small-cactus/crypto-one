#!/bin/bash

# Export environment variables for Solana swap script
export RPC_URL="https://api.mainnet-beta.solana.com"
export SECRET_KEY="YOUR_BASE64_SECRET_KEY"
export SLIPPAGE_BPS="50"
export AMOUNT_LAMPORTS="1000000000"

echo "Environment variables set:"
echo "RPC_URL: $RPC_URL"
echo "SECRET_KEY: [HIDDEN]"
echo "SLIPPAGE_BPS: $SLIPPAGE_BPS"
echo "AMOUNT_LAMPORTS: $AMOUNT_LAMPORTS"
echo ""
echo "To use these variables, run: source update_env.sh"
echo "Then you can run: python solana_swap.py buy <TOKEN_MINT>"
